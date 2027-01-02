//! Shared GPU layer encoders (`CausalConv3d`, `ResNetBlock`, `CausalAttnBlock`, and GPU-resident
//! `ConvTCache` / `AttentionTCache` updates) used by both the streaming VAE decoder and I2V
//! encoder.
#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{BufferSlice, ScopedBatch, SharedBuffer},
    vae::{
        DecoderStreamState,
        causal_3d::GpuStreamingCausalVae3d,
        weights::{GpuCausalAttnBlock, GpuCausalConv3d, GpuResnetBlock},
    },
};

/// Scratch buffers borrowed by [`GpuStreamingCausalVae3d::encode_attn_block`].
pub(super) struct AttnScratch<'a> {
    pub(super) tmp: &'a SharedBuffer,
    pub(super) q: &'a SharedBuffer,
    pub(super) k: &'a SharedBuffer,
    pub(super) v: &'a SharedBuffer,
    pub(super) scores: &'a SharedBuffer,
}

impl GpuStreamingCausalVae3d {
    /// Fetches the current GPU-resident BF16 `ConvTCache` (or uploads a CPU-hydrated cache on
    /// first use) without mutating it, so the conv3d kernel reads `prev_cache_buf` before
    /// [`Self::update_conv_tcache`] overwrites the fixed 2-frame slot in-place.
    pub(super) fn read_conv_tcache(
        &self,
        conv: &GpuCausalConv3d,
        state: Option<&DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<(Option<Arc<SharedBuffer>>, usize)> {
        let (prev_cache_buf, cache_t) = if let (Some(idx), Some(st)) = (conv.cache_idx, state) {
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
        if let Some(ref prev) = prev_cache_buf {
            keep_alive.push(Arc::clone(prev));
        }
        Ok((prev_cache_buf, cache_t))
    }

    /// Updates `ConvTCache` in-place after the causal conv3d kernel has been enqueued on `batch`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_conv_tcache(
        &self,
        batch: &ScopedBatch,
        conv: &GpuCausalConv3d,
        x: BufferSlice<'_>,
        prev_cache_buf: Option<&Arc<SharedBuffer>>,
        cache_t: usize,
        (t, h, w): (usize, usize, usize),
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
            // In-place `old_start == 0` already holds frame 0 at offset 0.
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
    fn try_encode_direct_conv3d(
        &self,
        batch: &ScopedBatch,
        conv: &GpuCausalConv3d,
        x: BufferSlice<'_>,
        cache: Option<BufferSlice<'_>>,
        residual: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        (t, h, w): (usize, usize, usize),
        cache_t: usize,
    ) -> Result<bool> {
        #[cfg(feature = "cuda")]
        {
            if let Some((ref w_fp8, ref w_sc)) = conv.fp8_weights
                && self.gpu.try_vae_conv3d_tc_fp8_cuda(
                    batch,
                    x,
                    cache,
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
            {
                return Ok(true);
            }
            self.gpu.try_vae_conv3d_tc_cuda(
                batch,
                x,
                cache,
                &conv.linear,
                residual,
                out,
                t,
                h,
                w,
                conv.c_in,
                conv.c_out,
                cache_t,
            )
        }
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            self.gpu.try_vae_conv3d_nax_metal(
                batch,
                x,
                cache,
                &conv.linear,
                residual,
                out,
                t,
                h,
                w,
                conv.c_in,
                conv.c_out,
                cache_t,
            )
        }
        #[cfg(not(any(feature = "cuda", target_os = "macos")))]
        {
            let _ = (batch, conv, x, cache, residual, out, t, h, w, cache_t);
            Ok(false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_causal_conv3d(
        &self,
        batch: &ScopedBatch,
        conv: &GpuCausalConv3d,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        residual: Option<BufferSlice<'_>>,
        cols: &SharedBuffer,
        thw: (usize, usize, usize),
        state: Option<&mut DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<()> {
        let (t, h, w) = thw;
        let rows = t * h * w;
        let (prev_cache_buf, cache_t) =
            self.read_conv_tcache(conv, state.as_deref(), keep_alive)?;
        let cache_slice = prev_cache_buf.as_deref().map(BufferSlice::whole);

        if !self.try_encode_direct_conv3d(
            batch,
            conv,
            x,
            cache_slice,
            residual,
            out,
            thw,
            cache_t,
        )? {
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
                    cache_slice,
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
            thw,
            state,
            keep_alive,
        )
    }

    /// Encodes a ResNet block into `batch` using 3 ping-pong buffers (`cur` -> `out`, scratch
    /// `tmp`) with zero allocations and zero CPU-GPU syncs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_resnet(
        &self,
        batch: &ScopedBatch,
        blk: &GpuResnetBlock,
        cur: &SharedBuffer,
        out: &SharedBuffer,
        tmp: &SharedBuffer,
        cols: &SharedBuffer,
        thw: (usize, usize, usize),
        mut state: Option<&mut DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<()> {
        let rows = thw.0 * thw.1 * thw.2;
        let (in_bytes, out_bytes) = (rows * blk.c_in * 2, rows * blk.c_out * 2);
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
            thw,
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
                batch, &blk.conv2, tmp_out, out_s, None, cols, thw, state, keep_alive,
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
                thw,
                state,
                keep_alive,
            )
        }
    }

    /// Dispatches frame-causal VAE bottleneck attention via the fastest available backend.
    #[allow(clippy::too_many_arguments)]
    fn encode_causal_attn_core(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        scores: &SharedBuffer,
        t_q: usize,
        t_k: usize,
        hw: usize,
        c: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        let used_tc = self
            .gpu
            .try_vae_causal_attn_tensorcore_cuda(batch, q, k, v, out, scores, t_q, t_k, hw, c)?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let used_tc = self
            .gpu
            .try_vae_causal_attn_nax_metal(batch, q, k, v, out, scores, t_q, t_k, hw, c)?;
        #[cfg(not(any(feature = "cuda", target_os = "macos")))]
        let used_tc = {
            let _ = scores;
            false
        };
        if !used_tc {
            self.gpu
                .vae_causal_attn_bf16(batch, q, k, v, out, t_q, t_k, hw, c)?;
        }
        Ok(())
    }

    /// Encodes bottleneck causal 3D attention into `batch` (`state = Some` updates GPU-resident
    /// `gpu_attn_cache` for streaming decode; `state = None` attends directly over `(k, v)` for
    /// stateless single-chunk encode).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_attn_block(
        &self,
        batch: &ScopedBatch,
        attn: &GpuCausalAttnBlock,
        cur: &SharedBuffer,
        out: &SharedBuffer,
        scratch: &AttnScratch<'_>,
        (t, h, w): (usize, usize, usize),
        state: Option<&mut DecoderStreamState>,
        keep_alive: &mut Vec<Arc<SharedBuffer>>,
    ) -> Result<()> {
        let hw = h * w;
        let rows = t * hw;
        let c = attn.c_dim;
        let bytes = rows * c * 2;
        let x_s = BufferSlice::whole(cur).subslice(0, bytes)?;
        let tmp_s = BufferSlice::whole(scratch.tmp).subslice(0, bytes)?;
        let q_s = BufferSlice::whole(scratch.q).subslice(0, bytes)?;
        let k_s = BufferSlice::whole(scratch.k).subslice(0, bytes)?;
        let v_s = BufferSlice::whole(scratch.v).subslice(0, bytes)?;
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

        let (k_buf, v_buf, t_k) = if let Some(st) = state {
            let max_frames = st.attn_cache.max_frames;
            let (prev_k, prev_v, prev_t) = if let Some((ref pk, ref pv, pt)) = st.gpu_attn_cache {
                (Some(Arc::clone(pk)), Some(Arc::clone(pv)), pt)
            } else if st.attn_cache.num_frames > 0 {
                let pk = Arc::new(self.gpu.buffer_from_f32_as_bf16(&st.attn_cache.key)?);
                let pv = Arc::new(self.gpu.buffer_from_f32_as_bf16(&st.attn_cache.value)?);
                (Some(pk), Some(pv), st.attn_cache.num_frames)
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
            let cap_t = if max_frames > 0 {
                max_frames.max(new_t_k)
            } else {
                new_t_k
            };
            let k_pad = (cap_t * hw).next_multiple_of(8);
            let k_all = Arc::new(self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?);
            let v_all = Arc::new(self.gpu.alloc_zeroed_buffer(k_pad * c * 2)?);

            let frame_elems = hw * c;
            let mut dst_elems = 0usize;
            if keep_old > 0
                && let (Some(pk), Some(pv)) = (&prev_k, &prev_v)
            {
                let old_start = (prev_t - keep_old) * frame_elems;
                let old_elems = keep_old * frame_elems;
                for (src, dst) in [(pk, &k_all), (pv, &v_all)] {
                    self.gpu.copy_bf16(
                        batch,
                        BufferSlice::whole(src).subslice(old_start * 2, old_elems * 2)?,
                        BufferSlice::whole(dst).subslice(0, old_elems * 2)?,
                        old_elems,
                    )?;
                }
                dst_elems = old_elems;
            }
            let take_new = new_t_k - keep_old;
            let new_start = (t - take_new) * frame_elems;
            let new_elems = take_new * frame_elems;
            for (src, dst) in [(k_s, &k_all), (v_s, &v_all)] {
                self.gpu.copy_bf16(
                    batch,
                    src.subslice(new_start * 2, new_elems * 2)?,
                    BufferSlice::whole(dst).subslice(dst_elems * 2, new_elems * 2)?,
                    new_elems,
                )?;
            }
            keep_alive.push(Arc::clone(&k_all));
            keep_alive.push(Arc::clone(&v_all));
            st.gpu_attn_cache = Some((Arc::clone(&k_all), Arc::clone(&v_all), new_t_k));
            st.attn_cache.num_frames = new_t_k;
            (Some(k_all), Some(v_all), new_t_k)
        } else {
            (None, None, t)
        };

        let k_attn = k_buf
            .as_deref()
            .map_or_else(|| BufferSlice::whole(scratch.k), BufferSlice::whole);
        let v_attn = v_buf
            .as_deref()
            .map_or_else(|| BufferSlice::whole(scratch.v), BufferSlice::whole);
        self.encode_causal_attn_core(
            batch,
            q_s,
            k_attn,
            v_attn,
            tmp_s,
            scratch.scores,
            t,
            t_k,
            hw,
            c,
        )?;
        attn.proj_out
            .linear
            .forward(&self.gpu, batch, tmp_s, out_s, rows)?;
        self.gpu.add_bf16(batch, x_s, out_s, out_s, rows * c)
    }
}

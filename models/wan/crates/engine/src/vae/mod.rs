//! Causal 3D Video VAE for Wan 2.1 (`16ch`, `4x8x8` compression, used by `Wan2.2-I2V-A14B` &
//! `Wan2.2-T2V-A14B`) and Wan 2.2 (`48ch`, `4x16x16` compression with `patch_size=2`, `AvgDown3D`,
//! and `DupUp3D`, used by `Wan2.2-TI2V-5B`) (`clade:DES-460`, §2.2).
//!
//! All activations are stored on GPU in channel-last `[T, H, W, C]` `BF16` layout so:
//! - Temporal causal caches (`CACHE_T = 2`) are zero-copy contiguous slices.
//! - `RMS_norm`, `SiLU`, residual adds, and `1×1` convolutions run directly on GPU without layout
//!   transposes.
//! - `3×3×3`, `3×1×1`, and `3×3` convolutions execute via strip-mined GPU `wan_im2col_3d_bf16` +
//!   tiled `tensa-ops` BF16 GEMM, keeping peak scratch under ~64 MiB even at 720p.
use std::path::Path;

use half::bf16;
use tensa_core::SafetensorsRepo;

use crate::core::{
    Result, RgbFrame, ScopedBatch, SharedBuffer, WanError, WanGpu, WanIm2Col3dParams, WanVaeConfig,
    WanVaeVersion,
};

/// Temporal cache depth for Wan causal 3D convolutions (`CACHE_T = 2` in `vae2_1.py` /
/// `vae2_2.py`).
const CACHE_T: usize = 2;

/// Target upper bound on im2col scratch bytes per strip (`64 MiB`).
const MAX_IM2COL_STRIP_BYTES: usize = 64 * 1024 * 1024;

/// PyTorch `F.normalize` default epsilon for `RMS_norm`.
const VAE_RMS_EPS: f32 = 1e-12;

/// Reusable GPU im2col scratch buffer shared across all 3D VAE convolutions in a single
/// `encode_frames` or `decode_latents` call (eliminates hundreds of 64 MiB `cuMemAlloc`/`cuMemFree`
/// driver stalls).
#[derive(Debug, Default)]
struct VaeScratch {
    cols_buf: Option<SharedBuffer>,
    /// Old buffers retired during an in-flight batch; cleared after `commit_and_wait()`.
    retired: Vec<SharedBuffer>,
}

impl VaeScratch {
    fn cols_buf(&mut self, gpu: &WanGpu, required_bytes: usize) -> Result<&SharedBuffer> {
        let need_alloc = self
            .cols_buf
            .as_ref()
            .is_none_or(|b| b.byte_len() < required_bytes);
        if need_alloc {
            let alloc_bytes = required_bytes.max(MAX_IM2COL_STRIP_BYTES);
            let new_buf = gpu.alloc_buffer(alloc_bytes)?;
            if let Some(old) = self.cols_buf.replace(new_buf) {
                self.retired.push(old);
            }
        }
        self.cols_buf
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("missing VAE im2col scratch".to_owned()))
    }

    fn release_retired(&mut self) {
        self.retired.clear();
    }
}

/// Channel-last `[T, H, W, C]` BF16 GPU activation tensor.
#[derive(Debug)]
struct VaeTensor {
    buf: SharedBuffer,
    t: usize,
    h: usize,
    w: usize,
    c: usize,
}

impl VaeTensor {
    fn alloc(gpu: &WanGpu, t: usize, h: usize, w: usize, c: usize) -> Result<Self> {
        let elems = t
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .and_then(|v| v.checked_mul(c))
            .ok_or_else(|| WanError::InvalidInput("VAE tensor dimensions overflow".to_owned()))?;
        let buf = gpu.alloc_buffer(elems * 2)?;
        Ok(Self { buf, t, h, w, c })
    }

    fn clone_gpu_in_batch(&self, gpu: &WanGpu, batch: &ScopedBatch) -> Result<Self> {
        let elems = self.t * self.h * self.w * self.c;
        let dst = Self::alloc(gpu, self.t, self.h, self.w, self.c)?;
        gpu.copy_u16(batch, self.buf.as_slice(), dst.buf.as_slice(), elems)?;
        Ok(dst)
    }

    /// Extracts the last `n = count.min(self.t)` frames on GPU as a contiguous `[n, H, W, C]`
    /// tensor without PCIe roundtrips.
    fn last_frames_in_batch(
        &self,
        gpu: &WanGpu,
        batch: &ScopedBatch,
        count: usize,
    ) -> Result<Self> {
        let n = count.min(self.t);
        let frame_elems = self.h * self.w * self.c;
        let start_frame = self.t - n;
        let dst = Self::alloc(gpu, n, self.h, self.w, self.c)?;
        let src_slice = self
            .buf
            .subslice(start_frame * frame_elems * 2, n * frame_elems * 2)?;
        gpu.copy_u16(batch, src_slice, dst.buf.as_slice(), n * frame_elems)?;
        Ok(dst)
    }

    /// Builds the next causal cache tensor (`CACHE_T` frames) on GPU in one allocation directly
    /// from `self` and an optional previous cache tensor (or leading zero frame when
    /// `zero_pad_if_missing` is true).
    fn build_next_cache_in_batch(
        &self,
        gpu: &WanGpu,
        batch: &ScopedBatch,
        prev_opt: Option<&Self>,
        zero_pad_if_missing: bool,
    ) -> Result<Self> {
        if self.t >= CACHE_T {
            return self.last_frames_in_batch(gpu, batch, CACHE_T);
        }
        let frame_elems = self.h * self.w * self.c;
        let frame_bytes = frame_elems * 2;
        if let Some(prev) = prev_opt {
            let mut_dst = Self::alloc(gpu, 1 + self.t, self.h, self.w, self.c)?;
            let prev_last = prev.buf.subslice((prev.t - 1) * frame_bytes, frame_bytes)?;
            gpu.copy_u16(
                batch,
                prev_last,
                mut_dst.buf.subslice(0, frame_bytes)?,
                frame_elems,
            )?;
            gpu.copy_u16(
                batch,
                self.buf.as_slice(),
                mut_dst.buf.subslice(frame_bytes, self.t * frame_bytes)?,
                self.t * frame_elems,
            )?;
            return Ok(mut_dst);
        }
        if zero_pad_if_missing {
            let dst = Self {
                buf: gpu.alloc_zeroed_buffer((1 + self.t) * frame_bytes)?,
                t: 1 + self.t,
                h: self.h,
                w: self.w,
                c: self.c,
            };
            gpu.copy_u16(
                batch,
                self.buf.as_slice(),
                dst.buf.subslice(frame_bytes, self.t * frame_bytes)?,
                self.t * frame_elems,
            )?;
            return Ok(dst);
        }
        self.clone_gpu_in_batch(gpu, batch)
    }

    /// Concatenates two tensors `[t_a, H, W, C]` and `[t_b, H, W, C]` along the temporal axis on
    /// GPU.
    fn concat_t_in_batch(gpu: &WanGpu, batch: &ScopedBatch, a: &Self, b: &Self) -> Result<Self> {
        if a.h != b.h || a.w != b.w || a.c != b.c {
            return Err(WanError::InvalidInput(format!(
                "concat_t shape mismatch: ({},{},{}) vs ({},{},{})",
                a.h, a.w, a.c, b.h, b.w, b.c
            )));
        }
        let a_elems = a.t * a.h * a.w * a.c;
        let b_elems = b.t * b.h * b.w * b.c;
        let a_bytes = a_elems * 2;
        let b_bytes = b_elems * 2;
        let dst = Self::alloc(gpu, a.t + b.t, a.h, a.w, a.c)?;
        gpu.copy_u16(
            batch,
            a.buf.as_slice(),
            dst.buf.subslice(0, a_bytes)?,
            a_elems,
        )?;
        gpu.copy_u16(
            batch,
            b.buf.as_slice(),
            dst.buf.subslice(a_bytes, b_bytes)?,
            b_elems,
        )?;
        Ok(dst)
    }

    /// Standalone GPU temporal concatenation (commits and waits).
    fn concat_t(gpu: &WanGpu, a: &Self, b: &Self) -> Result<Self> {
        let batch = gpu.begin_batch()?;
        let out = Self::concat_t_in_batch(gpu, &batch, a, b)?;
        batch.commit_and_wait()?;
        Ok(out)
    }
}

/// Per-convolution temporal cache slot matching `feat_cache` in `vae2_1.py` / `vae2_2.py`.
#[derive(Debug)]
enum FeatCacheSlot {
    Empty,
    /// Sentinel `"Rep"` used by `Resample::upsample3d` on chunk 0.
    Rep,
    Frames(VaeTensor),
}

/// 3D / 2D / 1×1 convolution weight pre-transposed to `[C_out, kt * kh * kw * C_in]` BF16 for
/// direct execution via `wan_im2col_3d_bf16` + `SharedBf16Ops::linear_bf16`.
#[derive(Debug)]
struct VaeConv {
    weight: SharedBuffer,
    bias: SharedBuffer,
    c_in: usize,
    c_out: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    st: usize,
    sh: usize,
    sw: usize,
    pad_t_left: usize,
    pad_h_top: usize,
    pad_w_left: usize,
    pad_h_bottom: usize,
    pad_w_right: usize,
}

impl VaeConv {
    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        prefix: &str,
        st: usize,
        sh: usize,
        sw: usize,
        pad_t_left: usize,
        pad_h_top: usize,
        pad_h_bottom: usize,
        pad_w_left: usize,
        pad_w_right: usize,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let meta = repo
            .meta(&w_key)
            .ok_or_else(|| WanError::Weight(format!("missing VAE tensor {w_key}")))?;
        let (c_out, c_in, kt, kh, kw) = match meta.shape.as_slice() {
            [co, ci, kt, kh, kw] => (*co, *ci, *kt, *kh, *kw),
            [co, ci, kh, kw] => (*co, *ci, 1, *kh, *kw),
            other => {
                return Err(WanError::Weight(format!(
                    "unexpected conv weight shape for {w_key}: {other:?}"
                )));
            }
        };

        let w_f32 = repo.load_f32_vec(&w_key)?;
        let b_f32 = repo.load_f32_vec(&b_key)?;

        // Transpose `[c_out, c_in, kt, kh, kw]` -> `[c_out, kt, kh, kw, c_in]` in BF16.
        let k_taps = kt * kh * kw;
        let k_total = k_taps * c_in;
        let mut w_bf16 = vec![0u16; c_out * k_total];
        for oc in 0..c_out {
            let src_oc = oc * c_in * k_taps;
            let dst_oc = oc * k_total;
            for ic in 0..c_in {
                let src_ic = src_oc + ic * k_taps;
                for tap in 0..k_taps {
                    w_bf16[dst_oc + tap * c_in + ic] =
                        bf16::from_f32(w_f32[src_ic + tap]).to_bits();
                }
            }
        }

        let weight = gpu.buffer_from_slice(&w_bf16)?;
        let bias = gpu.buffer_from_f32_as_bf16(&b_f32)?;

        Ok(Self {
            weight,
            bias,
            c_in,
            c_out,
            kt,
            kh,
            kw,
            st,
            sh,
            sw,
            pad_t_left,
            pad_h_top,
            pad_w_left,
            pad_h_bottom,
            pad_w_right,
        })
    }

    fn load_causal_3x3x3(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        Self::load(gpu, repo, prefix, 1, 1, 1, 2, 1, 1, 1, 1)
    }

    fn load_1x1(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        Self::load(gpu, repo, prefix, 1, 1, 1, 0, 0, 0, 0, 0)
    }

    fn load_2d_3x3_pad1(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        Self::load(gpu, repo, prefix, 1, 1, 1, 0, 1, 1, 1, 1)
    }

    fn load_2d_3x3_stride2(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        // Matches `ZeroPad2d((0, 1, 0, 1))` + `Conv2d(3, stride=2, pad=0)`
        Self::load(gpu, repo, prefix, 1, 2, 2, 0, 0, 1, 0, 1)
    }

    fn load_time_conv_up(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        Self::load(gpu, repo, prefix, 1, 1, 1, 2, 0, 0, 0, 0)
    }

    fn load_time_conv_down(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        Self::load(gpu, repo, prefix, 2, 1, 1, 0, 0, 0, 0, 0)
    }

    fn memory_bytes(&self) -> usize {
        self.weight.byte_len() + self.bias.byte_len()
    }

    /// Encodes this convolution into an open `ScopedBatch`, reusing `scratch.cols_buf`.
    fn forward_in_batch(
        &self,
        gpu: &WanGpu,
        batch: &mut ScopedBatch,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        cache: Option<&VaeTensor>,
    ) -> Result<VaeTensor> {
        if x.c != self.c_in {
            return Err(WanError::InvalidInput(format!(
                "VaeConv c_in mismatch: input {} != weight {}",
                x.c, self.c_in
            )));
        }
        let t_padded = x.t + self.pad_t_left;
        let h_padded = x.h + self.pad_h_top + self.pad_h_bottom;
        let w_padded = x.w + self.pad_w_left + self.pad_w_right;
        if t_padded < self.kt || h_padded < self.kh || w_padded < self.kw {
            return Err(WanError::InvalidInput(format!(
                "VaeConv input ({},{},{}) smaller than kernel ({},{},{})",
                t_padded, h_padded, w_padded, self.kt, self.kh, self.kw
            )));
        }
        let t_out = (t_padded - self.kt) / self.st + 1;
        let h_out = (h_padded - self.kh) / self.sh + 1;
        let w_out = (w_padded - self.kw) / self.sw + 1;

        let out = VaeTensor::alloc(gpu, t_out, h_out, w_out, self.c_out)?;

        // Fast path: 1×1×1 stride-1 convolution is a single direct BF16 GEMM.
        if self.kt == 1
            && self.kh == 1
            && self.kw == 1
            && self.st == 1
            && self.sh == 1
            && self.sw == 1
            && self.pad_t_left == 0
            && self.pad_h_top == 0
            && self.pad_w_left == 0
        {
            let m = t_out * h_out * w_out;
            gpu.linear_bf16_in_batch(
                batch,
                x.buf.as_slice(),
                &self.weight,
                Some(&self.bias),
                out.buf.as_slice(),
                m,
                self.c_in,
                self.c_out,
            )?;
            return Ok(out);
        }

        // General path: strip-mined GPU im2col + tiled BF16 GEMM (reusing bounded <=64 MiB
        // scratch).
        let k_total = self.kt * self.kh * self.kw * self.c_in;
        let max_rows_per_strip = (MAX_IM2COL_STRIP_BYTES / (k_total * 2).max(2)).max(w_out);
        let h_strip = (max_rows_per_strip / w_out).clamp(1, h_out);
        let strip_buf_bytes = h_strip * w_out * k_total * 2;
        let cols_buf = scratch.cols_buf(gpu, strip_buf_bytes)?;

        let cache_t = cache.map_or(0, |c| c.t);
        let cache_buf = cache.map(|c| &c.buf);

        for ot in 0..t_out {
            let mut oh = 0;
            while oh < h_out {
                let rows_h = h_strip.min(h_out - oh);
                let strip_rows = rows_h * w_out;
                let params = WanIm2Col3dParams {
                    c_in: u32::try_from(self.c_in).unwrap_or(0),
                    t_in: u32::try_from(x.t).unwrap_or(0),
                    h_in: u32::try_from(x.h).unwrap_or(0),
                    w_in: u32::try_from(x.w).unwrap_or(0),
                    h_out: u32::try_from(h_out).unwrap_or(0),
                    w_out: u32::try_from(w_out).unwrap_or(0),
                    t_out_start: u32::try_from(ot).unwrap_or(0),
                    h_out_start: u32::try_from(oh).unwrap_or(0),
                    strip_rows: u32::try_from(strip_rows).unwrap_or(0),
                    kt: u32::try_from(self.kt).unwrap_or(0),
                    kh: u32::try_from(self.kh).unwrap_or(0),
                    kw: u32::try_from(self.kw).unwrap_or(0),
                    st: u32::try_from(self.st).unwrap_or(0),
                    sh: u32::try_from(self.sh).unwrap_or(0),
                    sw: u32::try_from(self.sw).unwrap_or(0),
                    pad_t_left: u32::try_from(self.pad_t_left).unwrap_or(0),
                    pad_h_top: u32::try_from(self.pad_h_top).unwrap_or(0),
                    pad_w_left: u32::try_from(self.pad_w_left).unwrap_or(0),
                    cache_t: u32::try_from(cache_t).unwrap_or(0),
                };
                let cols_slice = cols_buf.subslice(0, strip_rows * k_total * 2)?;
                gpu.im2col_3d_bf16(batch, x.buf.as_slice(), cache_buf, cols_slice, params)?;

                let out_row_offset = (ot * h_out + oh) * w_out;
                let out_slice = out
                    .buf
                    .subslice(out_row_offset * self.c_out * 2, strip_rows * self.c_out * 2)?;
                gpu.linear_bf16_in_batch(
                    batch,
                    cols_slice,
                    &self.weight,
                    Some(&self.bias),
                    out_slice,
                    strip_rows,
                    k_total,
                    self.c_out,
                )?;
                oh += rows_h;
            }
        }
        Ok(out)
    }

    /// Executes this convolution in a standalone `ScopedBatch` and waits for completion.
    fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        cache: Option<&VaeTensor>,
    ) -> Result<VaeTensor> {
        let mut batch = gpu.begin_batch()?;
        let out = self.forward_in_batch(gpu, &mut batch, scratch, x, cache)?;
        batch.commit_and_wait()?;
        scratch.release_retired();
        Ok(out)
    }

    /// Encodes causal 3D conv and GPU-side temporal cache update into `batch`, returning `(out,
    /// old_cache_slot)` so the caller keeps `old_cache_slot` alive until `batch.commit_and_wait()`.
    fn forward_cached_in_batch(
        &self,
        gpu: &WanGpu,
        batch: &mut ScopedBatch,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<(VaeTensor, FeatCacheSlot)> {
        let idx = *feat_idx;
        *feat_idx += 1;

        let prev_ref = match &feat_cache[idx] {
            FeatCacheSlot::Frames(prev) => Some(prev),
            FeatCacheSlot::Empty | FeatCacheSlot::Rep => None,
        };
        let next_cache = x.build_next_cache_in_batch(gpu, batch, prev_ref, false)?;
        let out = self.forward_in_batch(gpu, batch, scratch, x, prev_ref)?;
        let old_slot = std::mem::replace(&mut feat_cache[idx], FeatCacheSlot::Frames(next_cache));
        Ok((out, old_slot))
    }

    /// Runs causal 3D conv in a standalone `ScopedBatch` while updating `feat_cache[feat_idx]`.
    fn forward_cached(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        let mut batch = gpu.begin_batch()?;
        let (out, _old_slot) =
            self.forward_cached_in_batch(gpu, &mut batch, scratch, x, feat_cache, feat_idx)?;
        batch.commit_and_wait()?;
        scratch.release_retired();
        Ok(out)
    }
}

/// Wan VAE `ResidualBlock`: `RMS_norm -> SiLU -> CausalConv3d -> RMS_norm -> SiLU -> CausalConv3d +
/// shortcut`.
#[derive(Debug)]
struct ResidualBlock {
    norm1_gamma: SharedBuffer,
    conv1: VaeConv,
    norm2_gamma: SharedBuffer,
    conv2: VaeConv,
    shortcut: Option<VaeConv>,
}

impl ResidualBlock {
    fn load(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        let norm1_gamma = gpu
            .buffer_from_f32_as_bf16(&repo.load_f32_vec(&format!("{prefix}.residual.0.gamma"))?)?;
        let conv1 = VaeConv::load_causal_3x3x3(gpu, repo, &format!("{prefix}.residual.2"))?;
        let norm2_gamma = gpu
            .buffer_from_f32_as_bf16(&repo.load_f32_vec(&format!("{prefix}.residual.3.gamma"))?)?;
        let conv2 = VaeConv::load_causal_3x3x3(gpu, repo, &format!("{prefix}.residual.6"))?;
        let sc_key = format!("{prefix}.shortcut.weight");
        let shortcut = if repo.contains(&sc_key) {
            Some(VaeConv::load_1x1(gpu, repo, &format!("{prefix}.shortcut"))?)
        } else {
            None
        };
        Ok(Self {
            norm1_gamma,
            conv1,
            norm2_gamma,
            conv2,
            shortcut,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.norm1_gamma.byte_len()
            + self.conv1.memory_bytes()
            + self.norm2_gamma.byte_len()
            + self.conv2.memory_bytes()
            + self.shortcut.as_ref().map_or(0, VaeConv::memory_bytes)
    }

    fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        let mut batch = gpu.begin_batch()?;

        // Borrow `&x.buf` directly when `shortcut` is `None` (zero GPU/PCIe copy!).
        let skip_owned = match &self.shortcut {
            Some(sc) => Some(sc.forward_in_batch(gpu, &mut batch, scratch, x, None)?),
            None => None,
        };
        let skip_buf = skip_owned.as_ref().map_or(&x.buf, |s| &s.buf);

        // norm1 + SiLU
        let normed1 = VaeTensor::alloc(gpu, x.t, x.h, x.w, x.c)?;
        let rows1 = x.t * x.h * x.w;
        gpu.rmsnorm_bf16(
            &batch,
            x.buf.as_slice(),
            &self.norm1_gamma,
            normed1.buf.as_slice(),
            rows1,
            x.c,
            VAE_RMS_EPS,
        )?;
        gpu.ops().silu_bf16(
            &batch,
            normed1.buf.as_slice(),
            normed1.buf.as_slice(),
            rows1 * x.c,
        )?;

        // conv1 (causal cached) — keep `_old_cache1` alive until `batch.commit_and_wait()`.
        let (h1, _old_cache1) = self
            .conv1
            .forward_cached_in_batch(gpu, &mut batch, scratch, &normed1, feat_cache, feat_idx)?;

        // norm2 + SiLU
        let rows2 = h1.t * h1.h * h1.w;
        gpu.rmsnorm_bf16(
            &batch,
            h1.buf.as_slice(),
            &self.norm2_gamma,
            h1.buf.as_slice(),
            rows2,
            h1.c,
            VAE_RMS_EPS,
        )?;
        gpu.ops()
            .silu_bf16(&batch, h1.buf.as_slice(), h1.buf.as_slice(), rows2 * h1.c)?;

        // conv2 (causal cached) — keep `_old_cache2` alive until `batch.commit_and_wait()`.
        let (out, _old_cache2) = self
            .conv2
            .forward_cached_in_batch(gpu, &mut batch, scratch, &h1, feat_cache, feat_idx)?;

        // out += skip_buf
        gpu.add_bf16(
            &batch,
            out.buf.as_slice(),
            skip_buf.as_slice(),
            out.buf.as_slice(),
            out.t * out.h * out.w * out.c,
        )?;
        batch.commit_and_wait()?;
        scratch.release_retired();
        Ok(out)
    }
}

/// Wan VAE single-head 2D spatial `AttentionBlock` (in `middle.1`).
#[derive(Debug)]
struct AttentionBlock {
    norm_gamma: SharedBuffer,
    to_qkv: VaeConv,
    proj: VaeConv,
}

impl AttentionBlock {
    fn load(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        let norm_gamma =
            gpu.buffer_from_f32_as_bf16(&repo.load_f32_vec(&format!("{prefix}.norm.gamma"))?)?;
        let to_qkv = VaeConv::load_1x1(gpu, repo, &format!("{prefix}.to_qkv"))?;
        let proj = VaeConv::load_1x1(gpu, repo, &format!("{prefix}.proj"))?;
        Ok(Self {
            norm_gamma,
            to_qkv,
            proj,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.norm_gamma.byte_len() + self.to_qkv.memory_bytes() + self.proj.memory_bytes()
    }

    fn forward(&self, gpu: &WanGpu, x: &VaeTensor) -> Result<VaeTensor> {
        let hw = x.h * x.w;
        let c = x.c;
        let norm = VaeTensor::alloc(gpu, x.t, x.h, x.w, c)?;
        let qkv = VaeTensor::alloc(gpu, x.t, x.h, x.w, 3 * c)?;
        let attn = VaeTensor::alloc(gpu, x.t, x.h, x.w, c)?;
        let out = VaeTensor::alloc(gpu, x.t, x.h, x.w, c)?;

        let mut batch = gpu.begin_batch()?;
        gpu.rmsnorm_bf16(
            &batch,
            x.buf.as_slice(),
            &self.norm_gamma,
            norm.buf.as_slice(),
            x.t * hw,
            c,
            VAE_RMS_EPS,
        )?;
        gpu.linear_bf16_in_batch(
            &mut batch,
            norm.buf.as_slice(),
            &self.to_qkv.weight,
            Some(&self.to_qkv.bias),
            qkv.buf.as_slice(),
            x.t * hw,
            c,
            3 * c,
        )?;
        for ti in 0..x.t {
            let qkv_slice = qkv.buf.subslice(ti * hw * 3 * c * 2, hw * 3 * c * 2)?;
            let attn_slice = attn.buf.subslice(ti * hw * c * 2, hw * c * 2)?;
            gpu.vae_attn_bf16(&batch, qkv_slice, attn_slice, hw, c)?;
        }
        gpu.linear_bf16_in_batch(
            &mut batch,
            attn.buf.as_slice(),
            &self.proj.weight,
            Some(&self.proj.bias),
            out.buf.as_slice(),
            x.t * hw,
            c,
            c,
        )?;
        gpu.add_bf16(
            &batch,
            out.buf.as_slice(),
            x.buf.as_slice(),
            out.buf.as_slice(),
            x.t * hw * c,
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }
}

/// Resampling mode for Wan VAE `Resample` layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResampleMode {
    Upsample2d,
    Upsample3d,
    Downsample2d,
    Downsample3d,
}

/// Wan VAE `Resample` block (`upsample2d`, `upsample3d`, `downsample2d`, `downsample3d`).
#[derive(Debug)]
struct ResampleBlock {
    mode: ResampleMode,
    resample_conv: VaeConv,
    time_conv: Option<VaeConv>,
}

impl ResampleBlock {
    fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        prefix: &str,
        mode: ResampleMode,
    ) -> Result<Self> {
        let resample_prefix = format!("{prefix}.resample.1");
        let time_prefix = format!("{prefix}.time_conv");
        let (resample_conv, time_conv) = match mode {
            ResampleMode::Upsample2d => (
                VaeConv::load_2d_3x3_pad1(gpu, repo, &resample_prefix)?,
                None,
            ),
            ResampleMode::Upsample3d => (
                VaeConv::load_2d_3x3_pad1(gpu, repo, &resample_prefix)?,
                Some(VaeConv::load_time_conv_up(gpu, repo, &time_prefix)?),
            ),
            ResampleMode::Downsample2d => (
                VaeConv::load_2d_3x3_stride2(gpu, repo, &resample_prefix)?,
                None,
            ),
            ResampleMode::Downsample3d => (
                VaeConv::load_2d_3x3_stride2(gpu, repo, &resample_prefix)?,
                Some(VaeConv::load_time_conv_down(gpu, repo, &time_prefix)?),
            ),
        };
        Ok(Self {
            mode,
            resample_conv,
            time_conv,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.resample_conv.memory_bytes() + self.time_conv.as_ref().map_or(0, VaeConv::memory_bytes)
    }

    fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        match self.mode {
            ResampleMode::Upsample2d => {
                let mut batch = gpu.begin_batch()?;
                let up = VaeTensor::alloc(gpu, x.t, x.h * 2, x.w * 2, x.c)?;
                gpu.upsample_2x_nhwc_bf16(
                    &batch,
                    x.buf.as_slice(),
                    up.buf.as_slice(),
                    x.t,
                    x.h,
                    x.w,
                    x.c,
                )?;
                let out = self
                    .resample_conv
                    .forward_in_batch(gpu, &mut batch, scratch, &up, None)?;
                batch.commit_and_wait()?;
                scratch.release_retired();
                Ok(out)
            }
            ResampleMode::Upsample3d => {
                let idx = *feat_idx;
                *feat_idx += 1;

                let mut batch = gpu.begin_batch()?;
                let (_tc_out_keep, _old_cache_keep, x_time_owned) = match &feat_cache[idx] {
                    FeatCacheSlot::Empty => {
                        feat_cache[idx] = FeatCacheSlot::Rep;
                        (None, None, None)
                    }
                    FeatCacheSlot::Rep | FeatCacheSlot::Frames(_) => {
                        let prev_ref = match &feat_cache[idx] {
                            FeatCacheSlot::Frames(prev) => Some(prev),
                            FeatCacheSlot::Rep | FeatCacheSlot::Empty => None,
                        };
                        let next_cache =
                            x.build_next_cache_in_batch(gpu, &batch, prev_ref, true)?;
                        let tc = self.time_conv.as_ref().ok_or_else(|| {
                            WanError::Weight("upsample3d missing time_conv".to_owned())
                        })?;
                        let tc_out = tc.forward_in_batch(gpu, &mut batch, scratch, x, prev_ref)?;
                        let old_slot = std::mem::replace(
                            &mut feat_cache[idx],
                            FeatCacheSlot::Frames(next_cache),
                        );

                        let unshuffled = VaeTensor::alloc(gpu, x.t * 2, x.h, x.w, x.c)?;
                        gpu.time_unshuffle_2x_nhwc_bf16(
                            &batch,
                            tc_out.buf.as_slice(),
                            unshuffled.buf.as_slice(),
                            x.t,
                            x.h * x.w,
                            x.c,
                        )?;
                        (Some(tc_out), Some(old_slot), Some(unshuffled))
                    }
                };
                let x_time = x_time_owned.as_ref().unwrap_or(x);

                let up = VaeTensor::alloc(gpu, x_time.t, x_time.h * 2, x_time.w * 2, x_time.c)?;
                gpu.upsample_2x_nhwc_bf16(
                    &batch,
                    x_time.buf.as_slice(),
                    up.buf.as_slice(),
                    x_time.t,
                    x_time.h,
                    x_time.w,
                    x_time.c,
                )?;
                let out = self
                    .resample_conv
                    .forward_in_batch(gpu, &mut batch, scratch, &up, None)?;
                batch.commit_and_wait()?;
                scratch.release_retired();
                Ok(out)
            }
            ResampleMode::Downsample2d => self.resample_conv.forward(gpu, scratch, x, None),
            ResampleMode::Downsample3d => {
                let mut batch = gpu.begin_batch()?;
                let s_out = self
                    .resample_conv
                    .forward_in_batch(gpu, &mut batch, scratch, x, None)?;
                let idx = *feat_idx;
                *feat_idx += 1;

                match &feat_cache[idx] {
                    FeatCacheSlot::Empty => {
                        let cached = s_out.clone_gpu_in_batch(gpu, &batch)?;
                        feat_cache[idx] = FeatCacheSlot::Frames(cached);
                        batch.commit_and_wait()?;
                        scratch.release_retired();
                        Ok(s_out)
                    }
                    FeatCacheSlot::Frames(prev) => {
                        let prev_last = prev.last_frames_in_batch(gpu, &batch, 1)?;
                        let next_cache = s_out.last_frames_in_batch(gpu, &batch, 1)?;
                        let cat = VaeTensor::concat_t_in_batch(gpu, &batch, &prev_last, &s_out)?;
                        let tc = self.time_conv.as_ref().ok_or_else(|| {
                            WanError::Weight("downsample3d missing time_conv".to_owned())
                        })?;
                        let out = tc.forward_in_batch(gpu, &mut batch, scratch, &cat, None)?;
                        let _old_slot = std::mem::replace(
                            &mut feat_cache[idx],
                            FeatCacheSlot::Frames(next_cache),
                        );
                        batch.commit_and_wait()?;
                        scratch.release_retired();
                        Ok(out)
                    }
                    FeatCacheSlot::Rep => Err(WanError::InvalidInput(
                        "unexpected Rep sentinel in downsample3d".to_owned(),
                    )),
                }
            }
        }
    }
}

/// Wan 2.2 `AvgDown3D` parameter-free residual shortcut (exact match to `vae2_2.py`).
fn avg_down_3d(
    gpu: &WanGpu,
    x: &VaeTensor,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
) -> Result<VaeTensor> {
    let factor = factor_t * factor_s * factor_s;
    let group_size = (x.c * factor) / out_channels;
    let pad_t = (factor_t - (x.t % factor_t)) % factor_t;
    let t_pad = x.t + pad_t;
    let t_out = t_pad / factor_t;
    let h_out = x.h / factor_s;
    let w_out = x.w / factor_s;

    let src = gpu.read_bf16_as_f32(&x.buf, x.t * x.h * x.w * x.c)?;
    let mut dst = vec![0.0_f32; t_out * h_out * w_out * out_channels];
    let inv_g = 1.0 / (group_size as f32);

    for ot in 0..t_out {
        for oh in 0..h_out {
            for ow in 0..w_out {
                let dst_base = ((ot * h_out + oh) * w_out + ow) * out_channels;
                for ic in 0..x.c {
                    for dt in 0..factor_t {
                        let it_padded = ot * factor_t + dt;
                        let v_zero = it_padded < pad_t;
                        let it = it_padded.saturating_sub(pad_t);
                        for dh in 0..factor_s {
                            let ih = oh * factor_s + dh;
                            for dw in 0..factor_s {
                                let iw = ow * factor_s + dw;
                                let flat_c = ((ic * factor_t + dt) * factor_s + dh) * factor_s + dw;
                                let oc = flat_c / group_size;
                                if !v_zero {
                                    let val = src[((it * x.h + ih) * x.w + iw) * x.c + ic];
                                    dst[dst_base + oc] += val * inv_g;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let buf = gpu.buffer_from_f32_as_bf16(&dst)?;
    Ok(VaeTensor {
        buf,
        t: t_out,
        h: h_out,
        w: w_out,
        c: out_channels,
    })
}

/// Wan 2.2 `DupUp3D` parameter-free residual shortcut (exact match to `vae2_2.py`).
fn dup_up_3d(
    gpu: &WanGpu,
    x: &VaeTensor,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
    first_chunk: bool,
) -> Result<VaeTensor> {
    let factor = factor_t * factor_s * factor_s;
    let repeats = (out_channels * factor) / x.c;
    let t_full = x.t * factor_t;
    let t_start = if first_chunk { factor_t - 1 } else { 0 };
    let t_out = t_full - t_start;
    let h_out = x.h * factor_s;
    let w_out = x.w * factor_s;

    let src = gpu.read_bf16_as_f32(&x.buf, x.t * x.h * x.w * x.c)?;
    let mut dst = vec![0.0_f32; t_out * h_out * w_out * out_channels];

    for it in 0..x.t {
        for ih in 0..x.h {
            for iw in 0..x.w {
                let src_base = ((it * x.h + ih) * x.w + iw) * x.c;
                for oc in 0..out_channels {
                    for dt in 0..factor_t {
                        let ot_full = it * factor_t + dt;
                        if ot_full < t_start {
                            continue;
                        }
                        let ot = ot_full - t_start;
                        for dh in 0..factor_s {
                            let oh = ih * factor_s + dh;
                            for dw in 0..factor_s {
                                let ow = iw * factor_s + dw;
                                let flat_rep =
                                    ((oc * factor_t + dt) * factor_s + dh) * factor_s + dw;
                                let ic = flat_rep / repeats;
                                dst[((ot * h_out + oh) * w_out + ow) * out_channels + oc] =
                                    src[src_base + ic];
                            }
                        }
                    }
                }
            }
        }
    }

    let buf = gpu.buffer_from_f32_as_bf16(&dst)?;
    Ok(VaeTensor {
        buf,
        t: t_out,
        h: h_out,
        w: w_out,
        c: out_channels,
    })
}

/// Wan 2.2 `patchify(x, patch_size=2)`: `[T, H*p, W*p, C] -> [T, H, W, C*p*p]` with channel order
/// `(c * p + r) * p + q` where `q` is vertical (`h`) and `r` is horizontal (`w`).
pub fn patchify_nhwc_f32(
    x: &[f32],
    t: usize,
    h_in: usize,
    w_in: usize,
    c: usize,
    patch_size: usize,
) -> Vec<f32> {
    if patch_size <= 1 {
        return x.to_vec();
    }
    let h_out = h_in / patch_size;
    let w_out = w_in / patch_size;
    let c_out = c * patch_size * patch_size;
    let mut out = vec![0.0_f32; t * h_out * w_out * c_out];
    for ti in 0..t {
        for hi in 0..h_out {
            for wi in 0..w_out {
                let dst_base = ((ti * h_out + hi) * w_out + wi) * c_out;
                for ci in 0..c {
                    for r in 0..patch_size {
                        for q in 0..patch_size {
                            let ih = hi * patch_size + q;
                            let iw = wi * patch_size + r;
                            let oc = (ci * patch_size + r) * patch_size + q;
                            out[dst_base + oc] = x[((ti * h_in + ih) * w_in + iw) * c + ci];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Wan 2.2 `unpatchify(x, patch_size=2)`: inverse of [`patchify_nhwc_f32`].
pub fn unpatchify_nhwc_f32(
    x: &[f32],
    t: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    patch_size: usize,
) -> Vec<f32> {
    if patch_size <= 1 {
        return x.to_vec();
    }
    let h_out = h_in * patch_size;
    let w_out = w_in * patch_size;
    let c_in = c_out * patch_size * patch_size;
    let mut out = vec![0.0_f32; t * h_out * w_out * c_out];
    for ti in 0..t {
        for hi in 0..h_in {
            for wi in 0..w_in {
                let src_base = ((ti * h_in + hi) * w_in + wi) * c_in;
                for ci in 0..c_out {
                    for r in 0..patch_size {
                        for q in 0..patch_size {
                            let oh = hi * patch_size + q;
                            let ow = wi * patch_size + r;
                            let ic = (ci * patch_size + r) * patch_size + q;
                            out[((ti * h_out + oh) * w_out + ow) * c_out + ci] = x[src_base + ic];
                        }
                    }
                }
            }
        }
    }
    out
}

/// One encoder downsample stage (handles both flat Wan 2.1 and `Down_ResidualBlock` Wan 2.2).
#[derive(Debug)]
struct EncoderStage {
    res_blocks: Vec<ResidualBlock>,
    resample: Option<ResampleBlock>,
    /// Present for Wan 2.2 (`AvgDown3D` shortcut params: `(out_channels, factor_t, factor_s)`).
    avg_shortcut: Option<(usize, usize, usize)>,
}

impl EncoderStage {
    fn memory_bytes(&self) -> usize {
        self.res_blocks
            .iter()
            .map(ResidualBlock::memory_bytes)
            .sum::<usize>()
            + self
                .resample
                .as_ref()
                .map_or(0, ResampleBlock::memory_bytes)
    }

    fn conv_cache_slots(&self) -> usize {
        self.res_blocks.len() * 2
            + usize::from(
                self.resample
                    .as_ref()
                    .is_some_and(|r| r.mode == ResampleMode::Downsample3d),
            )
    }

    fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        let shortcut = match self.avg_shortcut {
            Some((out_c, ft, fs)) => Some(avg_down_3d(gpu, &x, out_c, ft, fs)?),
            None => None,
        };
        let mut h = x;
        for rb in &self.res_blocks {
            h = rb.forward(gpu, scratch, &h, feat_cache, feat_idx)?;
        }
        if let Some(rs) = &self.resample {
            h = rs.forward(gpu, scratch, &h, feat_cache, feat_idx)?;
        }
        if let Some(sc) = shortcut {
            let batch = gpu.begin_batch()?;
            gpu.add_bf16(
                &batch,
                h.buf.as_slice(),
                sc.buf.as_slice(),
                h.buf.as_slice(),
                h.t * h.h * h.w * h.c,
            )?;
            batch.commit_and_wait()?;
        }
        Ok(h)
    }
}

/// One decoder upsample stage (handles both flat Wan 2.1 and `Up_ResidualBlock` Wan 2.2).
#[derive(Debug)]
struct DecoderStage {
    res_blocks: Vec<ResidualBlock>,
    resample: Option<ResampleBlock>,
    /// Present for Wan 2.2 (`DupUp3D` shortcut params: `(out_channels, factor_t, factor_s)`).
    dup_shortcut: Option<(usize, usize, usize)>,
}

impl DecoderStage {
    fn memory_bytes(&self) -> usize {
        self.res_blocks
            .iter()
            .map(ResidualBlock::memory_bytes)
            .sum::<usize>()
            + self
                .resample
                .as_ref()
                .map_or(0, ResampleBlock::memory_bytes)
    }

    fn conv_cache_slots(&self) -> usize {
        self.res_blocks.len() * 2
            + usize::from(
                self.resample
                    .as_ref()
                    .is_some_and(|r| r.mode == ResampleMode::Upsample3d),
            )
    }

    fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
        first_chunk: bool,
    ) -> Result<VaeTensor> {
        let shortcut = match self.dup_shortcut {
            Some((out_c, ft, fs)) => Some(dup_up_3d(gpu, &x, out_c, ft, fs, first_chunk)?),
            None => None,
        };
        let mut h = x;
        for rb in &self.res_blocks {
            h = rb.forward(gpu, scratch, &h, feat_cache, feat_idx)?;
        }
        if let Some(rs) = &self.resample {
            h = rs.forward(gpu, scratch, &h, feat_cache, feat_idx)?;
        }
        if let Some(sc) = shortcut {
            let batch = gpu.begin_batch()?;
            gpu.add_bf16(
                &batch,
                h.buf.as_slice(),
                sc.buf.as_slice(),
                h.buf.as_slice(),
                h.t * h.h * h.w * h.c,
            )?;
            batch.commit_and_wait()?;
        }
        Ok(h)
    }
}

/// Complete Wan 2.1 / Wan 2.2 Causal 3D Video VAE supporting both `encode_frames` (I2V) and
/// `decode_latents` (T2V / I2V).
#[derive(Debug)]
pub struct WanVae {
    cfg: WanVaeConfig,
    // Encoder
    enc_conv1: VaeConv,
    enc_stages: Vec<EncoderStage>,
    enc_mid_0: ResidualBlock,
    enc_mid_1: AttentionBlock,
    enc_mid_2: ResidualBlock,
    enc_head_norm: SharedBuffer,
    enc_head_conv: VaeConv,
    quant_conv: VaeConv,
    // Decoder
    post_quant_conv: VaeConv,
    dec_conv1: VaeConv,
    dec_mid_0: ResidualBlock,
    dec_mid_1: AttentionBlock,
    dec_mid_2: ResidualBlock,
    dec_stages: Vec<DecoderStage>,
    dec_head_norm: SharedBuffer,
    dec_head_conv: VaeConv,
}

impl WanVae {
    /// Loads a Wan 2.1 (`wan_2.1_vae.safetensors`) or Wan 2.2 (`wan2.2_vae.safetensors`) VAE
    /// checkpoint onto `gpu`.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] on missing tensors or layout mismatch.
    pub fn load(gpu: &WanGpu, cfg: WanVaeConfig, path: &Path) -> Result<Self> {
        let repo = SafetensorsRepo::open_files(&[path.to_path_buf()])?;

        let quant_conv = VaeConv::load_1x1(gpu, &repo, "conv1")?;
        let post_quant_conv = VaeConv::load_1x1(gpu, &repo, "conv2")?;

        let enc_conv1 = VaeConv::load_causal_3x3x3(gpu, &repo, "encoder.conv1")?;
        let enc_mid_0 = ResidualBlock::load(gpu, &repo, "encoder.middle.0")?;
        let enc_mid_1 = AttentionBlock::load(gpu, &repo, "encoder.middle.1")?;
        let enc_mid_2 = ResidualBlock::load(gpu, &repo, "encoder.middle.2")?;
        let enc_head_norm =
            gpu.buffer_from_f32_as_bf16(&repo.load_f32_vec("encoder.head.0.gamma")?)?;
        let enc_head_conv = VaeConv::load_causal_3x3x3(gpu, &repo, "encoder.head.2")?;

        let dec_conv1 = VaeConv::load_causal_3x3x3(gpu, &repo, "decoder.conv1")?;
        let dec_mid_0 = ResidualBlock::load(gpu, &repo, "decoder.middle.0")?;
        let dec_mid_1 = AttentionBlock::load(gpu, &repo, "decoder.middle.1")?;
        let dec_mid_2 = ResidualBlock::load(gpu, &repo, "decoder.middle.2")?;
        let dec_head_norm =
            gpu.buffer_from_f32_as_bf16(&repo.load_f32_vec("decoder.head.0.gamma")?)?;
        let dec_head_conv = VaeConv::load_causal_3x3x3(gpu, &repo, "decoder.head.2")?;

        let (enc_stages, dec_stages) = match cfg.version {
            WanVaeVersion::Wan21 => {
                // Flat encoder.downsamples.{0..10}:
                // stage 0: res 0,1 + downsample2d 2
                // stage 1: res 3,4 + downsample3d 5
                // stage 2: res 6,7 + downsample3d 8
                // stage 3: res 9,10
                let enc_stages = vec![
                    EncoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.0")?,
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.1")?,
                        ],
                        resample: Some(ResampleBlock::load(
                            gpu,
                            &repo,
                            "encoder.downsamples.2",
                            ResampleMode::Downsample2d,
                        )?),
                        avg_shortcut: None,
                    },
                    EncoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.3")?,
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.4")?,
                        ],
                        resample: Some(ResampleBlock::load(
                            gpu,
                            &repo,
                            "encoder.downsamples.5",
                            ResampleMode::Downsample3d,
                        )?),
                        avg_shortcut: None,
                    },
                    EncoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.6")?,
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.7")?,
                        ],
                        resample: Some(ResampleBlock::load(
                            gpu,
                            &repo,
                            "encoder.downsamples.8",
                            ResampleMode::Downsample3d,
                        )?),
                        avg_shortcut: None,
                    },
                    EncoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.9")?,
                            ResidualBlock::load(gpu, &repo, "encoder.downsamples.10")?,
                        ],
                        resample: None,
                        avg_shortcut: None,
                    },
                ];

                // Flat decoder.upsamples.{0..14}:
                // stage 0: res 0,1,2 + upsample3d 3
                // stage 1: res 4,5,6 + upsample3d 7
                // stage 2: res 8,9,10 + upsample2d 11
                // stage 3: res 12,13,14
                let dec_stages = vec![
                    DecoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.0")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.1")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.2")?,
                        ],
                        resample: Some(ResampleBlock::load(
                            gpu,
                            &repo,
                            "decoder.upsamples.3",
                            ResampleMode::Upsample3d,
                        )?),
                        dup_shortcut: None,
                    },
                    DecoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.4")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.5")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.6")?,
                        ],
                        resample: Some(ResampleBlock::load(
                            gpu,
                            &repo,
                            "decoder.upsamples.7",
                            ResampleMode::Upsample3d,
                        )?),
                        dup_shortcut: None,
                    },
                    DecoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.8")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.9")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.10")?,
                        ],
                        resample: Some(ResampleBlock::load(
                            gpu,
                            &repo,
                            "decoder.upsamples.11",
                            ResampleMode::Upsample2d,
                        )?),
                        dup_shortcut: None,
                    },
                    DecoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.12")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.13")?,
                            ResidualBlock::load(gpu, &repo, "decoder.upsamples.14")?,
                        ],
                        resample: None,
                        dup_shortcut: None,
                    },
                ];
                (enc_stages, dec_stages)
            }
            WanVaeVersion::Wan22 => {
                // Nested encoder.downsamples.{s}.downsamples.{0,1,(2)} with AvgDown3D shortcuts:
                // dims = [160, 160, 320, 640, 640], temperal_downsample = [false, true, true]
                let enc_dims = [160usize, 320, 640, 640];
                let enc_t_down = [false, true, true, false];
                let mut enc_stages = Vec::with_capacity(4);
                for s in 0..4 {
                    let p = format!("encoder.downsamples.{s}.downsamples");
                    let down_flag = s != 3;
                    let resample = if down_flag {
                        let mode = if enc_t_down[s] {
                            ResampleMode::Downsample3d
                        } else {
                            ResampleMode::Downsample2d
                        };
                        Some(ResampleBlock::load(gpu, &repo, &format!("{p}.2"), mode)?)
                    } else {
                        None
                    };
                    enc_stages.push(EncoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, &format!("{p}.0"))?,
                            ResidualBlock::load(gpu, &repo, &format!("{p}.1"))?,
                        ],
                        resample,
                        avg_shortcut: Some((
                            enc_dims[s],
                            if enc_t_down[s] { 2 } else { 1 },
                            if down_flag { 2 } else { 1 },
                        )),
                    });
                }

                // Nested decoder.upsamples.{s}.upsamples.{0,1,2,(3)} with DupUp3D shortcuts:
                // dec_dims = [1024, 1024, 512, 256], temperal_upsample = [true, true, false]
                let dec_dims = [1024usize, 1024, 512, 256];
                let dec_t_up = [true, true, false, false];
                let mut dec_stages = Vec::with_capacity(4);
                for s in 0..4 {
                    let p = format!("decoder.upsamples.{s}.upsamples");
                    let up_flag = s != 3;
                    let resample = if up_flag {
                        let mode = if dec_t_up[s] {
                            ResampleMode::Upsample3d
                        } else {
                            ResampleMode::Upsample2d
                        };
                        Some(ResampleBlock::load(gpu, &repo, &format!("{p}.3"), mode)?)
                    } else {
                        None
                    };
                    dec_stages.push(DecoderStage {
                        res_blocks: vec![
                            ResidualBlock::load(gpu, &repo, &format!("{p}.0"))?,
                            ResidualBlock::load(gpu, &repo, &format!("{p}.1"))?,
                            ResidualBlock::load(gpu, &repo, &format!("{p}.2"))?,
                        ],
                        resample,
                        dup_shortcut: up_flag.then_some((
                            dec_dims[s],
                            if dec_t_up[s] { 2 } else { 1 },
                            2,
                        )),
                    });
                }
                (enc_stages, dec_stages)
            }
        };

        let vae = Self {
            cfg,
            enc_conv1,
            enc_stages,
            enc_mid_0,
            enc_mid_1,
            enc_mid_2,
            enc_head_norm,
            enc_head_conv,
            quant_conv,
            post_quant_conv,
            dec_conv1,
            dec_mid_0,
            dec_mid_1,
            dec_mid_2,
            dec_stages,
            dec_head_norm,
            dec_head_conv,
        };
        tracing::info!(
            version = ?vae.cfg.version,
            z_dim = vae.cfg.z_dim,
            gpu_mib = vae.memory_bytes() / (1024 * 1024),
            "loaded Wan 3D VAE"
        );
        Ok(vae)
    }

    /// VAE configuration.
    #[must_use]
    pub const fn config(&self) -> &WanVaeConfig {
        &self.cfg
    }

    /// Total GPU weight bytes held by this VAE.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.enc_conv1.memory_bytes()
            + self
                .enc_stages
                .iter()
                .map(EncoderStage::memory_bytes)
                .sum::<usize>()
            + self.enc_mid_0.memory_bytes()
            + self.enc_mid_1.memory_bytes()
            + self.enc_mid_2.memory_bytes()
            + self.enc_head_norm.byte_len()
            + self.enc_head_conv.memory_bytes()
            + self.quant_conv.memory_bytes()
            + self.post_quant_conv.memory_bytes()
            + self.dec_conv1.memory_bytes()
            + self.dec_mid_0.memory_bytes()
            + self.dec_mid_1.memory_bytes()
            + self.dec_mid_2.memory_bytes()
            + self
                .dec_stages
                .iter()
                .map(DecoderStage::memory_bytes)
                .sum::<usize>()
            + self.dec_head_norm.byte_len()
            + self.dec_head_conv.memory_bytes()
    }

    fn enc_cache_count(&self) -> usize {
        1 + self
            .enc_stages
            .iter()
            .map(EncoderStage::conv_cache_slots)
            .sum::<usize>()
            + 4
            + 1
    }

    fn dec_cache_count(&self) -> usize {
        1 + 4
            + self
                .dec_stages
                .iter()
                .map(DecoderStage::conv_cache_slots)
                .sum::<usize>()
            + 1
    }

    fn run_encoder_chunk(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        chunk: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
    ) -> Result<VaeTensor> {
        let mut feat_idx = 0usize;
        let mut h =
            self.enc_conv1
                .forward_cached(gpu, scratch, chunk, feat_cache, &mut feat_idx)?;
        for stage in &self.enc_stages {
            h = stage.forward(gpu, scratch, h, feat_cache, &mut feat_idx)?;
        }
        h = self
            .enc_mid_0
            .forward(gpu, scratch, &h, feat_cache, &mut feat_idx)?;
        h = self.enc_mid_1.forward(gpu, &h)?;
        h = self
            .enc_mid_2
            .forward(gpu, scratch, &h, feat_cache, &mut feat_idx)?;

        let rows = h.t * h.h * h.w;
        let mut batch = gpu.begin_batch()?;
        gpu.rmsnorm_bf16(
            &batch,
            h.buf.as_slice(),
            &self.enc_head_norm,
            h.buf.as_slice(),
            rows,
            h.c,
            VAE_RMS_EPS,
        )?;
        gpu.ops()
            .silu_bf16(&batch, h.buf.as_slice(), h.buf.as_slice(), rows * h.c)?;
        let (out, _old_slot) = self.enc_head_conv.forward_cached_in_batch(
            gpu,
            &mut batch,
            scratch,
            &h,
            feat_cache,
            &mut feat_idx,
        )?;
        batch.commit_and_wait()?;
        scratch.release_retired();
        Ok(out)
    }

    fn run_decoder_chunk(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        chunk: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        first_chunk: bool,
    ) -> Result<VaeTensor> {
        let mut feat_idx = 0usize;
        let mut h =
            self.dec_conv1
                .forward_cached(gpu, scratch, chunk, feat_cache, &mut feat_idx)?;
        h = self
            .dec_mid_0
            .forward(gpu, scratch, &h, feat_cache, &mut feat_idx)?;
        h = self.dec_mid_1.forward(gpu, &h)?;
        h = self
            .dec_mid_2
            .forward(gpu, scratch, &h, feat_cache, &mut feat_idx)?;
        for stage in &self.dec_stages {
            h = stage.forward(gpu, scratch, h, feat_cache, &mut feat_idx, first_chunk)?;
        }

        let rows = h.t * h.h * h.w;
        let mut batch = gpu.begin_batch()?;
        gpu.rmsnorm_bf16(
            &batch,
            h.buf.as_slice(),
            &self.dec_head_norm,
            h.buf.as_slice(),
            rows,
            h.c,
            VAE_RMS_EPS,
        )?;
        gpu.ops()
            .silu_bf16(&batch, h.buf.as_slice(), h.buf.as_slice(), rows * h.c)?;
        let (out, _old_slot) = self.dec_head_conv.forward_cached_in_batch(
            gpu,
            &mut batch,
            scratch,
            &h,
            feat_cache,
            &mut feat_idx,
        )?;
        batch.commit_and_wait()?;
        scratch.release_retired();
        Ok(out)
    }

    /// Encodes a video clip of RGB24 frames (`num_frames == 1 || (num_frames - 1) % 4 == 0`) into
    /// normalized latents `[z_dim, t_lat, h_lat, w_lat]` (`NCTHW` FP32).
    ///
    /// For I2V first-frame conditioning on `Wan2.2-I2V-A14B`, pass a clip of `num_frames` where
    /// frame `0` is the conditioning image and frames `1..num_frames` are zero-filled (or pass
    /// `&[first_frame]` for single-frame TI2V-5B anchor encoding).
    ///
    /// # Errors
    /// Returns [`WanError`] on invalid dimensions or GPU execution error.
    pub fn encode_frames(
        &self,
        gpu: &WanGpu,
        frames: &[RgbFrame],
    ) -> Result<(Vec<f32>, usize, usize, usize)> {
        if frames.is_empty() {
            return Err(WanError::InvalidInput(
                "encode_frames requires >= 1 frame".to_owned(),
            ));
        }
        let num_frames = frames.len();
        if num_frames > 1 && !(num_frames - 1).is_multiple_of(4) {
            return Err(WanError::InvalidInput(format!(
                "Wan VAE requires 4*k+1 frames, got {num_frames}"
            )));
        }
        let h_px = frames[0].height;
        let w_px = frames[0].width;
        let sd = self.cfg.spatial_scale;
        if !h_px.is_multiple_of(sd) || !w_px.is_multiple_of(sd) {
            return Err(WanError::InvalidInput(format!(
                "frame size {w_px}x{h_px} must be divisible by {sd}"
            )));
        }

        // Convert RGB24 [0..255] -> [-1.0, 1.0] in `[T, H, W, 3]`, then patchify for Wan 2.2.
        let mut rgb_f32 = vec![0.0_f32; num_frames * h_px * w_px * 3];
        for (ti, frame) in frames.iter().enumerate() {
            let expected = h_px * w_px * 3;
            if frame.rgb.len() != expected {
                return Err(WanError::InvalidInput(
                    "RgbFrame data length mismatch".to_owned(),
                ));
            }
            let dst = &mut rgb_f32[ti * expected..(ti + 1) * expected];
            for (d, &u) in dst.iter_mut().zip(&frame.rgb) {
                *d = (f32::from(u) / 127.5) - 1.0;
            }
        }

        let ps = self.cfg.patch_size;
        let (x_f32, h_in, w_in, c_in) = if ps > 1 {
            (
                patchify_nhwc_f32(&rgb_f32, num_frames, h_px, w_px, 3, ps),
                h_px / ps,
                w_px / ps,
                3 * ps * ps,
            )
        } else {
            (rgb_f32, h_px, w_px, 3)
        };

        let mut scratch = VaeScratch::default();
        let mut feat_cache: Vec<FeatCacheSlot> = (0..self.enc_cache_count())
            .map(|_| FeatCacheSlot::Empty)
            .collect();

        let iter_count = 1 + (num_frames - 1) / 4;
        let frame_elems = h_in * w_in * c_in;
        let mut enc_out: Option<VaeTensor> = None;

        for i in 0..iter_count {
            let (t_start, t_end) = if i == 0 {
                (0, 1)
            } else {
                (1 + 4 * (i - 1), 1 + 4 * i)
            };
            let chunk_f32 = &x_f32[t_start * frame_elems..t_end * frame_elems];
            let chunk = VaeTensor {
                buf: gpu.buffer_from_f32_as_bf16(chunk_f32)?,
                t: t_end - t_start,
                h: h_in,
                w: w_in,
                c: c_in,
            };
            let out_chunk = self.run_encoder_chunk(gpu, &mut scratch, &chunk, &mut feat_cache)?;
            enc_out = Some(match enc_out {
                None => out_chunk,
                Some(prev) => VaeTensor::concat_t(gpu, &prev, &out_chunk)?,
            });
        }

        let enc_tensor =
            enc_out.ok_or_else(|| WanError::InvalidInput("empty encoder output".to_owned()))?;
        let moments = self
            .quant_conv
            .forward(gpu, &mut scratch, &enc_tensor, None)?;
        let t_lat = moments.t;
        let h_lat = moments.h;
        let w_lat = moments.w;
        let z_dim = self.cfg.z_dim;

        // Take deterministic posterior mean `mu = moments[..., 0..z_dim]` and normalize
        // `(mu - mean) / std`, converting `[T, H, W, 2*z_dim]` -> `[z_dim, T, H, W]` FP32.
        let moments_f32 = gpu.read_bf16_as_f32(&moments.buf, t_lat * h_lat * w_lat * 2 * z_dim)?;
        let mut latents = vec![0.0_f32; z_dim * t_lat * h_lat * w_lat];
        for ti in 0..t_lat {
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    let src_base = ((ti * h_lat + hi) * w_lat + wi) * (2 * z_dim);
                    for c in 0..z_dim {
                        let mu = moments_f32[src_base + c];
                        let norm = (mu - self.cfg.latents_mean[c]) / self.cfg.latents_std[c];
                        latents[((c * t_lat + ti) * h_lat + hi) * w_lat + wi] = norm;
                    }
                }
            }
        }
        Ok((latents, t_lat, h_lat, w_lat))
    }

    /// Decodes normalized latents `[z_dim, t_lat, h_lat, w_lat]` (`NCTHW` FP32) into clamped
    /// RGB24 video frames (`num_frames = 1 + (t_lat - 1) * 4`).
    ///
    /// # Errors
    /// Returns [`WanError`] on shape mismatch or GPU execution error.
    pub fn decode_latents(
        &self,
        gpu: &WanGpu,
        latents: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<RgbFrame>> {
        let z_dim = self.cfg.z_dim;
        let expected = z_dim * t_lat * h_lat * w_lat;
        if latents.len() != expected {
            return Err(WanError::InvalidInput(format!(
                "decode_latents len {} != expected {}",
                latents.len(),
                expected
            )));
        }

        // Denormalize `z = z * std + mean` and transpose `[z_dim, T, H, W]` -> `[T, H, W, z_dim]`.
        let mut z_nhwc = vec![0.0_f32; expected];
        for ti in 0..t_lat {
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    let dst_base = ((ti * h_lat + hi) * w_lat + wi) * z_dim;
                    for c in 0..z_dim {
                        let val = latents[((c * t_lat + ti) * h_lat + hi) * w_lat + wi];
                        z_nhwc[dst_base + c] =
                            val * self.cfg.latents_std[c] + self.cfg.latents_mean[c];
                    }
                }
            }
        }

        let mut scratch = VaeScratch::default();
        let z_tensor = VaeTensor {
            buf: gpu.buffer_from_f32_as_bf16(&z_nhwc)?,
            t: t_lat,
            h: h_lat,
            w: w_lat,
            c: z_dim,
        };
        let post_z = self
            .post_quant_conv
            .forward(gpu, &mut scratch, &z_tensor, None)?;

        let mut feat_cache: Vec<FeatCacheSlot> = (0..self.dec_cache_count())
            .map(|_| FeatCacheSlot::Empty)
            .collect();

        let frame_elems = h_lat * w_lat * z_dim;
        let frame_bytes = frame_elems * 2;
        let mut frames = Vec::with_capacity(1 + (t_lat.saturating_sub(1)) * 4);
        let ps = self.cfg.patch_size;

        for ti in 0..t_lat {
            let chunk = VaeTensor::alloc(gpu, 1, h_lat, w_lat, z_dim)?;
            let batch = gpu.begin_batch()?;
            gpu.copy_u16(
                &batch,
                post_z.buf.subslice(ti * frame_bytes, frame_bytes)?,
                chunk.buf.as_slice(),
                frame_elems,
            )?;
            batch.commit_and_wait()?;

            let dec_chunk =
                self.run_decoder_chunk(gpu, &mut scratch, &chunk, &mut feat_cache, ti == 0)?;
            let dec_f32 = gpu.read_bf16_as_f32(
                &dec_chunk.buf,
                dec_chunk.t * dec_chunk.h * dec_chunk.w * dec_chunk.c,
            )?;

            let (rgb_f32, h_out, w_out) = if ps > 1 {
                (
                    unpatchify_nhwc_f32(&dec_f32, dec_chunk.t, dec_chunk.h, dec_chunk.w, 3, ps),
                    dec_chunk.h * ps,
                    dec_chunk.w * ps,
                )
            } else {
                (dec_f32, dec_chunk.h, dec_chunk.w)
            };

            let px_per_frame = h_out * w_out * 3;
            for f in 0..dec_chunk.t {
                let src = &rgb_f32[f * px_per_frame..(f + 1) * px_per_frame];
                let mut rgb = Vec::with_capacity(px_per_frame);
                for &v in src {
                    let clamped = v.clamp(-1.0, 1.0);
                    let u = ((clamped + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    rgb.push(u);
                }
                frames.push(RgbFrame {
                    width: w_out,
                    height: h_out,
                    rgb,
                });
            }
        }

        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_invert_wan22_patchify_and_unpatchify_exactly() {
        let (t, h, w, c) = (3, 8, 12, 3);
        let input: Vec<f32> = (0..(t * h * w * c))
            .map(|i| (i as f32) * 0.125 - 4.0)
            .collect();
        let patched = patchify_nhwc_f32(&input, t, h, w, c, 2);
        assert_eq!(patched.len(), t * (h / 2) * (w / 2) * (c * 4));
        let restored = unpatchify_nhwc_f32(&patched, t, h / 2, w / 2, c, 2);
        assert_eq!(restored, input);
    }

    #[test]
    fn test_should_match_wan22_patchify_channel_order_c_r_q() {
        // Single 1x2x2x3 frame: pixel (q, r) for channel c maps to channel (c*2 + r)*2 + q.
        let mut x = vec![0.0_f32; 2 * 2 * 3];
        for q in 0..2 {
            for r in 0..2 {
                for c in 0..3 {
                    x[(q * 2 + r) * 3 + c] = (c * 100 + q * 10 + r) as f32;
                }
            }
        }
        let p = patchify_nhwc_f32(&x, 1, 2, 2, 3, 2);
        assert_eq!(p.len(), 12);
        // For c=1, r=1, q=0 -> oc = (1*2 + 1)*2 + 0 = 6 -> value = 101.0
        assert!((p[6] - 101.0).abs() < 1e-6);
        // For c=2, r=0, q=1 -> oc = (2*2 + 0)*2 + 1 = 9 -> value = 210.0
        assert!((p[9] - 210.0).abs() < 1e-6);
    }
}

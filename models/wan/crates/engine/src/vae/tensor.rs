//! GPU activation tensors, reusable im2col scratch, causal cache slots, and Wan 2.2 spatial
//! patchify / residual resampling helpers for the Causal 3D Video VAE.
use tensa_core::SafetensorsRepo;

use crate::core::{Result, ScopedBatch, SharedBuffer, WanError, WanGpu};

/// Temporal cache depth for Wan causal 3D convolutions (`CACHE_T = 2` in `vae2_1.py` /
/// `vae2_2.py`).
pub(super) const CACHE_T: usize = 2;

/// Target upper bound on im2col scratch bytes per strip (`64 MiB`).
pub(super) const MAX_IM2COL_STRIP_BYTES: usize = 64 * 1024 * 1024;

/// PyTorch `F.normalize` default epsilon for `RMS_norm`.
pub(super) const VAE_RMS_EPS: f32 = 1e-12;

/// Loads an F32 tensor from `repo` and uploads it as BF16 onto `gpu`.
pub(super) fn load_bf16_buf(
    gpu: &WanGpu,
    repo: &SafetensorsRepo,
    key: &str,
) -> Result<SharedBuffer> {
    gpu.buffer_from_f32_as_bf16(&repo.load_f32_vec(key)?)
}

/// Encodes `RMS_norm(src, gamma, VAE_RMS_EPS) -> SiLU` into `batch` (`dst` may alias `src`).
pub(super) fn rmsnorm_silu_in_batch(
    gpu: &WanGpu,
    batch: &ScopedBatch,
    src: &VaeTensor,
    gamma: &SharedBuffer,
    dst: &VaeTensor,
) -> Result<()> {
    let rows = src.t * src.h * src.w;
    gpu.rmsnorm_bf16(
        batch,
        src.buf.as_slice(),
        gamma,
        dst.buf.as_slice(),
        rows,
        src.c,
        VAE_RMS_EPS,
    )?;
    gpu.ops()
        .silu_bf16(batch, dst.buf.as_slice(), dst.buf.as_slice(), rows * src.c)?;
    Ok(())
}

/// Reusable GPU im2col scratch buffer and deferred-drop queues shared across all 3D VAE
/// convolutions in a single `encode_frames` or `decode_latents` call.
#[derive(Debug, Default)]
pub(super) struct VaeScratch {
    cols_buf: Option<SharedBuffer>,
    /// Old scratch buffers retired during an in-flight batch; cleared after `commit_and_wait()`.
    retired: Vec<SharedBuffer>,
    /// Replaced causal cache slots kept alive until the active batch commits and finishes.
    retired_slots: Vec<FeatCacheSlot>,
}

impl VaeScratch {
    pub(super) fn cols_buf(
        &mut self,
        gpu: &WanGpu,
        required_bytes: usize,
    ) -> Result<&SharedBuffer> {
        if self
            .cols_buf
            .as_ref()
            .is_none_or(|b| b.byte_len() < required_bytes)
        {
            let new_buf = gpu.alloc_buffer(required_bytes.max(MAX_IM2COL_STRIP_BYTES))?;
            if let Some(old) = self.cols_buf.replace(new_buf) {
                self.retired.push(old);
            }
        }
        self.cols_buf
            .as_ref()
            .ok_or_else(|| WanError::InvalidInput("missing VAE im2col scratch".to_owned()))
    }

    /// Defers dropping a replaced cache slot until `finish_batch` waits for GPU completion.
    pub(super) fn retire_slot(&mut self, slot: FeatCacheSlot) {
        self.retired_slots.push(slot);
    }

    /// Commits `batch`, waits for completion, and releases all retired buffers and cache slots.
    pub(super) fn finish_batch(&mut self, batch: ScopedBatch) -> Result<()> {
        batch.commit_and_wait()?;
        self.retired.clear();
        self.retired_slots.clear();
        Ok(())
    }
}

/// Channel-last `[T, H, W, C]` BF16 GPU activation tensor.
#[derive(Debug)]
pub(super) struct VaeTensor {
    pub(super) buf: SharedBuffer,
    pub(super) t: usize,
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) c: usize,
}

impl VaeTensor {
    pub(super) fn alloc(gpu: &WanGpu, t: usize, h: usize, w: usize, c: usize) -> Result<Self> {
        let elems = t
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .and_then(|v| v.checked_mul(c))
            .ok_or_else(|| WanError::InvalidInput("VAE tensor dimensions overflow".to_owned()))?;
        Ok(Self {
            buf: gpu.alloc_buffer(elems * 2)?,
            t,
            h,
            w,
            c,
        })
    }

    pub(super) const fn frame_elems(&self) -> usize {
        self.h * self.w * self.c
    }

    pub(super) const fn elems(&self) -> usize {
        self.t * self.frame_elems()
    }

    /// Extracts the last `n = count.min(self.t)` frames on GPU as a contiguous `[n, H, W, C]`
    /// tensor without PCIe roundtrips.
    pub(super) fn last_frames_in_batch(
        &self,
        gpu: &WanGpu,
        batch: &ScopedBatch,
        count: usize,
    ) -> Result<Self> {
        let n = count.min(self.t);
        let frame_elems = self.frame_elems();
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
    pub(super) fn build_next_cache_in_batch(
        &self,
        gpu: &WanGpu,
        batch: &ScopedBatch,
        prev_opt: Option<&Self>,
        zero_pad_if_missing: bool,
    ) -> Result<Self> {
        if self.t >= CACHE_T {
            return self.last_frames_in_batch(gpu, batch, CACHE_T);
        }
        let frame_elems = self.frame_elems();
        let frame_bytes = frame_elems * 2;
        if let Some(prev) = prev_opt {
            let dst = Self::alloc(gpu, 1 + self.t, self.h, self.w, self.c)?;
            let prev_last = prev.buf.subslice((prev.t - 1) * frame_bytes, frame_bytes)?;
            gpu.copy_u16(
                batch,
                prev_last,
                dst.buf.subslice(0, frame_bytes)?,
                frame_elems,
            )?;
            gpu.copy_u16(
                batch,
                self.buf.as_slice(),
                dst.buf.subslice(frame_bytes, self.t * frame_bytes)?,
                self.t * frame_elems,
            )?;
            return Ok(dst);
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
        self.last_frames_in_batch(gpu, batch, self.t)
    }

    /// Concatenates two tensors `[t_a, H, W, C]` and `[t_b, H, W, C]` along the temporal axis on
    /// GPU.
    pub(super) fn concat_t_in_batch(
        gpu: &WanGpu,
        batch: &ScopedBatch,
        a: &Self,
        b: &Self,
    ) -> Result<Self> {
        if a.h != b.h || a.w != b.w || a.c != b.c {
            return Err(WanError::InvalidInput(format!(
                "concat_t shape mismatch: ({},{},{}) vs ({},{},{})",
                a.h, a.w, a.c, b.h, b.w, b.c
            )));
        }
        let (a_elems, b_elems) = (a.elems(), b.elems());
        let (a_bytes, b_bytes) = (a_elems * 2, b_elems * 2);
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
    pub(super) fn concat_t(gpu: &WanGpu, a: &Self, b: &Self) -> Result<Self> {
        let batch = gpu.begin_batch()?;
        let out = Self::concat_t_in_batch(gpu, &batch, a, b)?;
        batch.commit_and_wait()?;
        Ok(out)
    }
}

/// Per-convolution temporal cache slot matching `feat_cache` in `vae2_1.py` / `vae2_2.py`.
#[derive(Debug)]
pub(super) enum FeatCacheSlot {
    Empty,
    /// Sentinel `"Rep"` used by `Resample::upsample3d` on chunk 0.
    Rep,
    Frames(VaeTensor),
}

/// Wan 2.2 `AvgDown3D` parameter-free residual shortcut (exact match to `vae2_2.py`).
pub(super) fn avg_down_3d(
    gpu: &WanGpu,
    x: &VaeTensor,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
) -> Result<VaeTensor> {
    let group_size = (x.c * factor_t * factor_s * factor_s) / out_channels;
    let pad_t = (factor_t - (x.t % factor_t)) % factor_t;
    let (t_out, h_out, w_out) = ((x.t + pad_t) / factor_t, x.h / factor_s, x.w / factor_s);

    let src = gpu.read_bf16_as_f32(&x.buf, x.elems())?;
    let mut dst = vec![0.0_f32; t_out * h_out * w_out * out_channels];
    let inv_g = 1.0 / (group_size as f32);

    for ot in 0..t_out {
        for oh in 0..h_out {
            for ow in 0..w_out {
                let dst_base = ((ot * h_out + oh) * w_out + ow) * out_channels;
                for ic in 0..x.c {
                    for dt in 0..factor_t {
                        let it_padded = ot * factor_t + dt;
                        if it_padded < pad_t {
                            continue;
                        }
                        let it = it_padded - pad_t;
                        for dh in 0..factor_s {
                            let ih = oh * factor_s + dh;
                            for dw in 0..factor_s {
                                let iw = ow * factor_s + dw;
                                let flat_c = ((ic * factor_t + dt) * factor_s + dh) * factor_s + dw;
                                let val = src[((it * x.h + ih) * x.w + iw) * x.c + ic];
                                dst[dst_base + flat_c / group_size] += val * inv_g;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(VaeTensor {
        buf: gpu.buffer_from_f32_as_bf16(&dst)?,
        t: t_out,
        h: h_out,
        w: w_out,
        c: out_channels,
    })
}

/// Wan 2.2 `DupUp3D` parameter-free residual shortcut (exact match to `vae2_2.py`).
pub(super) fn dup_up_3d(
    gpu: &WanGpu,
    x: &VaeTensor,
    out_channels: usize,
    factor_t: usize,
    factor_s: usize,
    first_chunk: bool,
) -> Result<VaeTensor> {
    let repeats = (out_channels * factor_t * factor_s * factor_s) / x.c;
    let t_start = if first_chunk { factor_t - 1 } else { 0 };
    let (t_out, h_out, w_out) = (x.t * factor_t - t_start, x.h * factor_s, x.w * factor_s);

    let src = gpu.read_bf16_as_f32(&x.buf, x.elems())?;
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
                                dst[((ot * h_out + oh) * w_out + ow) * out_channels + oc] =
                                    src[src_base + flat_rep / repeats];
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(VaeTensor {
        buf: gpu.buffer_from_f32_as_bf16(&dst)?,
        t: t_out,
        h: h_out,
        w: w_out,
        c: out_channels,
    })
}

fn repack_nhwc_f32(
    x: &[f32],
    t: usize,
    h_patch: usize,
    w_patch: usize,
    c_base: usize,
    patch_size: usize,
    pack: bool,
) -> Vec<f32> {
    if patch_size <= 1 {
        return x.to_vec();
    }
    let (h_full, w_full) = (h_patch * patch_size, w_patch * patch_size);
    let c_patch = c_base * patch_size * patch_size;
    let mut out = vec![0.0_f32; t * h_patch * w_patch * c_patch];
    for ti in 0..t {
        for hi in 0..h_patch {
            for wi in 0..w_patch {
                let patch_base = ((ti * h_patch + hi) * w_patch + wi) * c_patch;
                for ci in 0..c_base {
                    for r in 0..patch_size {
                        for q in 0..patch_size {
                            let full_idx = ((ti * h_full + hi * patch_size + q) * w_full
                                + wi * patch_size
                                + r)
                                * c_base
                                + ci;
                            let patch_idx = patch_base + (ci * patch_size + r) * patch_size + q;
                            if pack {
                                out[patch_idx] = x[full_idx];
                            } else {
                                out[full_idx] = x[patch_idx];
                            }
                        }
                    }
                }
            }
        }
    }
    out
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
    repack_nhwc_f32(
        x,
        t,
        h_in / patch_size,
        w_in / patch_size,
        c,
        patch_size,
        true,
    )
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
    repack_nhwc_f32(x, t, h_in, w_in, c_out, patch_size, false)
}

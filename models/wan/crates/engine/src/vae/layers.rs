//! Causal 3D convolution, residual, spatial attention, resampling, and unified encoder/decoder
//! stage blocks for the Wan 2.1 / Wan 2.2 Video VAE.
use half::bf16;
use tensa_core::SafetensorsRepo;

use crate::{
    core::{Result, ScopedBatch, SharedBuffer, WanError, WanGpu, WanIm2Col3dParams},
    vae::tensor::{
        FeatCacheSlot, MAX_IM2COL_STRIP_BYTES, VAE_RMS_EPS, VaeScratch, VaeTensor, avg_down_3d,
        dup_up_3d, load_bf16_buf, rmsnorm_silu_in_batch,
    },
};

/// Stride and padding preset for a Wan VAE convolution layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConvKind {
    Causal3x3x3,
    Pointwise1x1,
    Spatial3x3Pad1,
    /// Matches `ZeroPad2d((0, 1, 0, 1))` + `Conv2d(3, stride=2, pad=0)`.
    Spatial3x3Stride2,
    TimeUp,
    TimeDown,
}

impl ConvKind {
    const fn stride_and_pad(self) -> (usize, usize, usize, usize, usize, usize, usize, usize) {
        match self {
            Self::Causal3x3x3 => (1, 1, 1, 2, 1, 1, 1, 1),
            Self::Pointwise1x1 => (1, 1, 1, 0, 0, 0, 0, 0),
            Self::Spatial3x3Pad1 => (1, 1, 1, 0, 1, 1, 1, 1),
            Self::Spatial3x3Stride2 => (1, 2, 2, 0, 0, 1, 0, 1),
            Self::TimeUp => (1, 1, 1, 2, 0, 0, 0, 0),
            Self::TimeDown => (2, 1, 1, 0, 0, 0, 0, 0),
        }
    }
}

/// 3D / 2D / 1×1 convolution weight pre-transposed to `[C_out, kt * kh * kw * C_in]` BF16 for
/// direct execution via `wan_im2col_3d_bf16` + `SharedBf16Ops::linear_bf16`.
#[derive(Debug)]
pub(super) struct VaeConv {
    weight: SharedBuffer,
    bias: SharedBuffer,
    c_in: usize,
    c_out: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    kind: ConvKind,
}

impl VaeConv {
    pub(super) fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        prefix: &str,
        kind: ConvKind,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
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
        let bias = load_bf16_buf(gpu, repo, &format!("{prefix}.bias"))?;

        // Transpose `[c_out, c_in, kt, kh, kw]` -> `[c_out, kt, kh, kw, c_in]` in BF16.
        let k_taps = kt * kh * kw;
        let k_total = k_taps * c_in;
        let mut w_bf16 = vec![0u16; c_out * k_total];
        for oc in 0..c_out {
            let (src_oc, dst_oc) = (oc * c_in * k_taps, oc * k_total);
            for ic in 0..c_in {
                let src_ic = src_oc + ic * k_taps;
                for tap in 0..k_taps {
                    w_bf16[dst_oc + tap * c_in + ic] =
                        bf16::from_f32(w_f32[src_ic + tap]).to_bits();
                }
            }
        }

        Ok(Self {
            weight: gpu.buffer_from_slice(&w_bf16)?,
            bias,
            c_in,
            c_out,
            kt,
            kh,
            kw,
            kind,
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.weight.byte_len() + self.bias.byte_len()
    }

    /// Encodes this convolution into an open `ScopedBatch`, reusing `scratch.cols_buf`.
    pub(super) fn forward_in_batch(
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
        let (st, sh, sw, pad_t_left, pad_h_top, pad_h_bottom, pad_w_left, pad_w_right) =
            self.kind.stride_and_pad();
        let (t_padded, h_padded, w_padded) = (
            x.t + pad_t_left,
            x.h + pad_h_top + pad_h_bottom,
            x.w + pad_w_left + pad_w_right,
        );
        if t_padded < self.kt || h_padded < self.kh || w_padded < self.kw {
            return Err(WanError::InvalidInput(format!(
                "VaeConv input ({t_padded},{h_padded},{w_padded}) smaller than kernel ({},{},{})",
                self.kt, self.kh, self.kw
            )));
        }
        let (t_out, h_out, w_out) = (
            (t_padded - self.kt) / st + 1,
            (h_padded - self.kh) / sh + 1,
            (w_padded - self.kw) / sw + 1,
        );
        let out = VaeTensor::alloc(gpu, t_out, h_out, w_out, self.c_out)?;

        // Fast path: 1×1×1 stride-1 convolution is a single direct BF16 GEMM.
        if self.kind == ConvKind::Pointwise1x1 && self.kt == 1 && self.kh == 1 && self.kw == 1 {
            gpu.linear_bf16_in_batch(
                batch,
                x.buf.as_slice(),
                &self.weight,
                Some(&self.bias),
                out.buf.as_slice(),
                t_out * h_out * w_out,
                self.c_in,
                self.c_out,
            )?;
            return Ok(out);
        }

        // General path: strip-mined GPU im2col + tiled BF16 GEMM (bounded <=64 MiB scratch).
        let k_total = self.kt * self.kh * self.kw * self.c_in;
        let max_rows_per_strip = (MAX_IM2COL_STRIP_BYTES / (k_total * 2).max(2)).max(w_out);
        let h_strip = (max_rows_per_strip / w_out).clamp(1, h_out);
        let cols_buf = scratch.cols_buf(gpu, h_strip * w_out * k_total * 2)?;

        let cache_t = cache.map_or(0, |c| c.t);
        let cache_buf = cache.map(|c| &c.buf);
        let u = |v: usize| u32::try_from(v).unwrap_or(0);

        for ot in 0..t_out {
            let mut oh = 0;
            while oh < h_out {
                let rows_h = h_strip.min(h_out - oh);
                let strip_rows = rows_h * w_out;
                let params = WanIm2Col3dParams {
                    c_in: u(self.c_in),
                    t_in: u(x.t),
                    h_in: u(x.h),
                    w_in: u(x.w),
                    h_out: u(h_out),
                    w_out: u(w_out),
                    t_out_start: u(ot),
                    h_out_start: u(oh),
                    strip_rows: u(strip_rows),
                    kt: u(self.kt),
                    kh: u(self.kh),
                    kw: u(self.kw),
                    st: u(st),
                    sh: u(sh),
                    sw: u(sw),
                    pad_t_left: u(pad_t_left),
                    pad_h_top: u(pad_h_top),
                    pad_w_left: u(pad_w_left),
                    cache_t: u(cache_t),
                };
                let cols_slice = cols_buf.subslice(0, strip_rows * k_total * 2)?;
                gpu.im2col_3d_bf16(batch, x.buf.as_slice(), cache_buf, cols_slice, params)?;

                let out_slice = out.buf.subslice(
                    (ot * h_out + oh) * w_out * self.c_out * 2,
                    strip_rows * self.c_out * 2,
                )?;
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
    pub(super) fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        cache: Option<&VaeTensor>,
    ) -> Result<VaeTensor> {
        let mut batch = gpu.begin_batch()?;
        let out = self.forward_in_batch(gpu, &mut batch, scratch, x, cache)?;
        scratch.finish_batch(batch)?;
        Ok(out)
    }

    /// Encodes causal 3D conv and GPU-side temporal cache update into `batch`, retiring the old
    /// cache slot into `scratch` so it stays alive until `scratch.finish_batch()`.
    pub(super) fn forward_cached_in_batch(
        &self,
        gpu: &WanGpu,
        batch: &mut ScopedBatch,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        let idx = *feat_idx;
        *feat_idx += 1;
        let prev_ref = match &feat_cache[idx] {
            FeatCacheSlot::Frames(prev) => Some(prev),
            FeatCacheSlot::Empty | FeatCacheSlot::Rep => None,
        };
        let next_cache = x.build_next_cache_in_batch(gpu, batch, prev_ref, false)?;
        let out = self.forward_in_batch(gpu, batch, scratch, x, prev_ref)?;
        let old_slot = std::mem::replace(&mut feat_cache[idx], FeatCacheSlot::Frames(next_cache));
        scratch.retire_slot(old_slot);
        Ok(out)
    }

    /// Runs causal 3D conv in a standalone `ScopedBatch` while updating `feat_cache[feat_idx]`.
    pub(super) fn forward_cached(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        let mut batch = gpu.begin_batch()?;
        let out =
            self.forward_cached_in_batch(gpu, &mut batch, scratch, x, feat_cache, feat_idx)?;
        scratch.finish_batch(batch)?;
        Ok(out)
    }
}

/// Wan VAE `ResidualBlock`: `RMS_norm -> SiLU -> CausalConv3d -> RMS_norm -> SiLU -> CausalConv3d +
/// shortcut`.
#[derive(Debug)]
pub(super) struct ResidualBlock {
    norm1_gamma: SharedBuffer,
    conv1: VaeConv,
    norm2_gamma: SharedBuffer,
    conv2: VaeConv,
    shortcut: Option<VaeConv>,
}

impl ResidualBlock {
    pub(super) fn load(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        let shortcut = if repo.contains(&format!("{prefix}.shortcut.weight")) {
            Some(VaeConv::load(
                gpu,
                repo,
                &format!("{prefix}.shortcut"),
                ConvKind::Pointwise1x1,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1_gamma: load_bf16_buf(gpu, repo, &format!("{prefix}.residual.0.gamma"))?,
            conv1: VaeConv::load(
                gpu,
                repo,
                &format!("{prefix}.residual.2"),
                ConvKind::Causal3x3x3,
            )?,
            norm2_gamma: load_bf16_buf(gpu, repo, &format!("{prefix}.residual.3.gamma"))?,
            conv2: VaeConv::load(
                gpu,
                repo,
                &format!("{prefix}.residual.6"),
                ConvKind::Causal3x3x3,
            )?,
            shortcut,
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.norm1_gamma.byte_len()
            + self.conv1.memory_bytes()
            + self.norm2_gamma.byte_len()
            + self.conv2.memory_bytes()
            + self.shortcut.as_ref().map_or(0, VaeConv::memory_bytes)
    }

    pub(super) fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        let mut batch = gpu.begin_batch()?;

        // Borrow `&x.buf` directly when `shortcut` is `None` (zero GPU/PCIe copy).
        let skip_owned = match &self.shortcut {
            Some(sc) => Some(sc.forward_in_batch(gpu, &mut batch, scratch, x, None)?),
            None => None,
        };
        let skip_buf = skip_owned.as_ref().map_or(&x.buf, |s| &s.buf);

        let normed1 = VaeTensor::alloc(gpu, x.t, x.h, x.w, x.c)?;
        rmsnorm_silu_in_batch(gpu, &batch, x, &self.norm1_gamma, &normed1)?;
        let h1 = self
            .conv1
            .forward_cached_in_batch(gpu, &mut batch, scratch, &normed1, feat_cache, feat_idx)?;

        rmsnorm_silu_in_batch(gpu, &batch, &h1, &self.norm2_gamma, &h1)?;
        let out = self
            .conv2
            .forward_cached_in_batch(gpu, &mut batch, scratch, &h1, feat_cache, feat_idx)?;

        gpu.add_bf16(
            &batch,
            out.buf.as_slice(),
            skip_buf.as_slice(),
            out.buf.as_slice(),
            out.elems(),
        )?;
        scratch.finish_batch(batch)?;
        Ok(out)
    }
}

/// Wan VAE single-head 2D spatial `AttentionBlock` (in `middle.1`).
#[derive(Debug)]
pub(super) struct AttentionBlock {
    norm_gamma: SharedBuffer,
    to_qkv: VaeConv,
    proj: VaeConv,
}

impl AttentionBlock {
    pub(super) fn load(gpu: &WanGpu, repo: &SafetensorsRepo, prefix: &str) -> Result<Self> {
        Ok(Self {
            norm_gamma: load_bf16_buf(gpu, repo, &format!("{prefix}.norm.gamma"))?,
            to_qkv: VaeConv::load(
                gpu,
                repo,
                &format!("{prefix}.to_qkv"),
                ConvKind::Pointwise1x1,
            )?,
            proj: VaeConv::load(gpu, repo, &format!("{prefix}.proj"), ConvKind::Pointwise1x1)?,
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.norm_gamma.byte_len() + self.to_qkv.memory_bytes() + self.proj.memory_bytes()
    }

    pub(super) fn forward(&self, gpu: &WanGpu, x: &VaeTensor) -> Result<VaeTensor> {
        let (hw, c) = (x.h * x.w, x.c);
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
            x.elems(),
        )?;
        batch.commit_and_wait()?;
        Ok(out)
    }
}

/// Resampling mode for Wan VAE `Resample` layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResampleMode {
    Upsample2d,
    Upsample3d,
    Downsample2d,
    Downsample3d,
}

/// Wan VAE `Resample` block (`upsample2d`, `upsample3d`, `downsample2d`, `downsample3d`).
#[derive(Debug)]
pub(super) struct ResampleBlock {
    mode: ResampleMode,
    resample_conv: VaeConv,
    time_conv: Option<VaeConv>,
}

impl ResampleBlock {
    pub(super) fn load(
        gpu: &WanGpu,
        repo: &SafetensorsRepo,
        prefix: &str,
        mode: ResampleMode,
    ) -> Result<Self> {
        let (resample_kind, time_kind) = match mode {
            ResampleMode::Upsample2d => (ConvKind::Spatial3x3Pad1, None),
            ResampleMode::Upsample3d => (ConvKind::Spatial3x3Pad1, Some(ConvKind::TimeUp)),
            ResampleMode::Downsample2d => (ConvKind::Spatial3x3Stride2, None),
            ResampleMode::Downsample3d => (ConvKind::Spatial3x3Stride2, Some(ConvKind::TimeDown)),
        };
        let resample_conv =
            VaeConv::load(gpu, repo, &format!("{prefix}.resample.1"), resample_kind)?;
        let time_conv = match time_kind {
            Some(tk) => Some(VaeConv::load(
                gpu,
                repo,
                &format!("{prefix}.time_conv"),
                tk,
            )?),
            None => None,
        };
        Ok(Self {
            mode,
            resample_conv,
            time_conv,
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.resample_conv.memory_bytes() + self.time_conv.as_ref().map_or(0, VaeConv::memory_bytes)
    }

    pub(super) const fn has_time_cache(&self) -> bool {
        matches!(
            self.mode,
            ResampleMode::Upsample3d | ResampleMode::Downsample3d
        )
    }

    pub(super) fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: &VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
    ) -> Result<VaeTensor> {
        match self.mode {
            ResampleMode::Upsample2d | ResampleMode::Upsample3d => {
                let mut batch = gpu.begin_batch()?;
                let (_tc_out_keep, x_time_owned) = if self.mode == ResampleMode::Upsample3d {
                    let idx = *feat_idx;
                    *feat_idx += 1;
                    match &feat_cache[idx] {
                        FeatCacheSlot::Empty => {
                            feat_cache[idx] = FeatCacheSlot::Rep;
                            (None, None)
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
                            let tc_out =
                                tc.forward_in_batch(gpu, &mut batch, scratch, x, prev_ref)?;
                            let old_slot = std::mem::replace(
                                &mut feat_cache[idx],
                                FeatCacheSlot::Frames(next_cache),
                            );
                            scratch.retire_slot(old_slot);

                            let unshuffled = VaeTensor::alloc(gpu, x.t * 2, x.h, x.w, x.c)?;
                            gpu.time_unshuffle_2x_nhwc_bf16(
                                &batch,
                                tc_out.buf.as_slice(),
                                unshuffled.buf.as_slice(),
                                x.t,
                                x.h * x.w,
                                x.c,
                            )?;
                            (Some(tc_out), Some(unshuffled))
                        }
                    }
                } else {
                    (None, None)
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
                scratch.finish_batch(batch)?;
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
                        let cached = s_out.last_frames_in_batch(gpu, &batch, s_out.t)?;
                        feat_cache[idx] = FeatCacheSlot::Frames(cached);
                        scratch.finish_batch(batch)?;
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
                        let old_slot = std::mem::replace(
                            &mut feat_cache[idx],
                            FeatCacheSlot::Frames(next_cache),
                        );
                        scratch.retire_slot(old_slot);
                        scratch.finish_batch(batch)?;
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

/// Optional Wan 2.2 parameter-free stage shortcut `(out_channels, factor_t, factor_s)`.
#[derive(Clone, Copy, Debug)]
pub(super) enum StageShortcut {
    AvgDown(usize, usize, usize),
    DupUp(usize, usize, usize),
}

/// Unified encoder downsample / decoder upsample stage (covers both flat Wan 2.1 and nested
/// `Down_ResidualBlock` / `Up_ResidualBlock` Wan 2.2 stages).
#[derive(Debug)]
pub(super) struct VaeStage {
    pub(super) res_blocks: Vec<ResidualBlock>,
    pub(super) resample: Option<ResampleBlock>,
    pub(super) shortcut: Option<StageShortcut>,
}

impl VaeStage {
    pub(super) fn memory_bytes(&self) -> usize {
        self.res_blocks
            .iter()
            .map(ResidualBlock::memory_bytes)
            .sum::<usize>()
            + self
                .resample
                .as_ref()
                .map_or(0, ResampleBlock::memory_bytes)
    }

    pub(super) fn conv_cache_slots(&self) -> usize {
        self.res_blocks.len() * 2
            + usize::from(
                self.resample
                    .as_ref()
                    .is_some_and(ResampleBlock::has_time_cache),
            )
    }

    pub(super) fn forward(
        &self,
        gpu: &WanGpu,
        scratch: &mut VaeScratch,
        x: VaeTensor,
        feat_cache: &mut [FeatCacheSlot],
        feat_idx: &mut usize,
        first_chunk: bool,
    ) -> Result<VaeTensor> {
        let shortcut = match self.shortcut {
            Some(StageShortcut::AvgDown(oc, ft, fs)) => Some(avg_down_3d(gpu, &x, oc, ft, fs)?),
            Some(StageShortcut::DupUp(oc, ft, fs)) => {
                Some(dup_up_3d(gpu, &x, oc, ft, fs, first_chunk)?)
            }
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
                h.elems(),
            )?;
            batch.commit_and_wait()?;
        }
        Ok(h)
    }
}

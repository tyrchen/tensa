//! GPU-resident 1D convolution with dual FP32 scalar and tiled `im2col + BF16 hardware GEMM`
//! execution paths (`clade:DES-526`).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, DeviceBuffer, DeviceView as _, KernelEncoder};
use tensa_ops::{
    AudioInferCausalConv1dParams, AudioInferConv1dIm2ColParams, AudioInferGemmOutToCtParams,
};

use crate::{error::Result, gpu::CosyGpuRuntime};

/// GPU-resident 1D convolution weights (`[C_out, C_in / groups, K]`) stored in both FP32 (for
/// precision-sensitive or tiny layers such as `f0_predictor`) and BF16 (for hardware-matrix
/// `im2col + GEMM` dispatch on Metal NAX / `simdgroup_matrix` and CUDA `cuBLASLt`).
pub struct GpuConv1d<B: Backend> {
    weight_f32: B::Buffer,
    weight_bf16: B::Buffer,
    bias_f32: B::Buffer,
    c_out: usize,
    c_in: usize,
    kernel_size: usize,
    groups: usize,
}

impl<B: Backend> fmt::Debug for GpuConv1d<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuConv1d")
            .field("c_out", &self.c_out)
            .field("c_in", &self.c_in)
            .field("k", &self.kernel_size)
            .field("groups", &self.groups)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuConv1d<B> {
    /// Uploads `[c_out, c_in / groups, kernel_size]` weights (FP32 + BF16) and `[c_out]` FP32 bias.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::CosyVoice3Error::Backend`] on upload failure.
    pub fn upload(
        gpu: &CosyGpuRuntime<B>,
        weight: &[f32],
        bias: &[f32],
        c_out: usize,
        c_in: usize,
        kernel_size: usize,
        groups: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight_f32: gpu.upload_f32(weight)?,
            weight_bf16: gpu.upload_bf16_from_f32(weight)?,
            bias_f32: gpu.upload_f32(bias)?,
            c_out,
            c_in,
            kernel_size,
            groups,
        })
    }

    /// Appends all weight and bias buffers into `out` for `ResidencySet` wiring.
    pub fn collect_buffers<'a>(&'a self, out: &mut Vec<&'a B::Buffer>) {
        out.push(&self.weight_f32);
        out.push(&self.weight_bf16);
        out.push(&self.bias_f32);
    }

    /// Output channel count.
    #[must_use]
    pub const fn c_out(&self) -> usize {
        self.c_out
    }

    /// Input channel count.
    #[must_use]
    pub const fn c_in(&self) -> usize {
        self.c_in
    }

    /// Kernel width.
    #[must_use]
    pub const fn kernel_size(&self) -> usize {
        self.kernel_size
    }

    /// Encodes exact FP32 causal/lookahead Conv1d over `[c_in, seq_len]` channel-first input into
    /// `[c_out, seq_len]` output on an open `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::CosyVoice3Error::Backend`] on dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_f32<'a, E: KernelEncoder<B>>(
        &self,
        gpu: &'a CosyGpuRuntime<B>,
        enc: &mut E,
        x: B::View<'a>,
        cache: Option<(B::View<'a>, usize)>,
        y: B::View<'a>,
        seq_len: usize,
        dilation: usize,
        right_pad: bool,
    ) -> Result<()> {
        let (cache_view, cache_len) = match cache {
            Some((v, l)) => (v, l),
            None => (gpu.zero_view(), 0),
        };
        gpu.audio().causal_conv1d_step_f32(
            enc,
            x,
            cache_view,
            self.weight_f32.view(),
            self.bias_f32.view(),
            y,
            AudioInferCausalConv1dParams {
                c_in: self.c_in as u32,
                c_out: self.c_out as u32,
                seq_len: seq_len as u32,
                kernel_size: self.kernel_size as u32,
                dilation: dilation as u32,
                groups: self.groups as u32,
                cache_len: cache_len as u32,
                right_pad: u32::from(right_pad),
                has_bias: 1,
            },
        )?;
        Ok(())
    }

    /// Encodes high-throughput time-tiled `im2col -> BF16 hardware GEMM -> transpose+bias` Conv1d
    /// over `[c_in, seq_len] -> [c_out, seq_len]` (supports arbitrary `groups`, `dilation`,
    /// `right_pad`, and streaming causal `cache` while bounding scratch usage).
    ///
    /// Falls back automatically to [`Self::encode_f32`] when `seq_len` is tiny or scratch buffers
    /// cannot hold even 1 frame.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::CosyVoice3Error::Backend`] on dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_f32_gemm<'a, E: KernelEncoder<B>>(
        &self,
        gpu: &'a CosyGpuRuntime<B>,
        enc: &mut E,
        x: B::View<'a>,
        cache: Option<(B::View<'a>, usize)>,
        y: B::View<'a>,
        col_scratch: B::View<'a>,
        col_scratch_bytes: usize,
        y_act_scratch: B::View<'a>,
        y_act_scratch_bytes: usize,
        seq_len: usize,
        dilation: usize,
        right_pad: bool,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        let c_in_g = self.c_in / self.groups;
        let c_out_g = self.c_out / self.groups;
        let k_eff = c_in_g * self.kernel_size;
        let max_t_col = col_scratch_bytes / (k_eff.max(1) * 2);
        let max_t_y = y_act_scratch_bytes / (c_out_g.max(1) * 2);
        let tile_t = max_t_col.min(max_t_y).min(seq_len);
        if tile_t == 0 || (seq_len < 4 && k_eff < 64) {
            return self.encode_f32(gpu, enc, x, cache, y, seq_len, dilation, right_pad);
        }

        let audio = gpu.audio();
        let (cache_base, cache_len) = match cache {
            Some((v, l)) => (Some(v), l),
            None => (None, 0),
        };
        let x_group_bytes = c_in_g * seq_len * 4;
        let c_group_bytes = c_in_g * cache_len * 4;
        let y_group_bytes = c_out_g * seq_len * 4;
        let w_group_bytes = c_out_g * k_eff * 2;
        let b_group_bytes = c_out_g * 4;

        for g in 0..self.groups {
            let x_g = if self.groups == 1 {
                x
            } else {
                x.subslice(g * x_group_bytes, x_group_bytes)?
            };
            let cache_g = match cache_base {
                Some(cv) if cache_len > 0 => {
                    if self.groups == 1 {
                        cv
                    } else {
                        cv.subslice(g * c_group_bytes, c_group_bytes)?
                    }
                }
                _ => gpu.zero_view(),
            };
            let y_g = if self.groups == 1 {
                y
            } else {
                y.subslice(g * y_group_bytes, y_group_bytes)?
            };
            let w_g = if self.groups == 1 {
                self.weight_bf16.view()
            } else {
                self.weight_bf16.slice(g * w_group_bytes, w_group_bytes)?
            };
            let b_g = if self.groups == 1 {
                self.bias_f32.view()
            } else {
                self.bias_f32.slice(g * b_group_bytes, b_group_bytes)?
            };

            let mut t_start = 0usize;
            while t_start < seq_len {
                let t_count = tile_t.min(seq_len - t_start);
                audio.conv1d_im2col_f32_to_act(
                    enc,
                    x_g,
                    cache_g,
                    col_scratch,
                    AudioInferConv1dIm2ColParams {
                        c_in: c_in_g as u32,
                        seq_len: seq_len as u32,
                        t_start: t_start as u32,
                        t_count: t_count as u32,
                        cache_len: cache_len as u32,
                        kernel_size: self.kernel_size as u32,
                        dilation: dilation as u32,
                        right_pad: u32::from(right_pad),
                    },
                )?;
                gpu.encode_bf16_gemm_nt(
                    enc,
                    col_scratch,
                    w_g,
                    None,
                    y_act_scratch,
                    t_count,
                    c_out_g,
                    k_eff,
                )?;
                audio.gemm_out_to_ct_f32(
                    enc,
                    y_act_scratch,
                    b_g,
                    y_g,
                    AudioInferGemmOutToCtParams {
                        c_out: c_out_g as u32,
                        seq_len: seq_len as u32,
                        t_start: t_start as u32,
                        t_count: t_count as u32,
                        has_bias: 1,
                        pad: 0,
                    },
                )?;
                t_start += t_count;
            }
        }
        Ok(())
    }
}

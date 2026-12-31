//! P1 + P2 2D Vision GPU accelerators on [`SharedVisionOps`]:
//! - Zero-im2col Metal 4 NAX Implicit-GEMM 2D convolution (`NCHW FP32` & `NHWC BF16`), eliminating
//!   the 9× global `im2col` write/read traffic and the `nhwc_to_nchw` transpose pass while fusing
//!   `bias`, optional `residual`, and `VisionActivation` in the register epilogue.
//! - Zero-im2col `1×1` fast path on all backends (Metal 2/3/4 & CUDA).
//! - Native `NHWC BF16` resident `GroupNorm` and `ChannelModulate + Residual + Activation`.
//! - Per-channel symmetric `INT8` (`W8A16`) quantized Conv2d with exact FP32 channel scaling in the
//!   NAX register epilogue (2× smaller weights than BF16, 4× smaller than FP32).
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceBuffer, KernelEncoder, Result};

use crate::vision::{
    ChannelModMode, Conv2dSpec, GroupNormParams, LayoutPermuteParams, SharedVisionOps,
    VisionActivation,
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImplicitConvParams {
    pub(crate) batch: u32,
    pub(crate) c_in: u32,
    pub(crate) c_out: u32,
    pub(crate) h_in: u32,
    pub(crate) w_in: u32,
    pub(crate) h_out: u32,
    pub(crate) w_out: u32,
    pub(crate) kh: u32,
    pub(crate) kw: u32,
    pub(crate) sh: u32,
    pub(crate) sw: u32,
    pub(crate) ph: u32,
    pub(crate) pw: u32,
    pub(crate) has_bias: u32,
    pub(crate) has_residual: u32,
    pub(crate) act_mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChannelModResParams {
    pub(crate) batch: u32,
    pub(crate) channels: u32,
    pub(crate) hw: u32,
    pub(crate) mode: u32,
    pub(crate) has_residual: u32,
    pub(crate) act_mode: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct DequantConvW8Params {
    pub(crate) c_out: u32,
    pub(crate) k_dim: u32,
}

/// Quantizes FP32 convolution weights `[c_out, c_in, kh, kw]` into per-output-channel symmetric
/// `INT8` (`[-127, 127]`) values and exact FP32 per-channel scales `scale[c_out] = max_abs / 127`.
///
/// # Panics
///
/// Does not panic; returns empty vectors if `c_out == 0` or `weights.len()` is not divisible by
/// `c_out`.
#[must_use]
pub fn quantize_conv2d_weights_per_channel_i8(
    weights: &[f32],
    c_out: usize,
) -> (Vec<i8>, Vec<f32>) {
    if c_out == 0 || !weights.len().is_multiple_of(c_out) {
        return (Vec::new(), Vec::new());
    }
    let k_dim = weights.len() / c_out;
    let mut w_i8 = Vec::with_capacity(weights.len());
    let mut scales = Vec::with_capacity(c_out);
    for c in 0..c_out {
        let row = &weights[c * k_dim..(c + 1) * k_dim];
        let max_abs = row.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let scale = if max_abs > 1e-12 {
            max_abs / 127.0
        } else {
            1.0 / 127.0
        };
        let inv = 1.0 / scale;
        scales.push(scale);
        for &v in row {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            w_i8.push(q);
        }
    }
    (w_i8, scales)
}

impl<B: Backend> SharedVisionOps<B> {
    /// Whether zero-im2col Metal 4 NAX Implicit-GEMM 2D convolution is active on this device.
    #[must_use]
    pub const fn has_conv2d_implicit_nax(&self) -> bool {
        self.conv2d_implicit_nax_bf16.is_some()
    }

    /// Permutes NCHW FP32 `[B, C, H*W]` -> NHWC BF16 `[B, H*W, C]` in one coalesced pass.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    pub fn nchw_f32_to_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        y_bf16: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
    ) -> Result<()> {
        if batch == 0 || channels == 0 || hw == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "nchw_f32_to_nhwc_bf16",
                reason: format!(
                    "dimensions must be non-zero (batch={batch}, channels={channels}, hw={hw})"
                ),
            });
        }
        let total = batch * channels * hw;
        let params = LayoutPermuteParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            act_mode: 0,
        };
        if let Some(tiled) = &self.nchw_f32_to_nhwc_bf16_tiled {
            enc.set_kernel(tiled)?;
            enc.set_buffer(0, x_f32)?;
            enc.set_buffer(1, y_bf16)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threadgroups(
                (hw.div_ceil(32), channels.div_ceil(32), batch),
                (32, 8, 1),
            );
        }
        enc.set_kernel(&self.nchw_f32_to_nhwc_bf16)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, y_bf16)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// GroupNorm operating directly on `NHWC BF16` `[B, H*W, C]` with FP32 reduction, optional
    /// FP32 affine `(weight, bias)`, and fused `VisionActivation`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        y_bf16: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
    ) -> Result<()> {
        if batch == 0
            || channels == 0
            || hw == 0
            || num_groups == 0
            || !channels.is_multiple_of(num_groups)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_nhwc_bf16",
                reason: format!(
                    "invalid GroupNorm dims (batch={batch}, channels={channels}, hw={hw}, \
                     groups={num_groups})"
                ),
            });
        }
        let has_affine = u32::from(weight_f32.is_some() && bias_f32.is_some());
        let params = GroupNormParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine,
            act_mode: act as u32,
            _pad: 0,
        };
        enc.set_kernel(&self.group_norm_nhwc_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        match weight_f32 {
            Some(w) => enc.set_buffer(1, w)?,
            None => enc.set_buffer(1, self.dummy_buf.view())?,
        }
        match bias_f32 {
            Some(b) => enc.set_buffer(2, b)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((batch * num_groups, 1, 1), (256, 1, 1))
    }

    /// Fused NCHW FP32 `y = act(modulate(x, param, mode) + residual)`, collapsing 3 full-tensor
    /// memory passes into 1 kernel dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_residual_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        param_f32: B::View<'_>,
        residual_f32: Option<B::View<'_>>,
        y_f32: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
        act: VisionActivation,
    ) -> Result<()> {
        if batch == 0 || channels == 0 || hw == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "channel_modulate_residual_f32",
                reason: format!(
                    "dimensions must be non-zero (batch={batch}, channels={channels}, hw={hw})"
                ),
            });
        }
        let total = batch * channels * hw;
        let params = ChannelModResParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            has_residual: u32::from(residual_f32.is_some()),
            act_mode: act as u32,
        };
        enc.set_kernel(&self.channel_modulate_residual_f32)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, param_f32)?;
        match residual_f32 {
            Some(r) => enc.set_buffer(2, r)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Fused NHWC BF16 `y = act(modulate(x, param, mode) + residual)` operating directly in NHWC
    /// BF16.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_residual_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        param_f32: B::View<'_>,
        residual_bf16: Option<B::View<'_>>,
        y_bf16: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
        act: VisionActivation,
    ) -> Result<()> {
        if batch == 0 || channels == 0 || hw == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "channel_modulate_residual_nhwc_bf16",
                reason: format!(
                    "dimensions must be non-zero (batch={batch}, channels={channels}, hw={hw})"
                ),
            });
        }
        let total = batch * channels * hw;
        let params = ChannelModResParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            has_residual: u32::from(residual_bf16.is_some()),
            act_mode: act as u32,
        };
        enc.set_kernel(&self.channel_modulate_residual_nhwc_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, param_f32)?;
        match residual_bf16 {
            Some(r) => enc.set_buffer(2, r)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Mixed-precision 2D convolution (`NCHW FP32` in/out, BF16 weights & bias) with optional
    /// fused residual addition and activation: `y = act(conv2d(x, w) + bias + residual)`.
    ///
    /// On Apple Silicon Metal 4 NAX, executes in **one single zero-im2col Implicit-GEMM kernel**
    /// (0 bytes of `col_bf16_scratch` or `gemm_bf16_scratch` touched). On Metal 3 / CUDA, falls
    /// back seamlessly to `im2col` (or zero-im2col `nchw_f32_to_nhwc_bf16` for `1×1`) +
    /// `linear_bf16` + `nhwc_bf16_to_nchw_f32` + residual/activation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw_bf16_w_residual<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        weight_bf16: B::View<'_>,
        bias_bf16: Option<B::View<'_>>,
        residual_f32: Option<B::View<'_>>,
        y_f32: B::View<'_>,
        col_bf16_scratch: B::View<'_>,
        gemm_bf16_scratch: B::View<'_>,
        spec: Conv2dSpec,
        act: VisionActivation,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        if spec.batch == 0 || spec.c_in == 0 || spec.c_out == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "conv2d_nchw_bf16_w_residual",
                reason: format!(
                    "dimensions must be non-zero (batch={}, c_in={}, c_out={})",
                    spec.batch, spec.c_in, spec.c_out
                ),
            });
        }
        let m = spec.batch * h_out * w_out;

        if let Some(nax_k) = if spec.c_out <= 32 {
            self.conv2d_implicit_nax_bf16_bn32
                .as_ref()
                .or(self.conv2d_implicit_nax_bf16.as_ref())
        } else {
            self.conv2d_implicit_nax_bf16.as_ref()
        } {
            let bn = if spec.c_out <= 32 && self.conv2d_implicit_nax_bf16_bn32.is_some() {
                32
            } else {
                64
            };
            let params = ImplicitConvParams {
                batch: spec.batch as u32,
                c_in: spec.c_in as u32,
                c_out: spec.c_out as u32,
                h_in: spec.h_in as u32,
                w_in: spec.w_in as u32,
                h_out: h_out as u32,
                w_out: w_out as u32,
                kh: spec.kh as u32,
                kw: spec.kw as u32,
                sh: spec.sh as u32,
                sw: spec.sw as u32,
                ph: spec.ph as u32,
                pw: spec.pw as u32,
                has_bias: u32::from(bias_bf16.is_some()),
                has_residual: u32::from(residual_f32.is_some()),
                act_mode: act as u32,
            };
            enc.set_kernel(nax_k)?;
            enc.set_buffer(0, x_f32)?;
            enc.set_buffer(1, weight_bf16)?;
            match bias_bf16 {
                Some(b) => enc.set_buffer(2, b)?,
                None => enc.set_buffer(2, self.dummy_buf.view())?,
            }
            match residual_f32 {
                Some(r) => enc.set_buffer(3, r)?,
                None => enc.set_buffer(3, self.dummy_buf.view())?,
            }
            enc.set_buffer(4, y_f32)?;
            enc.set_bytes(5, &params)?;
            return enc
                .dispatch_threadgroups((spec.c_out.div_ceil(bn), m.div_ceil(64), 1), (128, 1, 1));
        }

        // Portable Metal 3 / CUDA path: 1x1 stride=1 pad=0 skips im2col via direct NCHW->NHWC!
        let k = spec.c_in * spec.kh * spec.kw;
        if spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0
        {
            self.nchw_f32_to_nhwc_bf16(
                enc,
                x_f32,
                col_bf16_scratch,
                spec.batch,
                spec.c_in,
                spec.h_in * spec.w_in,
            )?;
        } else {
            self.im2col_nchw_f32_to_bf16(enc, x_f32, col_bf16_scratch, spec)?;
        }
        self.linear_bf16(
            enc,
            col_bf16_scratch,
            weight_bf16,
            bias_bf16,
            gemm_bf16_scratch,
            m,
            k,
            spec.c_out,
        )?;
        let pre_act = if residual_f32.is_some() {
            VisionActivation::None
        } else {
            act
        };
        self.nhwc_bf16_to_nchw_f32(
            enc,
            gemm_bf16_scratch,
            y_f32,
            spec.batch,
            spec.c_out,
            h_out * w_out,
            pre_act,
        )?;
        if let Some(res) = residual_f32 {
            let count = spec.batch * spec.c_out * h_out * w_out;
            self.add_scaled_f32(enc, y_f32, res, y_f32, count, 1.0, 1.0)?;
            if act != VisionActivation::None {
                self.activation_f32(enc, y_f32, y_f32, count, act)?;
            }
        }
        Ok(())
    }

    /// Native `NHWC BF16` zero-im2col 2D convolution on Metal 4 NAX (with optional fused residual
    /// addition and `VisionActivation`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if Metal 4 NAX is unavailable or geometry is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        weight_bf16: B::View<'_>,
        bias_bf16: Option<B::View<'_>>,
        residual_bf16: Option<B::View<'_>>,
        y_bf16: B::View<'_>,
        spec: Conv2dSpec,
        act: VisionActivation,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        if spec.batch == 0 || spec.c_in == 0 || spec.c_out == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "conv2d_nhwc_bf16",
                reason: format!(
                    "dimensions must be non-zero (batch={}, c_in={}, c_out={})",
                    spec.batch, spec.c_in, spec.c_out
                ),
            });
        }
        let m = spec.batch * h_out * w_out;
        if let Some(nax_k) = &self.conv2d_implicit_nhwc_nax_bf16 {
            let params = ImplicitConvParams {
                batch: spec.batch as u32,
                c_in: spec.c_in as u32,
                c_out: spec.c_out as u32,
                h_in: spec.h_in as u32,
                w_in: spec.w_in as u32,
                h_out: h_out as u32,
                w_out: w_out as u32,
                kh: spec.kh as u32,
                kw: spec.kw as u32,
                sh: spec.sh as u32,
                sw: spec.sw as u32,
                ph: spec.ph as u32,
                pw: spec.pw as u32,
                has_bias: u32::from(bias_bf16.is_some()),
                has_residual: u32::from(residual_bf16.is_some()),
                act_mode: act as u32,
            };
            enc.set_kernel(nax_k)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, weight_bf16)?;
            match bias_bf16 {
                Some(b) => enc.set_buffer(2, b)?,
                None => enc.set_buffer(2, self.dummy_buf.view())?,
            }
            match residual_bf16 {
                Some(r) => enc.set_buffer(3, r)?,
                None => enc.set_buffer(3, self.dummy_buf.view())?,
            }
            enc.set_buffer(4, y_bf16)?;
            enc.set_bytes(5, &params)?;
            return enc
                .dispatch_threadgroups((spec.c_out.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        Err(BackendError::Pipeline {
            name: "conv2d_implicit_nhwc_nax_bf16".to_owned(),
            reason: "requires Metal 4 NAX implicit-GEMM kernel".to_owned(),
        })
    }

    /// W8A16 per-channel symmetric INT8-weight 2D convolution (`NCHW FP32` in/out) with optional
    /// fused residual add and activation.
    ///
    /// On Apple Silicon Metal 4 NAX, executes in **one single zero-im2col Implicit-GEMM kernel**
    /// that reads 1-byte INT8 weights (2× smaller than BF16) and applies exact FP32 per-channel
    /// `w_scale[c_out]` in the register epilogue. On Metal 3 / CUDA, dequantizes `w_i8` into
    /// `w_bf16_scratch` and delegates to [`Self::conv2d_nchw_bf16_w_residual`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw_w8a16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_f32: B::View<'_>,
        weight_i8: B::View<'_>,
        weight_scale_f32: B::View<'_>,
        bias_bf16: Option<B::View<'_>>,
        residual_f32: Option<B::View<'_>>,
        y_f32: B::View<'_>,
        w_bf16_scratch: B::View<'_>,
        col_bf16_scratch: B::View<'_>,
        gemm_bf16_scratch: B::View<'_>,
        spec: Conv2dSpec,
        act: VisionActivation,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        if spec.batch == 0 || spec.c_in == 0 || spec.c_out == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "conv2d_nchw_w8a16",
                reason: format!(
                    "dimensions must be non-zero (batch={}, c_in={}, c_out={})",
                    spec.batch, spec.c_in, spec.c_out
                ),
            });
        }
        let m = spec.batch * h_out * w_out;

        if let Some(nax_k) = if spec.c_out <= 32 {
            self.conv2d_implicit_nax_w8a16_bn32
                .as_ref()
                .or(self.conv2d_implicit_nax_w8a16.as_ref())
        } else {
            self.conv2d_implicit_nax_w8a16.as_ref()
        } {
            let bn = if spec.c_out <= 32 && self.conv2d_implicit_nax_w8a16_bn32.is_some() {
                32
            } else {
                64
            };
            let params = ImplicitConvParams {
                batch: spec.batch as u32,
                c_in: spec.c_in as u32,
                c_out: spec.c_out as u32,
                h_in: spec.h_in as u32,
                w_in: spec.w_in as u32,
                h_out: h_out as u32,
                w_out: w_out as u32,
                kh: spec.kh as u32,
                kw: spec.kw as u32,
                sh: spec.sh as u32,
                sw: spec.sw as u32,
                ph: spec.ph as u32,
                pw: spec.pw as u32,
                has_bias: u32::from(bias_bf16.is_some()),
                has_residual: u32::from(residual_f32.is_some()),
                act_mode: act as u32,
            };
            enc.set_kernel(nax_k)?;
            enc.set_buffer(0, x_f32)?;
            enc.set_buffer(1, weight_i8)?;
            enc.set_buffer(2, weight_scale_f32)?;
            match bias_bf16 {
                Some(b) => enc.set_buffer(3, b)?,
                None => enc.set_buffer(3, self.dummy_buf.view())?,
            }
            match residual_f32 {
                Some(r) => enc.set_buffer(4, r)?,
                None => enc.set_buffer(4, self.dummy_buf.view())?,
            }
            enc.set_buffer(5, y_f32)?;
            enc.set_bytes(6, &params)?;
            return enc
                .dispatch_threadgroups((spec.c_out.div_ceil(bn), m.div_ceil(64), 1), (128, 1, 1));
        }

        // Portable Metal 3 / CUDA fallback: dequantize w_i8 -> w_bf16_scratch, then BF16 conv2d.
        let k_dim = spec.c_in * spec.kh * spec.kw;
        let total_w = spec.c_out * k_dim;
        let dp = DequantConvW8Params {
            c_out: spec.c_out as u32,
            k_dim: k_dim as u32,
        };
        enc.set_kernel(&self.dequant_conv_w8_to_bf16)?;
        enc.set_buffer(0, weight_i8)?;
        enc.set_buffer(1, weight_scale_f32)?;
        enc.set_buffer(2, w_bf16_scratch)?;
        enc.set_bytes(3, &dp)?;
        enc.dispatch_threads((total_w, 1, 1), (256, 1, 1))?;

        self.conv2d_nchw_bf16_w_residual(
            enc,
            x_f32,
            w_bf16_scratch,
            bias_bf16,
            residual_f32,
            y_f32,
            col_bf16_scratch,
            gemm_bf16_scratch,
            spec,
            act,
        )
    }
}

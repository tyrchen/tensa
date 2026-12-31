//! NHWC BF16 GroupNorm, LayerNorm, activations, GEGLU, residual adds, and channel modulation
//! dispatches for [`SharedVisionBf16TrainOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, Result};

use super::SharedVisionBf16TrainOps;
use crate::vision::{ChannelModMode, VisionActivation};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16GroupNormParams {
    batch: u32,
    channels: u32,
    hw: u32,
    num_groups: u32,
    eps: f32,
    has_affine: u32,
    act_mode: u32,
    beta: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16LayerNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    has_affine: u32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16ActParams {
    count: u32,
    act_mode: u32,
    beta: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16GeGluParams {
    rows: u32,
    half_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16ModParams {
    batch: u32,
    channels: u32,
    hw: u32,
    mode: u32,
    beta_x: f32,
    beta_p: f32,
    _pad0: u32,
    _pad1: u32,
}

impl<B: Backend> SharedVisionBf16TrainOps<B> {
    /// Fused NHWC BF16 `GroupNorm + Optional Activation` forward (FP32 stats saved to `mean/rstd`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        y: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
    ) -> Result<()> {
        let params = Vbf16GroupNormParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            act_mode: act as u32,
            beta: 0.0,
        };
        enc.set_kernel(&self.group_norm_fwd)?;
        enc.set_buffer(0, x)?;
        self.set_opt_buf(enc, 1, weight_f32)?;
        self.set_opt_buf(enc, 2, bias_f32)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, mean_f32)?;
        enc.set_buffer(5, rstd_f32)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((num_groups, batch, 1), (256, 1, 1))
    }

    /// Fused NHWC BF16 `GroupNorm + Optional Activation` backward using saved `mean/rstd`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16GroupNormParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            act_mode: act as u32,
            beta,
        };
        enc.set_kernel(&self.group_norm_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_f32)?;
        enc.set_buffer(3, rstd_f32)?;
        self.set_opt_buf(enc, 4, weight_f32)?;
        self.set_opt_buf(enc, 5, bias_f32)?;
        enc.set_buffer(6, dx)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((num_groups, batch, 1), (256, 1, 1))
    }

    /// Native BF16 LayerNorm forward with saved FP32 `mean_f32`/`rstd_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        y: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let params = Vbf16LayerNormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if cols.is_multiple_of(8) && cols <= 1024 {
            enc.set_kernel(&self.layernorm_fwd_warp_vec8)?;
            enc.set_buffer(0, x)?;
            self.set_opt_buf(enc, 1, weight_f32)?;
            self.set_opt_buf(enc, 2, bias_f32)?;
            enc.set_buffer(3, y)?;
            enc.set_buffer(4, mean_f32)?;
            enc.set_buffer(5, rstd_f32)?;
            enc.set_bytes(6, &params)?;
            return enc.dispatch_threadgroups((rows, 1, 1), (32, 1, 1));
        }
        enc.set_kernel(&self.layernorm_fwd)?;
        enc.set_buffer(0, x)?;
        self.set_opt_buf(enc, 1, weight_f32)?;
        self.set_opt_buf(enc, 2, bias_f32)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, mean_f32)?;
        enc.set_buffer(5, rstd_f32)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Native BF16 LayerNorm backward using saved FP32 `mean_f32`/`rstd_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        dx: B::View<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16LayerNormParams {
            rows: rows as u32,
            cols: cols as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if cols.is_multiple_of(8) && cols <= 1024 {
            enc.set_kernel(&self.layernorm_bwd_warp_vec8)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, dy)?;
            enc.set_buffer(2, mean_f32)?;
            enc.set_buffer(3, rstd_f32)?;
            self.set_opt_buf(enc, 4, weight_f32)?;
            enc.set_buffer(5, dx)?;
            enc.set_bytes(6, &params)?;
            return enc.dispatch_threadgroups((rows, 1, 1), (32, 1, 1));
        }
        enc.set_kernel(&self.layernorm_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, mean_f32)?;
        enc.set_buffer(3, rstd_f32)?;
        self.set_opt_buf(enc, 4, weight_f32)?;
        enc.set_buffer(5, dx)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Native BF16 elementwise activation forward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn activation_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: act as u32,
            beta: 0.0,
            scale: 1.0,
        };
        enc.set_kernel(&self.act_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Native BF16 elementwise activation backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn activation_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        count: usize,
        act: VisionActivation,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: act as u32,
            beta,
            scale: 1.0,
        };
        enc.set_kernel(&self.act_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Native BF16 GEGLU forward (`[rows, 2*half_dim] -> [rows, half_dim]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn geglu_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let params = Vbf16GeGluParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        if half_dim.is_multiple_of(8) {
            enc.set_kernel(&self.geglu_fwd_vec8)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, y)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threads((half_dim / 8, rows, 1), (32, 8, 1));
        }
        enc.set_kernel(&self.geglu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((half_dim, rows, 1), (64, 4, 1))
    }

    /// Native BF16 GEGLU backward (`[rows, half_dim] -> [rows, 2*half_dim]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn geglu_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let params = Vbf16GeGluParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        if half_dim.is_multiple_of(8) {
            enc.set_kernel(&self.geglu_bwd_vec8)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, dy)?;
            enc.set_buffer(2, dx)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threads((half_dim / 8, rows, 1), (32, 8, 1));
        }
        enc.set_kernel(&self.geglu_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((half_dim, rows, 1), (64, 4, 1))
    }

    /// `dst_bf16 = beta * dst_bf16 + scale * src_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn add_scaled_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: 0,
            beta,
            scale,
        };
        if count.is_multiple_of(8) {
            enc.set_kernel(&self.add_scaled_vec8)?;
            enc.set_buffer(0, src)?;
            enc.set_buffer(1, dst)?;
            enc.set_bytes(2, &params)?;
            return enc.dispatch_threads((count / 8, 1, 1), (256, 1, 1));
        }
        enc.set_kernel(&self.add_scaled)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// `dst_bf16 = beta * dst_bf16 + scale * src_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn add_f32_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src_f32: B::View<'_>,
        dst_bf16: B::View<'_>,
        count: usize,
        scale: f32,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16ActParams {
            count: count as u32,
            act_mode: 0,
            beta,
            scale,
        };
        enc.set_kernel(&self.add_f32_to_bf16)?;
        enc.set_buffer(0, src_f32)?;
        enc.set_buffer(1, dst_bf16)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// NHWC BF16 channel modulation forward (`Add`, `Mul`, `ScaleShift`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        param: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
    ) -> Result<()> {
        let params = Vbf16ModParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            beta_x: 0.0,
            beta_p: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.channel_mod_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((channels, hw, batch), (32, 8, 1))
    }

    /// NHWC BF16 channel modulation backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        param: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dparam: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
        beta_x: f32,
        beta_p: f32,
    ) -> Result<()> {
        let params = Vbf16ModParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            beta_x,
            beta_p,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.channel_mod_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_buffer(4, dparam)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((channels, batch, 1), (256, 1, 1))
    }
}

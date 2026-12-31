//! NHWC BF16 channel concat/split, spatial upsampling/pooling, timestep embeddings, and loss
//! reduction dispatches for [`SharedVisionBf16TrainOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, KernelEncoder, Result};

use super::SharedVisionBf16TrainOps;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16SpatialParams {
    batch: u32,
    channels: u32,
    h: u32,
    w: u32,
    scale_factor: u32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16ConcatParams {
    batch: u32,
    c_a: u32,
    c_b: u32,
    hw: u32,
    beta_a: f32,
    beta_b: f32,
    _pad0: u32,
    _pad1: u32,
}

impl<B: Backend> SharedVisionBf16TrainOps<B> {
    /// NHWC BF16 channel concatenation (`[B, HW, Ca] + [B, HW, Cb] -> [B, HW, Ca+Cb]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_channels_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        out: B::View<'_>,
        batch: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
    ) -> Result<()> {
        let params = Vbf16ConcatParams {
            batch: batch as u32,
            c_a: c_a as u32,
            c_b: c_b as u32,
            hw: hw as u32,
            beta_a: 0.0,
            beta_b: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.concat_ch)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((c_a + c_b, hw, batch), (32, 8, 1))
    }

    /// NHWC BF16 channel split with `beta_a`/`beta_b` accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn split_channels_nhwc_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst_a: B::View<'_>,
        dst_b: B::View<'_>,
        batch: usize,
        c_a: usize,
        c_b: usize,
        hw: usize,
        beta_a: f32,
        beta_b: f32,
    ) -> Result<()> {
        let params = Vbf16ConcatParams {
            batch: batch as u32,
            c_a: c_a as u32,
            c_b: c_b as u32,
            hw: hw as u32,
            beta_a,
            beta_b,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.split_ch)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst_a)?;
        enc.set_buffer(2, dst_b)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((c_a + c_b, hw, batch), (32, 8, 1))
    }

    /// NHWC BF16 nearest-neighbor upsample forward (`scale_factor` integer).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        scale_factor: usize,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: scale_factor as u32,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (channels, w * scale_factor, batch * h * scale_factor),
            (32, 8, 1),
        )
    }

    /// NHWC BF16 nearest-neighbor upsample backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        scale_factor: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: scale_factor as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, w, batch * h), (32, 8, 1))
    }

    /// NHWC BF16 2×2 average pool forward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 2,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.avg_pool_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, w / 2, batch * (h / 2)), (32, 8, 1))
    }

    /// NHWC BF16 2×2 average pool backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 2,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.avg_pool_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, w, batch * h), (32, 8, 1))
    }

    /// NHWC BF16 adaptive 1×1 average pool forward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_avg_pool2d_1x1_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 1,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.adapt_pool_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((channels, batch, 1), (256, 1, 1))
    }

    /// NHWC BF16 adaptive 1×1 average pool backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adaptive_avg_pool2d_1x1_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h: usize,
        w: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Vbf16SpatialParams {
            batch: batch as u32,
            channels: channels as u32,
            h: h as u32,
            w: w as u32,
            scale_factor: 1,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.adapt_pool_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((channels, h * w, batch), (32, 8, 1))
    }

    /// Computes `[batch, dim]` BF16 sinusoidal timestep embeddings on GPU from
    /// `timesteps_f32[batch]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn sinusoidal_temb_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        timesteps_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        batch: usize,
        dim: usize,
    ) -> Result<()> {
        enc.set_kernel(&self.sinusoidal_temb)?;
        enc.set_buffer(0, timesteps_f32)?;
        enc.set_buffer(1, out_bf16)?;
        enc.set_bytes(2, &(batch as u32))?;
        enc.set_bytes(3, &(dim as u32))?;
        enc.dispatch_threads((dim / 2, batch, 1), (64, 4, 1))
    }

    /// GPU weighted (or uniform when `weights_f32` is `None`) MSE loss + gradient on BF16 tensors.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn weighted_mse_loss_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        pred_bf16: B::View<'_>,
        target_bf16: B::View<'_>,
        weights_f32: Option<B::View<'_>>,
        d_pred_bf16: B::View<'_>,
        partial_sq_f32: B::View<'_>,
        count: usize,
        blocks: usize,
    ) -> Result<()> {
        enc.set_kernel(&self.weighted_mse_bwd)?;
        enc.set_buffer(0, pred_bf16)?;
        enc.set_buffer(1, target_bf16)?;
        self.set_opt_buf(enc, 2, weights_f32)?;
        enc.set_buffer(3, d_pred_bf16)?;
        enc.set_buffer(4, partial_sq_f32)?;
        enc.set_bytes(5, &(count as u32))?;
        enc.set_bytes(6, &u32::from(weights_f32.is_some()))?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// GPU partial `sum(|x_bf16|)` reduction into FP32 `partial_sum[blocks]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn abs_sum_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        partial_sum_f32: B::View<'_>,
        count: usize,
        blocks: usize,
    ) -> Result<()> {
        enc.set_kernel(&self.abs_sum)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, partial_sum_f32)?;
        enc.set_bytes(2, &(count as u32))?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }
}

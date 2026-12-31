//! Spatial upsample/pool/pixel-shuffle, channel modulation/split, MSE/L1 loss backward, and EMA
//! dispatchers on [`SharedVisionTrainOps`].

use tensa_core::{Backend, KernelEncoder, Result};

use super::{
    SharedVisionTrainOps,
    params::{
        ChannelModBwdParams, EmaLerpParams, GlobalPoolBwdParams, MseLossParams,
        PixelShuffleBwdParams, Pool2x2BwdParams, SplitChannelsParams, UpsampleBwdParams,
    },
};
use crate::vision::ChannelModMode;

impl<B: Backend> SharedVisionTrainOps<B> {
    /// Atomic-free nearest-neighbor upsampling backward.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        beta: f32,
    ) -> Result<()> {
        let params = UpsampleBwdParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_nearest_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((bc_count * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// Atomic-free bilinear upsampling backward (`align_corners=False`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_bilinear_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        beta: f32,
    ) -> Result<()> {
        let params = UpsampleBwdParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.upsample_bilinear_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((bc_count * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// 2×2 stride-2 AvgPool2d backward.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
        beta: f32,
    ) -> Result<()> {
        let params = Pool2x2BwdParams {
            batch: batch as u32,
            channels: channels as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.avg_pool2d_2x2_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((batch * channels * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// AdaptiveAvgPool2d(1, 1) backward.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn adaptive_avg_pool2d_1x1_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        bc_count: usize,
        hw: usize,
        beta: f32,
    ) -> Result<()> {
        let params = GlobalPoolBwdParams {
            bc_count: bc_count as u32,
            hw: hw as u32,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.adaptive_avg_pool2d_1x1_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((bc_count * hw, 1, 1), (256, 1, 1))
    }

    /// PixelShuffle(2) backward (`PixelUnshuffle(2)`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn pixel_shuffle_2x_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        c_out: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<()> {
        let params = PixelShuffleBwdParams {
            batch: batch as u32,
            c_out: c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
        };
        enc.set_kernel(&self.pixel_shuffle_2x_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, dx)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((batch * c_out * 4 * h_in * w_in, 1, 1), (256, 1, 1))
    }

    /// Per-(batch, channel) modulation backward (`Add`, `Scale`, `FiLM`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_bwd_f32<E: KernelEncoder<B>>(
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
    ) -> Result<()> {
        let params = ChannelModBwdParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
        };
        enc.set_kernel(&self.channel_modulate_bwd_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_buffer(4, dparam)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((batch * channels, 1, 1), (128, 1, 1))
    }

    /// Splits channel gradient `dy[B, C1+C2, HW]` into `da[B, C1, HW]` and `db[B, C2, HW]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn split_channels_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        da: B::View<'_>,
        db: B::View<'_>,
        batch: usize,
        c1: usize,
        c2: usize,
        hw: usize,
        beta_a: f32,
        beta_b: f32,
    ) -> Result<()> {
        let params = SplitChannelsParams {
            batch: batch as u32,
            c1: c1 as u32,
            c2: c2 as u32,
            hw: hw as u32,
            beta_a,
            beta_b,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.split_channels_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, da)?;
        enc.set_buffer(2, db)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((batch * (c1 + c2) * hw, 1, 1), (256, 1, 1))
    }

    /// Computes MSE gradient `d_pred = (2 / count) * (pred - target)` and partial squared-error
    /// sums across `num_blocks` threadgroups (`<= 256`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn mse_loss_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        pred: B::View<'_>,
        target: B::View<'_>,
        d_pred: B::View<'_>,
        partial_sq: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        let params = MseLossParams {
            count: count as u32,
            grad_scale: 2.0 / (count.max(1) as f32),
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.mse_loss_bwd_f32)?;
        enc.set_buffer(0, pred)?;
        enc.set_buffer(1, target)?;
        enc.set_buffer(2, d_pred)?;
        enc.set_buffer(3, partial_sq)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }

    /// Computes element-weighted MSE gradient `d_pred[i] = (2 / count) * weight[i] * (pred[i] -
    /// target[i])` and partial weighted squared-error sums across `num_blocks` threadgroups.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn weighted_mse_loss_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        pred: B::View<'_>,
        target: B::View<'_>,
        weight: B::View<'_>,
        d_pred: B::View<'_>,
        partial_sq: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        let params = MseLossParams {
            count: count as u32,
            grad_scale: 2.0 / (count.max(1) as f32),
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.weighted_mse_loss_bwd_f32)?;
        enc.set_buffer(0, pred)?;
        enc.set_buffer(1, target)?;
        enc.set_buffer(2, weight)?;
        enc.set_buffer(3, d_pred)?;
        enc.set_buffer(4, partial_sq)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }

    /// Computes block-reduced L1 absolute sum `partial_sum[b] = sum(|x[i]|)` across `num_blocks`
    /// threadgroups (`num_blocks >= 1`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn abs_sum_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        partial_sum: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if count == 0 || num_blocks == 0 {
            return Ok(());
        }
        let c = count as u32;
        enc.set_kernel(&self.abs_sum_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, partial_sum)?;
        enc.set_bytes(2, &c)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }

    /// In-place EMA update: `ema[i] = decay * ema[i] + (1 - decay) * param[i]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    pub fn ema_lerp_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ema: B::View<'_>,
        param: B::View<'_>,
        count: usize,
        decay: f32,
    ) -> Result<()> {
        let params = EmaLerpParams {
            count: count as u32,
            decay,
        };
        enc.set_kernel(&self.ema_lerp_f32)?;
        enc.set_buffer(0, ema)?;
        enc.set_buffer(1, param)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }
}

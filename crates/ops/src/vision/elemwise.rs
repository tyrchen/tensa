//! FP32 GroupNorm, activations, pooling, resizing, PixelShuffle, channel modulation, and
//! elementwise vision helpers on [`SharedVisionOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceBuffer, KernelEncoder, Result};

use super::{
    AddScaledParams, ChannelModMode, ChannelModParams, ConcatChannelsParams, ElemwiseActParams,
    GeGluParams, GlobalPoolParams, GroupNormParams, PixelShuffleParams, Pool2x2Params,
    Resize2dParams, SharedVisionOps, VisionActivation,
};

impl<B: Backend> SharedVisionOps<B> {
    /// GroupNorm (and `InstanceNorm2d` when `num_groups == channels` and `weight/bias == None`)
    /// over `NCHW` `[B, C, H*W]`, with optional fused activation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `num_groups == 0` or `channels % num_groups != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: Option<B::View<'_>>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
    ) -> Result<()> {
        if num_groups == 0 || !channels.is_multiple_of(num_groups) || hw == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "group_norm_f32",
                reason: format!(
                    "invalid group_norm geometry: C={channels}, groups={num_groups}, hw={hw}"
                ),
            });
        }
        let has_affine = u32::from(weight.is_some() && bias.is_some());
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
        enc.set_kernel(&self.group_norm_f32)?;
        enc.set_buffer(0, x)?;
        match weight {
            Some(w) => enc.set_buffer(1, w)?,
            None => enc.set_buffer(1, self.dummy_buf.view())?,
        }
        match bias {
            Some(b) => enc.set_buffer(2, b)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        let tg = if self.is_cuda && (channels / num_groups) * hw >= 2048 {
            256
        } else {
            128
        };
        enc.dispatch_threadgroups((batch * num_groups, 1, 1), (tg, 1, 1))
    }

    /// Elementwise activation (`SiLU` / `ReLU` / `Sigmoid` / `Tanh`) over `count` elements.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn activation_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let params = ElemwiseActParams {
            count: count as u32,
            act_mode: act as u32,
        };
        enc.set_kernel(&self.vision_act_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Interleaved-row exact GeGLU: `x[rows, 2 * half_dim] -> y[rows, half_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn geglu_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        half_dim: usize,
    ) -> Result<()> {
        let total = rows * half_dim;
        let params = GeGluParams {
            rows: rows as u32,
            half_dim: half_dim as u32,
        };
        enc.set_kernel(&self.vision_geglu_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2×2 stride-2 average pooling over `NCHW` `[B, C, Hin, Win] -> [B, C, Hin/2, Win/2]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn avg_pool2d_2x2_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<()> {
        let total = batch * channels * (h_in / 2) * (w_in / 2);
        let params = Pool2x2Params {
            batch: batch as u32,
            channels: channels as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
        };
        enc.set_kernel(&self.avg_pool2d_2x2_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Global average pool (`AdaptiveAvgPool2d(1, 1)`) over `[B*C, H*W] -> [B*C]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    pub fn adaptive_avg_pool2d_1x1_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        hw: usize,
    ) -> Result<()> {
        let params = GlobalPoolParams {
            bc_count: bc_count as u32,
            hw: hw as u32,
        };
        enc.set_kernel(&self.adaptive_avg_pool2d_1x1_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((bc_count, 1, 1), (128, 1, 1))
    }

    /// 2D nearest-neighbor resize over `[B*C, Hin, Win] -> [B*C, Hout, Wout]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_nearest_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> Result<()> {
        let total = bc_count * h_out * w_out;
        let params = Resize2dParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            clamp_01: 0,
        };
        enc.set_kernel(&self.upsample_nearest_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2D bilinear resize (`align_corners=False`) over `[B*C, Hin, Win] -> [B*C, Hout, Wout]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_bilinear_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        clamp_01: bool,
    ) -> Result<()> {
        let total = bc_count * h_out * w_out;
        let params = Resize2dParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            clamp_01: u32::from(clamp_01),
        };
        enc.set_kernel(&self.upsample_bilinear_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2D bicubic resize (`align_corners=False, a=-0.75`) over `[B*C, Hin, Win] -> [B*C, Hout,
    /// Wout]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn upsample_bicubic_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        bc_count: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        clamp_01: bool,
    ) -> Result<()> {
        let total = bc_count * h_out * w_out;
        let params = Resize2dParams {
            bc_count: bc_count as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            clamp_01: u32::from(clamp_01),
        };
        enc.set_kernel(&self.upsample_bicubic_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// 2× PixelShuffle: `[B, 4*Cout, Hin, Win] -> [B, Cout, 2*Hin, 2*Win]` with optional fused act.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn pixel_shuffle_2x_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        c_out: usize,
        h_in: usize,
        w_in: usize,
        act: VisionActivation,
    ) -> Result<()> {
        let total = batch * c_out * h_in * 2 * w_in * 2;
        let params = PixelShuffleParams {
            batch: batch as u32,
            c_out: c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            act_mode: act as u32,
        };
        enc.set_kernel(&self.pixel_shuffle_2x_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Broadcast per-channel modulation (`AddBias` / `MulScale` / `Film`) over `NCHW` `[B, C, HW]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn channel_modulate_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        param: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        mode: ChannelModMode,
        act: VisionActivation,
    ) -> Result<()> {
        let total = batch * channels * hw;
        let params = ChannelModParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            mode: mode as u32,
            act_mode: act as u32,
        };
        enc.set_kernel(&self.channel_modulate_f32)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, param)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Concatenates `a[B, C1, HW]` and `b[B, C2, HW]` along the channel axis -> `y[B, C1+C2, HW]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_channels_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        c1: usize,
        c2: usize,
        hw: usize,
    ) -> Result<()> {
        let total = batch * (c1 + c2) * hw;
        let params = ConcatChannelsParams {
            batch: batch as u32,
            c1: c1 as u32,
            c2: c2 as u32,
            hw: hw as u32,
        };
        enc.set_kernel(&self.concat_channels_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((total, 1, 1), (256, 1, 1))
    }

    /// Elementwise linear combination `y[i] = alpha * a[i] + beta * b[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn add_scaled_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let params = AddScaledParams {
            count: count as u32,
            alpha,
            beta,
        };
        enc.set_kernel(&self.add_scaled_f32)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }
}

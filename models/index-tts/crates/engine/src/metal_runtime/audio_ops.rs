//! Safe FP32 convolution, `BigVGAN` anti-aliased Kaiser-Snake, `CampPlus` pooling, and BWE
//! spectrum head Metal compute dispatchers (`AudioMetalOps`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    reason = "Metal shader `uint` dimensions and tensor axes"
)]

use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext},
};

/// Precompiled FP32 convolution and audio-model compute pipelines.
pub struct AudioMetalOps {
    dw_conv1d_f32: ComputePipeline,
    im2col_1d_f32: ComputePipeline,
    conv1d_general_f32: ComputePipeline,
    conv1d_tiled_f32: ComputePipeline,
    conv_transpose1d_f32: ComputePipeline,
    conv_transpose1d_tiled_f32: ComputePipeline,
    kaiser_upsample_2x_snake_f32: ComputePipeline,
    kaiser_downsample_2x_f32: ComputePipeline,
    kaiser_act1d_f32: ComputePipeline,
    conv2d_f32: ComputePipeline,
    campplus_context_pool_f32: ComputePipeline,
    stats_pool_ddof1_f32: ComputePipeline,
    bwe_spec_head_f32: ComputePipeline,
    fcm_flatten_f32: ComputePipeline,
    dummy_buf: MetalBuffer,
}

impl std::fmt::Debug for AudioMetalOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioMetalOps").finish_non_exhaustive()
    }
}

impl AudioMetalOps {
    /// Compiles and caches all FP32 convolution and audio pipelines from `ctx`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any kernel is missing or pipeline compilation fails.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        Ok(Self {
            dw_conv1d_f32: ctx.pipeline("dw_conv1d_f32")?,
            im2col_1d_f32: ctx.pipeline("im2col_1d_f32")?,
            conv1d_general_f32: ctx.pipeline("conv1d_general_f32")?,
            conv1d_tiled_f32: ctx.pipeline("conv1d_tiled_f32")?,
            conv_transpose1d_f32: ctx.pipeline("conv_transpose1d_f32")?,
            conv_transpose1d_tiled_f32: ctx.pipeline("conv_transpose1d_tiled_f32")?,
            kaiser_upsample_2x_snake_f32: ctx.pipeline("kaiser_upsample_2x_snake_f32")?,
            kaiser_downsample_2x_f32: ctx.pipeline("kaiser_downsample_2x_f32")?,
            kaiser_act1d_f32: ctx.pipeline("kaiser_act1d_f32")?,
            conv2d_f32: ctx.pipeline("conv2d_f32")?,
            campplus_context_pool_f32: ctx.pipeline("campplus_context_pool_f32")?,
            stats_pool_ddof1_f32: ctx.pipeline("stats_pool_ddof1_f32")?,
            bwe_spec_head_f32: ctx.pipeline("bwe_spec_head_f32")?,
            fcm_flatten_f32: ctx.pipeline("fcm_flatten_f32")?,
            dummy_buf: ctx.alloc_buffer(64)?,
        })
    }

    /// Depthwise 1D convolution (`groups == channels`) with inline zero-padding.
    #[allow(clippy::too_many_arguments)]
    pub fn dw_conv1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        b: usize,
        t_in: usize,
        t_out: usize,
        channels: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        pad_left: i32,
    ) {
        if b == 0 || t_out == 0 || channels == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        batch.set_pipeline(&self.dw_conv1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(t_in as u32));
        batch.set_bytes(6, &(t_out as u32));
        batch.set_bytes(7, &(channels as u32));
        batch.set_bytes(8, &(kernel_size as u32));
        batch.set_bytes(9, &(stride as u32));
        batch.set_bytes(10, &(dilation as u32));
        batch.set_bytes(11, &pad_left);
        batch.set_bytes(12, &has_bias);
        batch.dispatch_threads((channels, t_out, b), (channels.min(32), t_out.min(8), 1));
    }

    /// General 1D `im2col` (`[B, T_in, C_in] -> [B * T_out, K * C_in]`) with inline zero-padding
    /// for accelerating large dense `conv1d` layers via `MetalOps::matmul_f32` (Metal 4 NAX /
    /// Metal 3 `simdgroup_matrix`).
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        col: BufferSlice<'_>,
        b: usize,
        t_in: usize,
        t_out: usize,
        c_in: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        pad_left: i32,
    ) {
        let total_kc = kernel_size.saturating_mul(c_in);
        if b == 0 || t_out == 0 || total_kc == 0 {
            return;
        }
        batch.set_pipeline(&self.im2col_1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, col);
        batch.set_bytes(2, &(b as u32));
        batch.set_bytes(3, &(t_in as u32));
        batch.set_bytes(4, &(t_out as u32));
        batch.set_bytes(5, &(c_in as u32));
        batch.set_bytes(6, &(kernel_size as u32));
        batch.set_bytes(7, &(stride as u32));
        batch.set_bytes(8, &(dilation as u32));
        batch.set_bytes(9, &pad_left);
        batch.dispatch_threads((total_kc, t_out, b), (total_kc.min(64), t_out.min(4), 1));
    }

    /// General dense or grouped 1D convolution (`[B, T_in, C_in] -> [B, T_out, C_out]`,
    /// weight `[C_out, K, C_in / groups]`) with inline zero-padding.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        b: usize,
        t_in: usize,
        t_out: usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        pad_left: i32,
        groups: usize,
    ) {
        if b == 0 || t_out == 0 || c_out == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        #[cfg(feature = "cuda")]
        let use_tiled = groups == 1 && t_out >= 16;
        #[cfg(not(feature = "cuda"))]
        let use_tiled = groups == 1 && t_out >= 16 && c_in >= 16 && c_out >= 16;
        if use_tiled {
            #[cfg(feature = "cuda")]
            let tile = 64usize;
            #[cfg(not(feature = "cuda"))]
            let tile = 32usize;
            batch.set_pipeline(&self.conv1d_tiled_f32);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
            batch.set_slice(3, y);
            batch.set_bytes(4, &(b as u32));
            batch.set_bytes(5, &(t_in as u32));
            batch.set_bytes(6, &(t_out as u32));
            batch.set_bytes(7, &(c_in as u32));
            batch.set_bytes(8, &(c_out as u32));
            batch.set_bytes(9, &(kernel_size as u32));
            batch.set_bytes(10, &(stride as u32));
            batch.set_bytes(11, &(dilation as u32));
            batch.set_bytes(12, &pad_left);
            batch.set_bytes(13, &has_bias);
            batch.dispatch_threadgroups(
                (c_out.div_ceil(tile), t_out.div_ceil(tile), b),
                (128, 1, 1),
            );
            return;
        }
        batch.set_pipeline(&self.conv1d_general_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(t_in as u32));
        batch.set_bytes(6, &(t_out as u32));
        batch.set_bytes(7, &(c_in as u32));
        batch.set_bytes(8, &(c_out as u32));
        batch.set_bytes(9, &(kernel_size as u32));
        batch.set_bytes(10, &(stride as u32));
        batch.set_bytes(11, &(dilation as u32));
        batch.set_bytes(12, &pad_left);
        batch.set_bytes(13, &(groups as u32));
        batch.set_bytes(14, &has_bias);
        batch.dispatch_threadgroups((c_out.div_ceil(4), t_out, b), (128, 1, 1));
    }

    /// 1D transposed convolution (`[B, T_in, C_in] -> [B, T_out, C_out]`, weight `[C_out, K,
    /// C_in]`) with integrated `[left_skip .. left_skip + t_out)` slicing.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        b: usize,
        t_in: usize,
        t_out: usize,
        left_skip: usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
    ) {
        if b == 0 || t_out == 0 || c_out == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        #[cfg(feature = "cuda")]
        let use_tiled = t_out >= 16 && stride > 0;
        #[cfg(not(feature = "cuda"))]
        let use_tiled = t_out >= stride && stride > 0 && c_in >= 16 && c_out >= 16;
        if use_tiled {
            #[cfg(feature = "cuda")]
            let (tile, grid_y) = (64usize, t_out.div_ceil(stride).div_ceil(64));
            #[cfg(not(feature = "cuda"))]
            let (tile, grid_y) = {
                let q_min = left_skip / stride;
                let q_max = (left_skip + t_out - 1) / stride;
                let num_q = q_max - q_min + 1;
                (32usize, num_q.div_ceil(32))
            };
            batch.set_pipeline(&self.conv_transpose1d_tiled_f32);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
            batch.set_slice(3, y);
            batch.set_bytes(4, &(b as u32));
            batch.set_bytes(5, &(t_in as u32));
            batch.set_bytes(6, &(t_out as u32));
            batch.set_bytes(7, &(left_skip as u32));
            batch.set_bytes(8, &(c_in as u32));
            batch.set_bytes(9, &(c_out as u32));
            batch.set_bytes(10, &(kernel_size as u32));
            batch.set_bytes(11, &(stride as u32));
            batch.set_bytes(12, &has_bias);
            batch.dispatch_threadgroups((c_out.div_ceil(tile), grid_y, b * stride), (128, 1, 1));
            return;
        }
        batch.set_pipeline(&self.conv_transpose1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(t_in as u32));
        batch.set_bytes(6, &(t_out as u32));
        batch.set_bytes(7, &(left_skip as u32));
        batch.set_bytes(8, &(c_in as u32));
        batch.set_bytes(9, &(c_out as u32));
        batch.set_bytes(10, &(kernel_size as u32));
        batch.set_bytes(11, &(stride as u32));
        batch.set_bytes(12, &has_bias);
        batch.dispatch_threadgroups((c_out.div_ceil(4), t_out, b), (128, 1, 1));
    }

    /// Fused `BigVGAN` `EdgePad(3, 3)` + 6-tap 2x Kaiser-Sinc upsample + `SnakeBeta` activation.
    #[allow(clippy::too_many_arguments)]
    pub fn kaiser_upsample_2x_snake_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w_up_even: BufferSlice<'_>,
        w_up_odd: BufferSlice<'_>,
        exp_alpha: BufferSlice<'_>,
        inv_beta: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        t_in: usize,
        channels: usize,
    ) {
        if b == 0 || t_in == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.kaiser_upsample_2x_snake_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w_up_even);
        batch.set_slice(2, w_up_odd);
        batch.set_slice(3, exp_alpha);
        batch.set_slice(4, inv_beta);
        batch.set_slice(5, y);
        batch.set_bytes(6, &(b as u32));
        batch.set_bytes(7, &(t_in as u32));
        batch.set_bytes(8, &(channels as u32));
        batch.dispatch_threads(
            (channels, 2 * t_in, b),
            (channels.min(32), (2 * t_in).min(8), 1),
        );
    }

    /// Fused `BigVGAN` `EdgePad(5, 6)` + 12-tap stride-2 Kaiser-Sinc downsample.
    #[allow(clippy::too_many_arguments)]
    pub fn kaiser_downsample_2x_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w_dn: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        t_out: usize,
        channels: usize,
    ) {
        if b == 0 || t_out == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.kaiser_downsample_2x_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w_dn);
        batch.set_slice(2, y);
        batch.set_bytes(3, &(b as u32));
        batch.set_bytes(4, &(t_out as u32));
        batch.set_bytes(5, &(channels as u32));
        batch.dispatch_threads((channels, t_out, b), (channels.min(32), t_out.min(8), 1));
    }

    /// Fully fused `BigVGAN` `Activation1d(SnakeBeta)`: 2x Kaiser-Sinc upsample + `SnakeBeta` +
    /// 2x Kaiser-Sinc downsample executed in threadgroup memory with zero `2*T*C` DRAM traffic.
    #[allow(clippy::too_many_arguments)]
    pub fn kaiser_act1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w_up_even: BufferSlice<'_>,
        w_up_odd: BufferSlice<'_>,
        w_dn: BufferSlice<'_>,
        exp_alpha: BufferSlice<'_>,
        inv_beta: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        t_len: usize,
        channels: usize,
    ) {
        if b == 0 || t_len == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.kaiser_act1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w_up_even);
        batch.set_slice(2, w_up_odd);
        batch.set_slice(3, w_dn);
        batch.set_slice(4, exp_alpha);
        batch.set_slice(5, inv_beta);
        batch.set_slice(6, y);
        batch.set_bytes(7, &(b as u32));
        batch.set_bytes(8, &(t_len as u32));
        batch.set_bytes(9, &(channels as u32));
        batch.dispatch_threadgroups((channels.div_ceil(32), t_len.div_ceil(32), b), (32, 8, 1));
    }

    /// General NHWC 2D convolution (`[B, H_in, W_in, C_in] -> [B, H_out, W_out, C_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        b: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        c_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: i32,
        pad_w: i32,
    ) {
        let hw = h_out * w_out;
        if b == 0 || hw == 0 || c_out == 0 {
            return;
        }
        let has_bias = u32::from(bias.is_some());
        batch.set_pipeline(&self.conv2d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(h_in as u32));
        batch.set_bytes(6, &(w_in as u32));
        batch.set_bytes(7, &(h_out as u32));
        batch.set_bytes(8, &(w_out as u32));
        batch.set_bytes(9, &(c_in as u32));
        batch.set_bytes(10, &(c_out as u32));
        batch.set_bytes(11, &(kh as u32));
        batch.set_bytes(12, &(kw as u32));
        batch.set_bytes(13, &(stride_h as u32));
        batch.set_bytes(14, &(stride_w as u32));
        batch.set_bytes(15, &pad_h);
        batch.set_bytes(16, &pad_w);
        batch.set_bytes(17, &has_bias);
        batch.dispatch_threads((c_out, hw, b), (c_out.min(32), hw.min(8), 1));
    }

    /// Fused `CampPlus` `global_mean + seg_pool(seg_len)` over `[B, T, C]`.
    #[allow(clippy::too_many_arguments)]
    pub fn campplus_context_pool_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
        seg_len: usize,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.campplus_context_pool_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &(b as u32));
        batch.set_bytes(3, &(time as u32));
        batch.set_bytes(4, &(channels as u32));
        batch.set_bytes(5, &(seg_len as u32));
        batch.dispatch_threads((channels, b, 1), (channels.min(64), 1, 1));
    }

    /// `CampPlus` unbiased `StatsPool(ddof=1)` over `[B, T, C] -> [B, 2 * C]`.
    pub fn stats_pool_ddof1_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.stats_pool_ddof1_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &(b as u32));
        batch.set_bytes(3, &(time as u32));
        batch.set_bytes(4, &(channels as u32));
        batch.dispatch_threads((channels, b, 1), (channels.min(64), 1, 1));
    }

    /// Fused BWE spectrum head (`[T, 2*bins] -> real[T, bins], imag[T, bins]`).
    #[allow(clippy::too_many_arguments)]
    pub fn bwe_spec_head_f32(
        &self,
        batch: &CommandBatch,
        inp: BufferSlice<'_>,
        out_real: BufferSlice<'_>,
        out_imag: BufferSlice<'_>,
        frames: usize,
        bins: usize,
        mag_ceil: f32,
    ) {
        if frames == 0 || bins == 0 {
            return;
        }
        batch.set_pipeline(&self.bwe_spec_head_f32);
        batch.set_slice(0, inp);
        batch.set_slice(1, out_real);
        batch.set_slice(2, out_imag);
        batch.set_bytes(3, &(frames as u32));
        batch.set_bytes(4, &(bins as u32));
        batch.set_bytes(5, &mag_ceil);
        batch.dispatch_threads((bins, frames, 1), (bins.min(32), frames.min(8), 1));
    }

    /// Permutes `[B, H, T, C]` to `[B, T, C * H]` for `CampPlus` FCM output.
    #[allow(clippy::too_many_arguments)]
    pub fn fcm_flatten_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        h_dim: usize,
        t_dim: usize,
        c_dim: usize,
    ) {
        let total_ch = c_dim * h_dim;
        if b == 0 || t_dim == 0 || total_ch == 0 {
            return;
        }
        batch.set_pipeline(&self.fcm_flatten_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(b as u32));
        batch.set_bytes(3, &(h_dim as u32));
        batch.set_bytes(4, &(t_dim as u32));
        batch.set_bytes(5, &(c_dim as u32));
        batch.dispatch_threads((total_ch, t_dim, b), (total_ch.min(32), t_dim.min(8), 1));
    }
}

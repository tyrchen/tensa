//! Safe Metal compute dispatchers for FP32 Video VAE, Spatial Upscaler, Audio VAE,
//! and BigVGAN v2 Vocoder (`clade:DES-419`).

use std::sync::Arc;

use tensa_ops::AudioInferSnakeBetaParams;

use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext},
};

type Pso = ComputePipeline;

#[repr(C)]
#[derive(Clone, Copy)]
struct GroupNormParams {
    batch: u32,
    channels: u32,
    hw: u32,
    num_groups: u32,
    eps: f32,
    has_affine: u32,
    act_mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElemwiseActParams {
    count: u32,
    act_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddScaledF32Params {
    count: u32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resize2dParams {
    bc_count: u32,
    h_in: u32,
    w_in: u32,
    h_out: u32,
    w_out: u32,
    clamp_01: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LayoutPermuteParams {
    batch: u32,
    channels: u32,
    hw: u32,
    act_mode: u32,
}

/// Pre-compiled FP32 Metal pipelines for 3D Video VAE, 2D Audio VAE, and 1D Vocoder.
pub struct VaeMetalOps {
    ctx: Arc<MetalContext>,
    dummy_buf: MetalBuffer,
    conv3d_f32: Pso,
    conv2d_tiled_f32: Pso,
    conv1d_tiled_f32: Pso,
    transpose_conv1d_f32: Pso,
    pixel_norm_f32: Pso,
    group_norm_f32: Pso,
    vision_act_f32: Pso,
    add_scaled_f32: Pso,
    audio_infer_snake_beta_f32: Pso,
    depth_to_space_3d_f32: Pso,
    im2col_3d_nhwc_bf16: Pso,
    pixel_norm_silu_nhwc_bf16: Pso,
    depth_to_space_3d_nhwc_bf16: Pso,
    space_to_depth_3d_nhwc_bf16: Pso,
    dup_first_frame_nhwc_bf16: Pso,
    channel_group_mean_add_nhwc_bf16: Pso,
    upsample_nearest_f32: Pso,
    reshape_stereo_mel_f32: Pso,
    nchw_f32_to_nhwc_bf16: Pso,
}

impl std::fmt::Debug for VaeMetalOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VaeMetalOps")
            .field("device", &self.ctx.device_name())
            .finish()
    }
}

impl VaeMetalOps {
    /// Compiles and caches all VAE/Vocoder FP32 compute pipelines.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any shader pipeline fails to compile.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self, MetalError> {
        let dummy_buf = ctx.alloc_buffer(64)?;
        let shared_ops = ctx.load_shared_ops_library()?;
        Ok(Self {
            conv3d_f32: ctx.pipeline("conv3d_f32")?,
            conv2d_tiled_f32: ctx.pipeline("conv2d_tiled_f32")?,
            conv1d_tiled_f32: ctx.pipeline("conv1d_tiled_f32")?,
            transpose_conv1d_f32: ctx.pipeline("transpose_conv1d_f32")?,
            pixel_norm_f32: ctx.pipeline("pixel_norm_f32")?,
            group_norm_f32: shared_ops.pipeline("group_norm_f32")?,
            vision_act_f32: shared_ops.pipeline("vision_act_f32")?,
            add_scaled_f32: shared_ops.pipeline("add_scaled_f32")?,
            audio_infer_snake_beta_f32: shared_ops.pipeline("audio_infer_snake_beta_f32")?,
            depth_to_space_3d_f32: ctx.pipeline("depth_to_space_3d_f32")?,
            im2col_3d_nhwc_bf16: ctx.pipeline("im2col_3d_nhwc_bf16")?,
            pixel_norm_silu_nhwc_bf16: ctx.pipeline("pixel_norm_silu_nhwc_bf16")?,
            depth_to_space_3d_nhwc_bf16: ctx.pipeline("depth_to_space_3d_nhwc_bf16")?,
            space_to_depth_3d_nhwc_bf16: ctx.pipeline("space_to_depth_3d_nhwc_bf16")?,
            dup_first_frame_nhwc_bf16: ctx.pipeline("dup_first_frame_nhwc_bf16")?,
            channel_group_mean_add_nhwc_bf16: ctx.pipeline("channel_group_mean_add_nhwc_bf16")?,
            upsample_nearest_f32: shared_ops.pipeline("upsample_nearest_f32")?,
            reshape_stereo_mel_f32: ctx.pipeline("reshape_stereo_mel_f32")?,
            nchw_f32_to_nhwc_bf16: shared_ops.pipeline("nchw_f32_to_nhwc_bf16")?,
            ctx,
            dummy_buf,
        })
    }

    /// No-op on serial `ScopedBatch` compute encoders (strict FIFO dispatch ordering without
    /// redundant L2 cache drains).
    pub fn barrier(&self, _batch: &CommandBatch) {}

    /// 3D FP32 convolution `[C_in, T, H, W] -> [C_out, T, H, W]` with zero temporal padding
    /// (`causal_time == false`, e.g. `LatentUpsampler`) or causal replicate temporal padding
    /// (`causal_time == true`).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        c_in: usize,
        c_out: usize,
        t: usize,
        h: usize,
        width: usize,
        kernel: (usize, usize, usize),
        causal_time: bool,
    ) -> Result<(), MetalError> {
        self.conv3d_temporal_mode(
            batch,
            x,
            w,
            bias,
            y,
            c_in,
            c_out,
            t,
            h,
            width,
            kernel,
            if causal_time { 2 } else { 0 },
        )
    }

    /// 3D FP32 convolution with explicit `temporal_pad_mode`:
    /// - `0`: symmetric zero padding (standard `nn.Conv3d`)
    /// - `1`: symmetric edge-frame replicate padding (`CausalConv3d(causal=False)`)
    /// - `2`: causal edge-frame replicate padding (`CausalConv3d(causal=True)`)
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d_temporal_mode(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        c_in: usize,
        c_out: usize,
        t: usize,
        h: usize,
        width: usize,
        kernel: (usize, usize, usize),
        temporal_pad_mode: u32,
    ) -> Result<(), MetalError> {
        let (b_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let c_in_u = u32::try_from(c_in).map_err(|_| MetalError::Shape("c_in".to_owned()))?;
        let c_out_u = u32::try_from(c_out).map_err(|_| MetalError::Shape("c_out".to_owned()))?;
        let t_u = u32::try_from(t).map_err(|_| MetalError::Shape("t".to_owned()))?;
        let h_u = u32::try_from(h).map_err(|_| MetalError::Shape("h".to_owned()))?;
        let w_u = u32::try_from(width).map_err(|_| MetalError::Shape("w".to_owned()))?;
        let kt_u = u32::try_from(kernel.0).map_err(|_| MetalError::Shape("kt".to_owned()))?;
        let kh_u = u32::try_from(kernel.1).map_err(|_| MetalError::Shape("kh".to_owned()))?;
        let kw_u = u32::try_from(kernel.2).map_err(|_| MetalError::Shape("kw".to_owned()))?;

        batch.set_pipeline(&self.conv3d_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b_buf, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &c_in_u);
        batch.set_bytes(5, &c_out_u);
        batch.set_bytes(6, &t_u);
        batch.set_bytes(7, &h_u);
        batch.set_bytes(8, &w_u);
        batch.set_bytes(9, &kt_u);
        batch.set_bytes(10, &kh_u);
        batch.set_bytes(11, &kw_u);
        batch.set_bytes(12, &temporal_pad_mode);
        batch.set_bytes(13, &has_bias);
        batch.dispatch_threads((width, h, c_out * t), (width.min(16), h.min(16), 1));
        Ok(())
    }

    /// 2D FP32 convolution `[B, C_in, H, W] -> [B, C_out, H, W]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        batch_size: usize,
        c_in: usize,
        c_out: usize,
        h: usize,
        width: usize,
        kernel: (usize, usize),
        causal_h: bool,
    ) -> Result<(), MetalError> {
        let (b_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let b_u = u32::try_from(batch_size).map_err(|_| MetalError::Shape("b".to_owned()))?;
        let ci_u = u32::try_from(c_in).map_err(|_| MetalError::Shape("ci".to_owned()))?;
        let co_u = u32::try_from(c_out).map_err(|_| MetalError::Shape("co".to_owned()))?;
        let h_u = u32::try_from(h).map_err(|_| MetalError::Shape("h".to_owned()))?;
        let w_u = u32::try_from(width).map_err(|_| MetalError::Shape("w".to_owned()))?;
        let kh_u = u32::try_from(kernel.0).map_err(|_| MetalError::Shape("kh".to_owned()))?;
        let kw_u = u32::try_from(kernel.1).map_err(|_| MetalError::Shape("kw".to_owned()))?;
        let ch_u = u32::from(causal_h);

        if batch_size == 0 || c_out == 0 || h == 0 || width == 0 {
            return Ok(());
        }
        batch.set_pipeline(&self.conv2d_tiled_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b_buf, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &b_u);
        batch.set_bytes(5, &ci_u);
        batch.set_bytes(6, &co_u);
        batch.set_bytes(7, &h_u);
        batch.set_bytes(8, &w_u);
        batch.set_bytes(9, &kh_u);
        batch.set_bytes(10, &kw_u);
        batch.set_bytes(11, &ch_u);
        batch.set_bytes(12, &has_bias);
        batch.dispatch_threadgroups(
            ((h * width).div_ceil(32), c_out.div_ceil(16), batch_size),
            (128, 1, 1),
        );
        Ok(())
    }

    /// Dilated 1D FP32 convolution `[C_in, L] -> [C_out, L]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        c_in: usize,
        c_out: usize,
        len: usize,
        k_size: usize,
        dilation: usize,
    ) -> Result<(), MetalError> {
        let (b_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let ci_u = u32::try_from(c_in).map_err(|_| MetalError::Shape("ci".to_owned()))?;
        let co_u = u32::try_from(c_out).map_err(|_| MetalError::Shape("co".to_owned()))?;
        let l_u = u32::try_from(len).map_err(|_| MetalError::Shape("l".to_owned()))?;
        let k_u = u32::try_from(k_size).map_err(|_| MetalError::Shape("k".to_owned()))?;
        let d_u = u32::try_from(dilation).map_err(|_| MetalError::Shape("d".to_owned()))?;

        if c_out == 0 || len == 0 {
            return Ok(());
        }
        batch.set_pipeline(&self.conv1d_tiled_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b_buf, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &ci_u);
        batch.set_bytes(5, &co_u);
        batch.set_bytes(6, &l_u);
        batch.set_bytes(7, &k_u);
        batch.set_bytes(8, &d_u);
        batch.set_bytes(9, &has_bias);
        batch.dispatch_threadgroups((len.div_ceil(32), c_out.div_ceil(16), 1), (128, 1, 1));
        Ok(())
    }

    /// Strided 1D FP32 transposed convolution `[C_in, L_in] -> [C_out, L_out]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn transpose_conv1d(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        c_in: usize,
        c_out: usize,
        l_in: usize,
        l_out: usize,
        k_size: usize,
        stride: usize,
        pad: usize,
    ) -> Result<(), MetalError> {
        let (b_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let ci_u = u32::try_from(c_in).map_err(|_| MetalError::Shape("ci".to_owned()))?;
        let co_u = u32::try_from(c_out).map_err(|_| MetalError::Shape("co".to_owned()))?;
        let li_u = u32::try_from(l_in).map_err(|_| MetalError::Shape("li".to_owned()))?;
        let lo_u = u32::try_from(l_out).map_err(|_| MetalError::Shape("lo".to_owned()))?;
        let k_u = u32::try_from(k_size).map_err(|_| MetalError::Shape("k".to_owned()))?;
        let s_u = u32::try_from(stride).map_err(|_| MetalError::Shape("s".to_owned()))?;
        let p_u = u32::try_from(pad).map_err(|_| MetalError::Shape("p".to_owned()))?;

        batch.set_pipeline(&self.transpose_conv1d_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b_buf, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &ci_u);
        batch.set_bytes(5, &co_u);
        batch.set_bytes(6, &li_u);
        batch.set_bytes(7, &lo_u);
        batch.set_bytes(8, &k_u);
        batch.set_bytes(9, &s_u);
        batch.set_bytes(10, &p_u);
        batch.set_bytes(11, &has_bias);
        batch.dispatch_threads((l_out, c_out, 1), (l_out.min(64), c_out.min(4), 1));
        Ok(())
    }

    /// Channel-wise PixelNorm over `[channels, spatial]` FP32.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    pub fn pixel_norm(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        channels: usize,
        spatial: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let c_u = u32::try_from(channels).map_err(|_| MetalError::Shape("c".to_owned()))?;
        let s_u = u32::try_from(spatial).map_err(|_| MetalError::Shape("s".to_owned()))?;
        batch.set_pipeline(&self.pixel_norm_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &c_u);
        batch.set_bytes(3, &s_u);
        batch.set_bytes(4, &eps);
        batch.dispatch_threads((spatial, 1, 1), (spatial.min(256), 1, 1));
        Ok(())
    }

    /// GroupNorm over `[channels, spatial]` FP32.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: &MetalBuffer,
        bias: &MetalBuffer,
        y: BufferSlice<'_>,
        channels: usize,
        spatial: usize,
        num_groups: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let params = GroupNormParams {
            batch: 1,
            channels: u32::try_from(channels).map_err(|_| MetalError::Shape("c".to_owned()))?,
            hw: u32::try_from(spatial).map_err(|_| MetalError::Shape("s".to_owned()))?,
            num_groups: u32::try_from(num_groups).map_err(|_| MetalError::Shape("g".to_owned()))?,
            eps,
            has_affine: 1,
            act_mode: 0,
            _pad: 0,
        };
        batch.set_pipeline(&self.group_norm_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, weight, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((num_groups, 1, 1), (128, 1, 1));
        Ok(())
    }

    /// FP32 SiLU activation.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `n` overflows `u32`.
    pub fn silu_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        let params = ElemwiseActParams {
            count: u32::try_from(n).map_err(|_| MetalError::Shape("n".to_owned()))?,
            act_mode: 1,
        };
        batch.set_pipeline(&self.vision_act_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &params);
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        Ok(())
    }

    /// FP32 elementwise add `out = a + b`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `n` overflows `u32`.
    pub fn add_f32(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        out: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        let params = AddScaledF32Params {
            count: u32::try_from(n).map_err(|_| MetalError::Shape("n".to_owned()))?,
            alpha: 1.0,
            beta: 1.0,
        };
        batch.set_pipeline(&self.add_scaled_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, out);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        Ok(())
    }

    /// FP32 SnakeBeta periodic activation `[channels, len]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn snake_beta(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        alpha: &MetalBuffer,
        beta: &MetalBuffer,
        y: BufferSlice<'_>,
        channels: usize,
        len: usize,
    ) -> Result<(), MetalError> {
        if channels == 0 || len == 0 {
            return Ok(());
        }
        let params = AudioInferSnakeBetaParams {
            channels: u32::try_from(channels).map_err(|_| MetalError::Shape("c".to_owned()))?,
            seq_len: u32::try_from(len).map_err(|_| MetalError::Shape("l".to_owned()))?,
            log_scale: 1,
            pad0: 0,
        };
        batch.set_pipeline(&self.audio_infer_snake_beta_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, alpha, 0);
        batch.set_buffer(2, beta, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &params);
        batch.dispatch_threads((len, channels, 1), (len.min(64), channels.min(4), 1));
        Ok(())
    }

    /// 3D Depth-to-Space upsampling `[c_out*st*sh*sw, T, H, W] -> [c_out, T_out, H*sh, W*sw]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn depth_to_space_3d(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        c_out: usize,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        stride: (usize, usize, usize),
        trim_first_t: bool,
    ) -> Result<(), MetalError> {
        let (st, sh, sw) = stride;
        let t_off = if trim_first_t && st > 1 { st - 1 } else { 0 };
        let t_out = t_in * st - t_off;
        let co_u = u32::try_from(c_out).map_err(|_| MetalError::Shape("co".to_owned()))?;
        let ti_u = u32::try_from(t_in).map_err(|_| MetalError::Shape("ti".to_owned()))?;
        let hi_u = u32::try_from(h_in).map_err(|_| MetalError::Shape("hi".to_owned()))?;
        let wi_u = u32::try_from(w_in).map_err(|_| MetalError::Shape("wi".to_owned()))?;
        let st_u = u32::try_from(st).map_err(|_| MetalError::Shape("st".to_owned()))?;
        let sh_u = u32::try_from(sh).map_err(|_| MetalError::Shape("sh".to_owned()))?;
        let sw_u = u32::try_from(sw).map_err(|_| MetalError::Shape("sw".to_owned()))?;
        let trim_u = u32::from(trim_first_t);

        batch.set_pipeline(&self.depth_to_space_3d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &co_u);
        batch.set_bytes(3, &ti_u);
        batch.set_bytes(4, &hi_u);
        batch.set_bytes(5, &wi_u);
        batch.set_bytes(6, &st_u);
        batch.set_bytes(7, &sh_u);
        batch.set_bytes(8, &sw_u);
        batch.set_bytes(9, &trim_u);
        batch.dispatch_threads(
            (w_in * sw, h_in * sh, c_out * t_out),
            ((w_in * sw).min(16), (h_in * sh).min(16), 1),
        );
        Ok(())
    }

    /// Channels-Last 3x3x3 `im2col` in BF16: extracts `col[m_count, 27 * c_in]` from
    /// `x[t, h, w, c_in]` for flattened pixels `m_start..m_start + m_count`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `c_in` is not divisible by 4 or dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_3d_nhwc_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        col: BufferSlice<'_>,
        t: usize,
        h: usize,
        w: usize,
        c_in: usize,
        m_start: usize,
        m_count: usize,
        temporal_pad_mode: u32,
    ) -> Result<(), MetalError> {
        if !c_in.is_multiple_of(4) {
            return Err(MetalError::Shape(format!(
                "im2col_3d_nhwc_bf16 requires c_in ({c_in}) % 4 == 0"
            )));
        }
        if m_count == 0 || c_in == 0 {
            return Ok(());
        }
        let t_u = u32::try_from(t).map_err(|_| MetalError::Shape("t".to_owned()))?;
        let h_u = u32::try_from(h).map_err(|_| MetalError::Shape("h".to_owned()))?;
        let w_u = u32::try_from(w).map_err(|_| MetalError::Shape("w".to_owned()))?;
        let c_u = u32::try_from(c_in).map_err(|_| MetalError::Shape("c_in".to_owned()))?;
        let ms_u = u32::try_from(m_start).map_err(|_| MetalError::Shape("m_start".to_owned()))?;
        let mc_u = u32::try_from(m_count).map_err(|_| MetalError::Shape("m_count".to_owned()))?;
        let c4 = c_in / 4;

        batch.set_pipeline(&self.im2col_3d_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, col);
        batch.set_bytes(2, &t_u);
        batch.set_bytes(3, &h_u);
        batch.set_bytes(4, &w_u);
        batch.set_bytes(5, &c_u);
        batch.set_bytes(6, &ms_u);
        batch.set_bytes(7, &mc_u);
        batch.set_bytes(8, &temporal_pad_mode);
        batch.dispatch_threads((c4, 27, m_count), (c4.min(32), 9, 1));
        Ok(())
    }

    /// Fused `PixelNorm + SiLU` on Channels-Last `[num_pixels, channels]` BF16.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `channels` overflows `u32`.
    pub fn pixel_norm_silu_nhwc_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        num_pixels: usize,
        channels: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        if num_pixels == 0 || channels == 0 {
            return Ok(());
        }
        let c_u = u32::try_from(channels).map_err(|_| MetalError::Shape("c".to_owned()))?;
        batch.set_pipeline(&self.pixel_norm_silu_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &c_u);
        batch.set_bytes(3, &eps);
        batch.dispatch_threadgroups((num_pixels, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Channels-Last 3D Depth-to-Space upsampling in BF16:
    /// `[T_in, H_in, W_in, c_out*st*sh*sw] -> [T_out, H_in*sh, W_in*sw, c_out]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn depth_to_space_3d_nhwc_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        c_out: usize,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        stride: (usize, usize, usize),
        trim_first_t: bool,
    ) -> Result<(), MetalError> {
        let (st, sh, sw) = stride;
        let t_off = if trim_first_t && st > 1 { st - 1 } else { 0 };
        let t_out = t_in * st - t_off;
        let co_u = u32::try_from(c_out).map_err(|_| MetalError::Shape("co".to_owned()))?;
        let ti_u = u32::try_from(t_in).map_err(|_| MetalError::Shape("ti".to_owned()))?;
        let hi_u = u32::try_from(h_in).map_err(|_| MetalError::Shape("hi".to_owned()))?;
        let wi_u = u32::try_from(w_in).map_err(|_| MetalError::Shape("wi".to_owned()))?;
        let st_u = u32::try_from(st).map_err(|_| MetalError::Shape("st".to_owned()))?;
        let sh_u = u32::try_from(sh).map_err(|_| MetalError::Shape("sh".to_owned()))?;
        let sw_u = u32::try_from(sw).map_err(|_| MetalError::Shape("sw".to_owned()))?;
        let trim_u = u32::from(trim_first_t);

        batch.set_pipeline(&self.depth_to_space_3d_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &co_u);
        batch.set_bytes(3, &ti_u);
        batch.set_bytes(4, &hi_u);
        batch.set_bytes(5, &wi_u);
        batch.set_bytes(6, &st_u);
        batch.set_bytes(7, &sh_u);
        batch.set_bytes(8, &sw_u);
        batch.set_bytes(9, &trim_u);
        batch.dispatch_threads(
            (c_out, w_in * sw, t_out * h_in * sh),
            (c_out.min(32), (w_in * sw).min(8), 1),
        );
        Ok(())
    }

    /// Channels-Last 3D Space-to-Depth downsampling in BF16 (inverse of
    /// [`Self::depth_to_space_3d_nhwc_bf16`]):
    /// `[T_in, H_in, W_in, c_in] -> [T_out, H_in/sh, W_in/sw, c_in*st*sh*sw]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions are not divisible by `stride` or overflow `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn space_to_depth_3d_nhwc_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        c_in: usize,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        stride: (usize, usize, usize),
        pad_first_t: bool,
    ) -> Result<(), MetalError> {
        let (st, sh, sw) = stride;
        if st == 0 || sh == 0 || sw == 0 || !h_in.is_multiple_of(sh) || !w_in.is_multiple_of(sw) {
            return Err(MetalError::Shape(format!(
                "space_to_depth_3d input ({t_in},{h_in},{w_in}) incompatible with stride \
                 ({st},{sh},{sw})"
            )));
        }
        let t_pad = if pad_first_t && st > 1 { st - 1 } else { 0 };
        if !(t_in + t_pad).is_multiple_of(st) {
            return Err(MetalError::Shape(format!(
                "space_to_depth_3d t_in={t_in} + t_pad={t_pad} not divisible by st={st}"
            )));
        }
        let t_out = (t_in + t_pad) / st;
        let h_out = h_in / sh;
        let w_out = w_in / sw;
        let c_out = c_in * st * sh * sw;
        let ci_u = u32::try_from(c_in).map_err(|_| MetalError::Shape("ci".to_owned()))?;
        let ti_u = u32::try_from(t_in).map_err(|_| MetalError::Shape("ti".to_owned()))?;
        let hi_u = u32::try_from(h_in).map_err(|_| MetalError::Shape("hi".to_owned()))?;
        let wi_u = u32::try_from(w_in).map_err(|_| MetalError::Shape("wi".to_owned()))?;
        let st_u = u32::try_from(st).map_err(|_| MetalError::Shape("st".to_owned()))?;
        let sh_u = u32::try_from(sh).map_err(|_| MetalError::Shape("sh".to_owned()))?;
        let sw_u = u32::try_from(sw).map_err(|_| MetalError::Shape("sw".to_owned()))?;
        let pad_u = u32::from(pad_first_t);

        batch.set_pipeline(&self.space_to_depth_3d_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &ci_u);
        batch.set_bytes(3, &ti_u);
        batch.set_bytes(4, &hi_u);
        batch.set_bytes(5, &wi_u);
        batch.set_bytes(6, &st_u);
        batch.set_bytes(7, &sh_u);
        batch.set_bytes(8, &sw_u);
        batch.set_bytes(9, &pad_u);
        batch.dispatch_threads(
            (c_out, w_out, t_out * h_out),
            (c_out.min(32), w_out.min(8), 1),
        );
        Ok(())
    }

    /// Duplicates frame 0 once at the start of a Channels-Last `[T, H, W, C]` BF16 tensor,
    /// producing `[T + 1, H, W, C]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    pub fn dup_first_frame_nhwc_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        t_in: usize,
        frame_elems: usize,
    ) -> Result<(), MetalError> {
        if t_in == 0 || frame_elems == 0 {
            return Ok(());
        }
        let ti_u = u32::try_from(t_in).map_err(|_| MetalError::Shape("t_in".to_owned()))?;
        let fe_u =
            u32::try_from(frame_elems).map_err(|_| MetalError::Shape("frame_elems".to_owned()))?;
        batch.set_pipeline(&self.dup_first_frame_nhwc_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &ti_u);
        batch.set_bytes(3, &fe_u);
        batch.dispatch_threads((frame_elems, t_in + 1, 1), (frame_elems.min(256), 1, 1));
        Ok(())
    }

    /// Fused channel-group mean residual add in Channels-Last `[spatial, c_out]` BF16:
    /// `main[s, oc] += mean_{g=0..group_size}(res[s, oc * group_size + g])`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `group_size == 0` or dimensions overflow `u32`.
    pub fn channel_group_mean_add_nhwc_bf16(
        &self,
        batch: &CommandBatch,
        main_buf: BufferSlice<'_>,
        res_buf: BufferSlice<'_>,
        spatial: usize,
        c_out: usize,
        group_size: usize,
    ) -> Result<(), MetalError> {
        if group_size == 0 {
            return Err(MetalError::Shape("group_size must be > 0".to_owned()));
        }
        if spatial == 0 || c_out == 0 {
            return Ok(());
        }
        let sp_u = u32::try_from(spatial).map_err(|_| MetalError::Shape("spatial".to_owned()))?;
        let co_u = u32::try_from(c_out).map_err(|_| MetalError::Shape("c_out".to_owned()))?;
        let gs_u =
            u32::try_from(group_size).map_err(|_| MetalError::Shape("group_size".to_owned()))?;
        batch.set_pipeline(&self.channel_group_mean_add_nhwc_bf16);
        batch.set_slice(0, main_buf);
        batch.set_slice(1, res_buf);
        batch.set_bytes(2, &sp_u);
        batch.set_bytes(3, &co_u);
        batch.set_bytes(4, &gs_u);
        batch.dispatch_threads((c_out, spatial, 1), (c_out.min(64), spatial.min(4), 1));
        Ok(())
    }

    /// GPU 2x2 nearest-neighbor upsample `[C, H, W] -> [C, 2*H, 2*W]` FP32.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    pub fn upsample_nearest_2x_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        channels: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<(), MetalError> {
        if channels == 0 || h_in == 0 || w_in == 0 {
            return Ok(());
        }
        let h_out = h_in
            .checked_mul(2)
            .ok_or_else(|| MetalError::Shape("h_out".to_owned()))?;
        let w_out = w_in
            .checked_mul(2)
            .ok_or_else(|| MetalError::Shape("w_out".to_owned()))?;
        let total = channels
            .checked_mul(h_out)
            .and_then(|v| v.checked_mul(w_out))
            .ok_or_else(|| MetalError::Shape("upsample total".to_owned()))?;
        let params = Resize2dParams {
            bc_count: u32::try_from(channels).map_err(|_| MetalError::Shape("c".to_owned()))?,
            h_in: u32::try_from(h_in).map_err(|_| MetalError::Shape("h_in".to_owned()))?,
            w_in: u32::try_from(w_in).map_err(|_| MetalError::Shape("w_in".to_owned()))?,
            h_out: u32::try_from(h_out).map_err(|_| MetalError::Shape("h_out".to_owned()))?,
            w_out: u32::try_from(w_out).map_err(|_| MetalError::Shape("w_out".to_owned()))?,
            clamp_01: 0,
        };
        batch.set_pipeline(&self.upsample_nearest_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &params);
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
        Ok(())
    }

    /// GPU stereo log-mel reshape `[stereo_ch, t_len, mel_bins] -> [stereo_ch * mel_bins, t_len]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    pub fn reshape_stereo_mel_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        stereo_ch: usize,
        t_len: usize,
        mel_bins: usize,
    ) -> Result<(), MetalError> {
        if stereo_ch == 0 || t_len == 0 || mel_bins == 0 {
            return Ok(());
        }
        let s_u =
            u32::try_from(stereo_ch).map_err(|_| MetalError::Shape("stereo_ch".to_owned()))?;
        let t_u = u32::try_from(t_len).map_err(|_| MetalError::Shape("t_len".to_owned()))?;
        let m_u = u32::try_from(mel_bins).map_err(|_| MetalError::Shape("mel_bins".to_owned()))?;
        batch.set_pipeline(&self.reshape_stereo_mel_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &s_u);
        batch.set_bytes(3, &t_u);
        batch.set_bytes(4, &m_u);
        batch.dispatch_threads(
            (t_len, stereo_ch * mel_bins, 1),
            (t_len.min(64), (stereo_ch * mel_bins).min(4), 1),
        );
        Ok(())
    }

    /// GPU elementwise FP32 buffer copy `dst[..n] = src[..n]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `n` overflows `u32`.
    pub fn copy_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n: usize,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        let params = ElemwiseActParams {
            count: u32::try_from(n).map_err(|_| MetalError::Shape("n".to_owned()))?,
            act_mode: 0,
        };
        batch.set_pipeline(&self.vision_act_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &params);
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        Ok(())
    }

    /// GPU fused `dst = dst * dst_scale + src * src_scale` in FP32.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if `n` overflows `u32`.
    pub fn add_scaled_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        n: usize,
        src_scale: f32,
        dst_scale: f32,
    ) -> Result<(), MetalError> {
        if n == 0 {
            return Ok(());
        }
        let params = AddScaledF32Params {
            count: u32::try_from(n).map_err(|_| MetalError::Shape("n".to_owned()))?,
            alpha: src_scale,
            beta: dst_scale,
        };
        batch.set_pipeline(&self.add_scaled_f32);
        batch.set_slice(0, src);
        // When `dst_scale == 0.0`, avoid reading potentially NaN-initialized `dst`.
        batch.set_slice(1, if dst_scale == 0.0 { src } else { dst });
        batch.set_slice(2, dst);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((n, 1, 1), (n.min(256), 1, 1));
        Ok(())
    }

    /// GPU layout transpose `[C, spatial]` FP32 -> `[spatial, C]` BF16.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions overflow `u32`.
    pub fn cthw_f32_to_thwc_bf16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        channels: usize,
        spatial: usize,
    ) -> Result<(), MetalError> {
        if channels == 0 || spatial == 0 {
            return Ok(());
        }
        let total = channels
            .checked_mul(spatial)
            .ok_or_else(|| MetalError::Shape("cthw total".to_owned()))?;
        let params = LayoutPermuteParams {
            batch: 1,
            channels: u32::try_from(channels)
                .map_err(|_| MetalError::Shape("channels".to_owned()))?,
            hw: u32::try_from(spatial).map_err(|_| MetalError::Shape("spatial".to_owned()))?,
            act_mode: 0,
        };
        batch.set_pipeline(&self.nchw_f32_to_nhwc_bf16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &params);
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
        Ok(())
    }
}

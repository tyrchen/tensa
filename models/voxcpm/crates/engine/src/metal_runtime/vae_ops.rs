//! AudioVAE V2 native FP32 compute dispatchers (`clade:DES-418`).

use std::sync::Arc;

use tensa_ops::SharedF32Ops;

use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext},
};

type Pso = ComputePipeline;

#[repr(C)]
#[derive(Clone, Copy)]
struct AddScaledF32Params {
    count: u32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ElemwiseActParams {
    count: u32,
    act_mode: u32,
}

/// Pre-compiled Metal FP32 compute pipelines for AudioVAE V2 (causal 1D convs, transposed convs,
/// Snake1d, sample-rate FiLM conditioning).
pub struct AudioVaeOps {
    ctx: Arc<MetalContext>,
    shared_f32: SharedF32Ops,
    dummy_buf: MetalBuffer,
    pad_or_concat_left_f32: Pso,
    dw_conv1d_f32: Pso,
    conv1d_general_f32: Pso,
    conv_transpose1d_f32: Pso,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    conv_transpose1d_tiled_f32: Pso,
    snake1d_f32: Pso,
    sr_cond_scale_bias_f32: Pso,
    sr_cond_add_f32: Pso,
    sr_cond_concat_f32: Pso,
    add_scaled_f32: Pso,
    vision_act_f32: Pso,
    noise_block_f32: Pso,
}

impl std::fmt::Debug for AudioVaeOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioVaeOps")
            .field("device", &self.ctx.device_name())
            .finish()
    }
}

impl AudioVaeOps {
    /// Compiles and caches all AudioVAE V2 compute pipelines from the embedded `.metallib`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any kernel fails to compile.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self, MetalError> {
        let shared_f32 = ctx.load_shared_f32_ops()?;
        let shared_ops = ctx.load_shared_ops_library()?;
        let dummy_buf = ctx.alloc_buffer(64)?;
        Ok(Self {
            pad_or_concat_left_f32: ctx.pipeline("pad_or_concat_left_f32")?,
            dw_conv1d_f32: ctx.pipeline("dw_conv1d_f32")?,
            conv1d_general_f32: ctx.pipeline("conv1d_general_f32")?,
            conv_transpose1d_f32: ctx.pipeline("conv_transpose1d_f32")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            conv_transpose1d_tiled_f32: ctx.pipeline("conv_transpose1d_tiled_f32")?,
            snake1d_f32: ctx.pipeline("snake1d_f32")?,
            sr_cond_scale_bias_f32: ctx.pipeline("sr_cond_scale_bias_f32")?,
            sr_cond_add_f32: ctx.pipeline("sr_cond_add_f32")?,
            sr_cond_concat_f32: ctx.pipeline("sr_cond_concat_f32")?,
            add_scaled_f32: shared_ops.pipeline("add_scaled_f32")?,
            vision_act_f32: shared_ops.pipeline("vision_act_f32")?,
            noise_block_f32: ctx.pipeline("noise_block_f32")?,
            ctx,
            shared_f32,
            dummy_buf,
        })
    }

    /// Underlying [`MetalContext`].
    #[must_use]
    pub fn ctx(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Zero-pads `left_len` frames or concatenates `prev[left_len, C]` on the left of `x[t_in, C]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn pad_or_concat_left_f32(
        &self,
        batch: &CommandBatch,
        prev: Option<BufferSlice<'_>>,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        left_len: usize,
        t_in: usize,
        channels: usize,
    ) -> Result<(), MetalError> {
        let total_t = left_len
            .checked_add(t_in)
            .ok_or_else(|| MetalError::Shape("pad_or_concat_left total_t overflow".to_owned()))?;
        check_f32_2d("pad_left.x", x, t_in, channels)?;
        check_f32_2d("pad_left.dst", dst, total_t, channels)?;
        if let Some(p) = prev {
            check_f32_2d("pad_left.prev", p, left_len, channels)?;
        }
        if total_t == 0 || channels == 0 {
            return Ok(());
        }
        let left_u = to_u32("pad_left.left_len", left_len)?;
        let tin_u = to_u32("pad_left.t_in", t_in)?;
        let c_u = to_u32("pad_left.channels", channels)?;
        let has_prev: u32 = u32::from(prev.is_some());
        batch.set_pipeline(&self.pad_or_concat_left_f32);
        match prev {
            Some(p) => batch.set_slice(0, p),
            None => batch.set_buffer(0, &self.dummy_buf, 0),
        }
        batch.set_slice(1, x);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &left_u);
        batch.set_bytes(4, &tin_u);
        batch.set_bytes(5, &c_u);
        batch.set_bytes(6, &has_prev);
        batch.dispatch_threads((channels, total_t, 1), (32, 8, 1));
        Ok(())
    }

    /// Extracts `[start_t .. start_t + out_len]` from `src[>= start_t + out_len, C]` into `dst`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_time_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        start_t: usize,
        out_len: usize,
        channels: usize,
    ) -> Result<(), MetalError> {
        let end_t = start_t
            .checked_add(out_len)
            .ok_or_else(|| MetalError::Shape("slice_time end_t overflow".to_owned()))?;
        check_f32_2d("slice_time.src", src, end_t, channels)?;
        check_f32_2d("slice_time.dst", dst, out_len, channels)?;
        if out_len == 0 || channels == 0 {
            return Ok(());
        }
        let count = out_len
            .checked_mul(channels)
            .ok_or_else(|| MetalError::Shape("slice_time count overflow".to_owned()))?;
        let byte_off = start_t
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MetalError::Shape("slice_time byte offset overflow".to_owned()))?;
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| MetalError::Shape("slice_time byte len overflow".to_owned()))?;
        let src_sub = src.subslice(byte_off, byte_len)?;
        let params = ElemwiseActParams {
            count: to_u32("slice_time.count", count)?,
            act_mode: 0,
        };
        batch.set_pipeline(&self.vision_act_f32);
        batch.set_slice(0, src_sub);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &params);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Dispatches the optimal FP32 1D convolution kernel (depthwise, pointwise `K=1` tiled GEMM,
    /// or general grouped/strided/dilated) on an already-padded input `x[t_in, c_in]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on invalid geometry or buffer bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        t_in: usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<usize, MetalError> {
        if kernel_size == 0 || stride == 0 || dilation == 0 || groups == 0 {
            return Err(MetalError::Shape(format!(
                "invalid conv1d params: k={kernel_size} s={stride} d={dilation} g={groups}"
            )));
        }
        if !c_in.is_multiple_of(groups) || !c_out.is_multiple_of(groups) {
            return Err(MetalError::Shape(format!(
                "conv1d channels ({c_in}, {c_out}) not divisible by groups={groups}"
            )));
        }
        let eff_k = (kernel_size - 1)
            .checked_mul(dilation)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| MetalError::Shape("conv1d eff_k overflow".to_owned()))?;
        if t_in < eff_k {
            return Err(MetalError::Shape(format!(
                "conv1d input length {t_in} < effective kernel {eff_k}"
            )));
        }
        let t_out = (t_in - eff_k) / stride + 1;
        check_f32_2d("conv1d.x", x, t_in, c_in)?;
        check_f32_2d("conv1d.y", y, t_out, c_out)?;
        let c_in_per_group = c_in / groups;
        let w_need = c_out
            .checked_mul(kernel_size)
            .and_then(|v| v.checked_mul(c_in_per_group))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MetalError::Shape("conv1d.w size overflow".to_owned()))?;
        if w.byte_len() < w_need {
            return Err(MetalError::Shape(format!(
                "conv1d.w: buffer too small ({} < {w_need} bytes)",
                w.byte_len()
            )));
        }
        if let Some(b) = bias {
            let b_need = c_out
                .checked_mul(4)
                .ok_or_else(|| MetalError::Shape("conv1d.bias size overflow".to_owned()))?;
            if b.byte_len() < b_need {
                return Err(MetalError::Shape(format!(
                    "conv1d.bias: buffer too small ({} < {b_need} bytes)",
                    b.byte_len()
                )));
            }
        }

        let (bias_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let to_u = to_u32("conv1d.t_out", t_out)?;
        let ci_u = to_u32("conv1d.c_in", c_in)?;
        let co_u = to_u32("conv1d.c_out", c_out)?;
        let k_u = to_u32("conv1d.k", kernel_size)?;
        let s_u = to_u32("conv1d.s", stride)?;
        let d_u = to_u32("conv1d.d", dilation)?;
        let g_u = to_u32("conv1d.g", groups)?;

        if groups == c_in && c_in == c_out && stride == 1 {
            // Fast depthwise path
            batch.set_pipeline(&self.dw_conv1d_f32);
            batch.set_slice(0, x);
            batch.set_buffer(1, w, 0);
            batch.set_buffer(2, bias_buf, 0);
            batch.set_slice(3, y);
            batch.set_bytes(4, &to_u);
            batch.set_bytes(5, &co_u);
            batch.set_bytes(6, &k_u);
            batch.set_bytes(7, &d_u);
            batch.set_bytes(8, &has_bias);
            batch.dispatch_threads((c_out, t_out, 1), (32, 8, 1));
        } else if kernel_size == 1 && stride == 1 && dilation == 1 && groups == 1 {
            // Fast pointwise FP32 GEMV/GEMM delegated to `tensa-ops` (`SharedF32Ops`).
            if t_out == 1 {
                batch.set_pipeline(self.shared_f32.f32_gemv());
                batch.set_slice(0, x);
                batch.set_buffer(1, w, 0);
                batch.set_buffer(2, bias_buf, 0);
                batch.set_slice(3, y);
                batch.set_bytes(4, &ci_u);
                batch.set_bytes(5, &co_u);
                batch.set_bytes(6, &has_bias);
                batch.dispatch_threadgroups((c_out.div_ceil(4), 1, 1), (128, 1, 1));
            } else {
                let (pso, tile) = if let Some(nax) = self.shared_f32.f32_gemm_nax()
                    && t_out >= 32
                    && c_out >= 32
                {
                    (nax, 64usize)
                } else {
                    (self.shared_f32.f32_gemm(), 32usize)
                };
                batch.set_pipeline(pso);
                batch.set_slice(0, x);
                batch.set_buffer(1, w, 0);
                batch.set_buffer(2, bias_buf, 0);
                batch.set_slice(3, y);
                batch.set_bytes(4, &to_u);
                batch.set_bytes(5, &ci_u);
                batch.set_bytes(6, &co_u);
                batch.set_bytes(7, &has_bias);
                batch.dispatch_threadgroups(
                    (c_out.div_ceil(tile), t_out.div_ceil(tile), 1),
                    (128, 1, 1),
                );
            }
        } else {
            // General strided/dilated/grouped conv1d
            batch.set_pipeline(&self.conv1d_general_f32);
            batch.set_slice(0, x);
            batch.set_buffer(1, w, 0);
            batch.set_buffer(2, bias_buf, 0);
            batch.set_slice(3, y);
            batch.set_bytes(4, &to_u);
            batch.set_bytes(5, &ci_u);
            batch.set_bytes(6, &co_u);
            batch.set_bytes(7, &k_u);
            batch.set_bytes(8, &s_u);
            batch.set_bytes(9, &d_u);
            batch.set_bytes(10, &g_u);
            batch.set_bytes(11, &has_bias);
            batch.dispatch_threadgroups((c_out.div_ceil(4), t_out, 1), (128, 1, 1));
        }

        Ok(t_out)
    }

    /// Dispatches FP32 1D transposed convolution matching MLX `conv_transpose1d` with integrated
    /// `[left_skip .. left_skip + t_out_len)` slicing.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on invalid dimensions or buffer bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        t_in: usize,
        t_out_len: usize,
        left_skip: usize,
        c_in: usize,
        c_out: usize,
        kernel_size: usize,
        stride: usize,
    ) -> Result<(), MetalError> {
        if t_in == 0 || kernel_size == 0 || stride == 0 {
            return Err(MetalError::Shape(format!(
                "invalid conv_transpose1d params: t_in={t_in} k={kernel_size} s={stride}"
            )));
        }
        let raw_len = (t_in - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(kernel_size))
            .ok_or_else(|| MetalError::Shape("conv_transpose1d raw_len overflow".to_owned()))?;
        let end = left_skip
            .checked_add(t_out_len)
            .ok_or_else(|| MetalError::Shape("conv_transpose1d slice overflow".to_owned()))?;
        if end > raw_len {
            return Err(MetalError::Shape(format!(
                "conv_transpose1d slice [{left_skip}..{end}] exceeds raw_len={raw_len}"
            )));
        }
        check_f32_2d("conv_t.x", x, t_in, c_in)?;
        check_f32_2d("conv_t.y", y, t_out_len, c_out)?;
        let w_need = c_out
            .checked_mul(kernel_size)
            .and_then(|v| v.checked_mul(c_in))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MetalError::Shape("conv_t.w size overflow".to_owned()))?;
        if w.byte_len() < w_need {
            return Err(MetalError::Shape(format!(
                "conv_t.w: buffer too small ({} < {w_need} bytes)",
                w.byte_len()
            )));
        }
        if let Some(b) = bias {
            let b_need = c_out
                .checked_mul(4)
                .ok_or_else(|| MetalError::Shape("conv_t.bias size overflow".to_owned()))?;
            if b.byte_len() < b_need {
                return Err(MetalError::Shape(format!(
                    "conv_t.bias: buffer too small ({} < {b_need} bytes)",
                    b.byte_len()
                )));
            }
        }
        if t_out_len == 0 || c_out == 0 {
            return Ok(());
        }

        let (bias_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        let ti_u = to_u32("conv_t.t_in", t_in)?;
        let to_u = to_u32("conv_t.t_out_len", t_out_len)?;
        let ls_u = to_u32("conv_t.left_skip", left_skip)?;
        let ci_u = to_u32("conv_t.c_in", c_in)?;
        let co_u = to_u32("conv_t.c_out", c_out)?;
        let k_u = to_u32("conv_t.k", kernel_size)?;
        let s_u = to_u32("conv_t.s", stride)?;

        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if c_in >= 16 && c_out >= 16 && t_out_len >= stride {
            let q_min = left_skip / stride;
            let q_max = (left_skip + t_out_len - 1) / stride;
            let num_q = q_max - q_min + 1;
            batch.set_pipeline(&self.conv_transpose1d_tiled_f32);
            batch.set_slice(0, x);
            batch.set_buffer(1, w, 0);
            batch.set_buffer(2, bias_buf, 0);
            batch.set_slice(3, y);
            batch.set_bytes(4, &ti_u);
            batch.set_bytes(5, &to_u);
            batch.set_bytes(6, &ls_u);
            batch.set_bytes(7, &ci_u);
            batch.set_bytes(8, &co_u);
            batch.set_bytes(9, &k_u);
            batch.set_bytes(10, &s_u);
            batch.set_bytes(11, &has_bias);
            batch.dispatch_threadgroups(
                (c_out.div_ceil(32), num_q.div_ceil(32), stride),
                (128, 1, 1),
            );
            return Ok(());
        }

        batch.set_pipeline(&self.conv_transpose1d_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias_buf, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &ti_u);
        batch.set_bytes(5, &to_u);
        batch.set_bytes(6, &ls_u);
        batch.set_bytes(7, &ci_u);
        batch.set_bytes(8, &co_u);
        batch.set_bytes(9, &k_u);
        batch.set_bytes(10, &s_u);
        batch.set_bytes(11, &has_bias);
        batch.dispatch_threadgroups((c_out.div_ceil(4), t_out_len, 1), (128, 1, 1));
        Ok(())
    }

    /// Encodes periodic Snake1d activation `y = x + inv_alpha * sin(alpha * x)^2`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn snake1d_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        alpha: &MetalBuffer,
        inv_alpha: &MetalBuffer,
        y: BufferSlice<'_>,
        t_len: usize,
        channels: usize,
    ) -> Result<(), MetalError> {
        check_f32_2d("snake1d.x", x, t_len, channels)?;
        check_f32_2d("snake1d.y", y, t_len, channels)?;
        if t_len == 0 || channels == 0 {
            return Ok(());
        }
        let t_u = to_u32("snake1d.t_len", t_len)?;
        let c_u = to_u32("snake1d.channels", channels)?;
        batch.set_pipeline(&self.snake1d_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, alpha, 0);
        batch.set_buffer(2, inv_alpha, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &t_u);
        batch.set_bytes(5, &c_u);
        batch.dispatch_threads((channels, t_len, 1), (32, 8, 1));
        Ok(())
    }

    /// Encodes FiLM sample-rate conditioning (`scale_bias`).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn sr_cond_scale_bias_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale_embed: &MetalBuffer,
        bias_embed: &MetalBuffer,
        y: BufferSlice<'_>,
        t_len: usize,
        channels: usize,
        sr_idx: usize,
    ) -> Result<(), MetalError> {
        check_f32_2d("sr_cond.x", x, t_len, channels)?;
        check_f32_2d("sr_cond.y", y, t_len, channels)?;
        let emb_need = sr_idx
            .checked_add(1)
            .and_then(|n| n.checked_mul(channels))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MetalError::Shape("sr_cond.embed size overflow".to_owned()))?;
        if scale_embed.byte_len() < emb_need || bias_embed.byte_len() < emb_need {
            return Err(MetalError::Shape(format!(
                "sr_cond embedding too small for sr_idx={sr_idx} channels={channels} (need \
                 {emb_need} bytes)"
            )));
        }
        if t_len == 0 || channels == 0 {
            return Ok(());
        }
        let t_u = to_u32("sr_cond.t", t_len)?;
        let c_u = to_u32("sr_cond.c", channels)?;
        let i_u = to_u32("sr_cond.sr_idx", sr_idx)?;
        batch.set_pipeline(&self.sr_cond_scale_bias_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, scale_embed, 0);
        batch.set_buffer(2, bias_embed, 0);
        batch.set_slice(3, y);
        batch.set_bytes(4, &t_u);
        batch.set_bytes(5, &c_u);
        batch.set_bytes(6, &i_u);
        batch.dispatch_threads((channels, t_len, 1), (32, 8, 1));
        Ok(())
    }

    /// Encodes additive sample-rate conditioning.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn sr_cond_add_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        cond_embed: &MetalBuffer,
        y: BufferSlice<'_>,
        t_len: usize,
        channels: usize,
        sr_idx: usize,
    ) -> Result<(), MetalError> {
        check_f32_2d("sr_add.x", x, t_len, channels)?;
        check_f32_2d("sr_add.y", y, t_len, channels)?;
        let emb_need = sr_idx
            .checked_add(1)
            .and_then(|n| n.checked_mul(channels))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MetalError::Shape("sr_add.embed size overflow".to_owned()))?;
        if cond_embed.byte_len() < emb_need {
            return Err(MetalError::Shape(format!(
                "sr_add embedding too small for sr_idx={sr_idx} channels={channels} (need \
                 {emb_need} bytes)"
            )));
        }
        if t_len == 0 || channels == 0 {
            return Ok(());
        }
        let t_u = to_u32("sr_add.t", t_len)?;
        let c_u = to_u32("sr_add.c", channels)?;
        let i_u = to_u32("sr_add.sr_idx", sr_idx)?;
        batch.set_pipeline(&self.sr_cond_add_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, cond_embed, 0);
        batch.set_slice(2, y);
        batch.set_bytes(3, &t_u);
        batch.set_bytes(4, &c_u);
        batch.set_bytes(5, &i_u);
        batch.dispatch_threads((channels, t_len, 1), (32, 8, 1));
        Ok(())
    }

    /// Encodes concat sample-rate conditioning.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn sr_cond_concat_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        cond_embed: &MetalBuffer,
        y: BufferSlice<'_>,
        t_len: usize,
        c_in: usize,
        cond_dim: usize,
        sr_idx: usize,
    ) -> Result<(), MetalError> {
        let total = c_in
            .checked_add(cond_dim)
            .ok_or_else(|| MetalError::Shape("sr_concat overflow".to_owned()))?;
        check_f32_2d("sr_concat.x", x, t_len, c_in)?;
        check_f32_2d("sr_concat.y", y, t_len, total)?;
        let emb_need = sr_idx
            .checked_add(1)
            .and_then(|n| n.checked_mul(cond_dim))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MetalError::Shape("sr_concat.embed size overflow".to_owned()))?;
        if cond_embed.byte_len() < emb_need {
            return Err(MetalError::Shape(format!(
                "sr_concat embedding too small for sr_idx={sr_idx} cond_dim={cond_dim} (need \
                 {emb_need} bytes)"
            )));
        }
        if t_len == 0 || total == 0 {
            return Ok(());
        }
        let t_u = to_u32("sr_concat.t", t_len)?;
        let ci_u = to_u32("sr_concat.c_in", c_in)?;
        let cd_u = to_u32("sr_concat.cond_dim", cond_dim)?;
        let i_u = to_u32("sr_concat.sr_idx", sr_idx)?;
        batch.set_pipeline(&self.sr_cond_concat_f32);
        batch.set_slice(0, x);
        batch.set_buffer(1, cond_embed, 0);
        batch.set_slice(2, y);
        batch.set_bytes(3, &t_u);
        batch.set_bytes(4, &ci_u);
        batch.set_bytes(5, &cd_u);
        batch.set_bytes(6, &i_u);
        batch.dispatch_threads((total, t_len, 1), (32, 8, 1));
        Ok(())
    }

    /// Elementwise FP32 addition `dst = a + b`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn add_f32(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        check_f32_2d("add_f32.a", a, 1, count)?;
        check_f32_2d("add_f32.b", b, 1, count)?;
        check_f32_2d("add_f32.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let params = AddScaledF32Params {
            count: to_u32("add_f32.count", count)?,
            alpha: 1.0,
            beta: 1.0,
        };
        batch.set_pipeline(&self.add_scaled_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Elementwise FP32 `dst = tanh(x)`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn tanh_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        check_f32_2d("tanh_f32.x", x, 1, count)?;
        check_f32_2d("tanh_f32.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let params = ElemwiseActParams {
            count: to_u32("tanh_f32.count", count)?,
            act_mode: 4,
        };
        batch.set_pipeline(&self.vision_act_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &params);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// NoiseBlock broadcast multiply-add `dst[t, c] = x[t, c] + noise[t] * h[t, c]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn noise_block_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        h: BufferSlice<'_>,
        noise: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        t_len: usize,
        channels: usize,
    ) -> Result<(), MetalError> {
        check_f32_2d("noise_block.x", x, t_len, channels)?;
        check_f32_2d("noise_block.h", h, t_len, channels)?;
        check_f32_2d("noise_block.noise", noise, t_len, 1)?;
        check_f32_2d("noise_block.dst", dst, t_len, channels)?;
        if t_len == 0 || channels == 0 {
            return Ok(());
        }
        let t_u = to_u32("noise_block.t", t_len)?;
        let c_u = to_u32("noise_block.c", channels)?;
        batch.set_pipeline(&self.noise_block_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, h);
        batch.set_slice(2, noise);
        batch.set_slice(3, dst);
        batch.set_bytes(4, &t_u);
        batch.set_bytes(5, &c_u);
        batch.dispatch_threads((channels, t_len, 1), (32, 8, 1));
        Ok(())
    }
}

fn to_u32(label: &str, v: usize) -> Result<u32, MetalError> {
    u32::try_from(v).map_err(|_| MetalError::Shape(format!("{label} ({v}) exceeds u32::MAX")))
}

fn check_f32_2d(
    label: &str,
    slice: BufferSlice<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    if !slice.offset().is_multiple_of(4) {
        return Err(MetalError::Shape(format!(
            "{label}: f32 slice offset {} is not 4-byte aligned",
            slice.offset()
        )));
    }
    let need = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| MetalError::Shape(format!("{label} byte size overflow ({rows}x{cols})")))?;
    if slice.len() < need {
        return Err(MetalError::Shape(format!(
            "{label}: buffer too small ({} < {need} bytes for {rows}x{cols} f32)",
            slice.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn det_f32(len: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let v = ((s >> 33) as f32) / (u32::MAX as f32) - 0.5;
                v * scale
            })
            .collect()
    }

    #[test]
    fn test_should_match_cpu_reference_for_pointwise_conv1d_sg_f32() {
        let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
        let ops = AudioVaeOps::new(ctx.clone()).expect("vae ops");

        for (t_in, c_in, c_out, with_bias) in [(64, 64, 64, true), (45, 37, 51, false)] {
            let x = det_f32(t_in * c_in, 1.0, 11);
            let w = det_f32(c_out * c_in, 0.5, 22);
            let bias = det_f32(c_out, 0.3, 33);

            let x_buf = ctx.buffer_from_slice(&x).expect("x");
            let w_buf = ctx.buffer_from_slice(&w).expect("w");
            let b_buf = ctx.buffer_from_slice(&bias).expect("b");
            let y_buf = ctx.alloc_buffer(t_in * c_out * 4).expect("y");

            let batch = ctx.begin_batch().expect("batch");
            let t_out = ops
                .conv1d_f32(
                    &batch,
                    x_buf.as_slice(),
                    &w_buf,
                    with_bias.then_some(&b_buf),
                    y_buf.as_slice(),
                    t_in,
                    c_in,
                    c_out,
                    1,
                    1,
                    1,
                    1,
                )
                .expect("conv1d k=1");
            assert_eq!(t_out, t_in);
            batch.commit_and_wait().expect("commit");

            let got = y_buf.read_vec::<f32>(0, t_in * c_out).expect("read y");
            let mut max_err = 0.0_f32;
            for t in 0..t_in {
                for co in 0..c_out {
                    let mut acc = if with_bias { bias[co] } else { 0.0 };
                    for ci in 0..c_in {
                        acc += x[t * c_in + ci] * w[co * c_in + ci];
                    }
                    let err = (got[t * c_out + co] - acc).abs();
                    max_err = max_err.max(err);
                }
            }
            assert!(
                max_err < 1e-4,
                "pointwise conv1d max_err={max_err} for ({t_in},{c_in},{c_out},bias={with_bias})"
            );
        }
    }

    #[test]
    fn test_should_match_cpu_reference_for_conv_transpose1d_tiled_f32() {
        let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
        let ops = AudioVaeOps::new(ctx.clone()).expect("vae ops");

        // Cover AudioVAE strides (2, 5, 6, 8) plus non-aligned channels and non-zero left_skip.
        let cases = [
            (
                19_usize, 32_usize, 24_usize, 4_usize, 2_usize, 0_usize, 36_usize, true,
            ),
            (23, 48, 37, 10, 5, 3, 108, true),
            (17, 40, 32, 12, 6, 6, 96, false),
            (21, 64, 48, 16, 8, 4, 164, true),
        ];

        for (idx, &(t_in, c_in, c_out, k, s, left_skip, t_out_len, with_bias)) in
            cases.iter().enumerate()
        {
            let x = det_f32(t_in * c_in, 0.8, 100 + idx as u64);
            let w = det_f32(c_out * k * c_in, 0.4, 200 + idx as u64);
            let bias = det_f32(c_out, 0.25, 300 + idx as u64);

            let x_buf = ctx.buffer_from_slice(&x).expect("x");
            let w_buf = ctx.buffer_from_slice(&w).expect("w");
            let b_buf = ctx.buffer_from_slice(&bias).expect("b");
            let y_buf = ctx.alloc_buffer(t_out_len * c_out * 4).expect("y");

            let batch = ctx.begin_batch().expect("batch");
            ops.conv_transpose1d_f32(
                &batch,
                x_buf.as_slice(),
                &w_buf,
                with_bias.then_some(&b_buf),
                y_buf.as_slice(),
                t_in,
                t_out_len,
                left_skip,
                c_in,
                c_out,
                k,
                s,
            )
            .expect("conv_transpose1d");
            batch.commit_and_wait().expect("commit");

            let got = y_buf.read_vec::<f32>(0, t_out_len * c_out).expect("read y");
            let mut max_err = 0.0_f32;
            for t in 0..t_out_len {
                let raw_t = t + left_skip;
                for co in 0..c_out {
                    let mut acc = if with_bias { bias[co] } else { 0.0 };
                    for ki in 0..k {
                        if raw_t >= ki && (raw_t - ki).is_multiple_of(s) {
                            let ti = (raw_t - ki) / s;
                            if ti < t_in {
                                for ci in 0..c_in {
                                    acc += x[ti * c_in + ci] * w[(co * k + ki) * c_in + ci];
                                }
                            }
                        }
                    }
                    let err = (got[t * c_out + co] - acc).abs();
                    max_err = max_err.max(err);
                }
            }
            assert!(
                max_err < 1e-4,
                "conv_transpose1d case {idx} (s={s}, k={k}, skip={left_skip}) max_err={max_err}"
            );
        }
    }
}

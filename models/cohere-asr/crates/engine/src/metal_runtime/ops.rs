//! High-level typed GPU kernel dispatchers for Dense, FastConformer, Decoder, and Alignment ops.
//!
//! All model-specific compute pipelines are compiled once at load time and cached inside
//! [`MetalOps`] so hot-path dispatches incur zero HashMap lookups and zero locks.

use std::sync::Arc;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_ops::SharedBf16Ops;
#[cfg(feature = "cuda")]
use tensa_ops::cuda::SharedBf16Ops;
use tensa_ops::{
    InferArgmaxParams, InferCausalAttnParams, InferNormParams, NopeAttnParams, NopeKvAppendParams,
};

use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext},
    loader::WeightMatrix,
};

struct CachedPipelines {
    // Shared `tensa-ops` pipelines
    bias_add_rows_bf16: ComputePipeline,
    infer_rms_norm_bf16: ComputePipeline,
    nope_kv_append_bf16: ComputePipeline,
    infer_causal_gqa_attn_bf16: ComputePipeline,
    nope_gqa_attn_bf16: ComputePipeline,
    infer_argmax_stage1_bf16: ComputePipeline,
    infer_argmax_stage2_f32: ComputePipeline,
    infer_copy_bf16: ComputePipeline,
    // Cohere-ASR model-specific pipelines
    subsampler_conv0_bf16: ComputePipeline,
    subsampler_dw_conv2d_bf16: ComputePipeline,
    subsampler_pw_conv2d_silu_bf16: ComputePipeline,
    subsampler_flatten_bf16: ComputePipeline,
    conformer_glu_mask_bf16: ComputePipeline,
    conformer_dw_conv1d_silu_bf16: ComputePipeline,
    enc_qkv_split_norm_rope_bf16: ComputePipeline,
    encoder_flash_attn_bf16: ComputePipeline,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    encoder_flash_attn_nax_d64: Option<ComputePipeline>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    encoder_flash_attn_nax_d96: Option<ComputePipeline>,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    encoder_flash_attn_nax_d128: Option<ComputePipeline>,
    #[cfg(feature = "cuda")]
    encoder_flash_attn_fa2_bf16: ComputePipeline,
    dec_qkv_split_norm_rope_kv_bf16: ComputePipeline,
    dec_qkv_split_norm_rope_kv_devpos_bf16: ComputePipeline,
    decoder_causal_gqa_batched_devpos_bf16: ComputePipeline,
    ctc_head_tiled_f32: ComputePipeline,
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    ctc_head_nax_f32: Option<ComputePipeline>,
    boundary_enc_proj_f32: ComputePipeline,
    boundary_projector_preproj_f32: ComputePipeline,
    masked_groupnorm1_f32: ComputePipeline,
    boundary_dilated_conv_gelu_v4_f32: ComputePipeline,
    boundary_pw_conv_v4_f32: ComputePipeline,
}

impl std::fmt::Debug for CachedPipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedPipelines").finish_non_exhaustive()
    }
}

/// Thin handle holding the shared [`MetalContext`], pre-compiled [`SharedBf16Ops`], and all
/// pre-compiled Cohere Transcribe model pipelines.
#[derive(Debug, Clone)]
pub struct MetalOps {
    ctx: Arc<MetalContext>,
    shared: Arc<SharedBf16Ops>,
    psos: Arc<CachedPipelines>,
}

impl MetalOps {
    /// Creates [`MetalOps`] bound to `ctx`, pre-compiling and caching all pipelines once.
    ///
    /// # Errors
    /// Returns [`MetalError`] if shared or model pipelines cannot be initialized.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self, MetalError> {
        let shared = Arc::new(SharedBf16Ops::for_runtime(&ctx)?);
        let shared_ops = ctx.load_shared_ops_library()?;
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let use_nax = ctx.supports_nax();

        let psos = Arc::new(CachedPipelines {
            bias_add_rows_bf16: shared_ops.pipeline("bias_add_rows_bf16")?,
            infer_rms_norm_bf16: shared_ops.pipeline("infer_rms_norm_bf16")?,
            nope_kv_append_bf16: shared_ops.pipeline("nope_kv_append_bf16")?,
            infer_causal_gqa_attn_bf16: shared_ops.pipeline("infer_causal_gqa_attn_bf16")?,
            nope_gqa_attn_bf16: shared_ops.pipeline("nope_gqa_attn_bf16")?,
            infer_argmax_stage1_bf16: shared_ops.pipeline("infer_argmax_stage1_bf16")?,
            infer_argmax_stage2_f32: shared_ops.pipeline("infer_argmax_stage2_f32")?,
            infer_copy_bf16: shared_ops.pipeline("infer_copy_bf16")?,
            subsampler_conv0_bf16: ctx.pipeline("subsampler_conv0_bf16")?,
            subsampler_dw_conv2d_bf16: ctx.pipeline("subsampler_dw_conv2d_bf16")?,
            subsampler_pw_conv2d_silu_bf16: ctx.pipeline("subsampler_pw_conv2d_silu_bf16")?,
            subsampler_flatten_bf16: ctx.pipeline("subsampler_flatten_bf16")?,
            conformer_glu_mask_bf16: ctx.pipeline("conformer_glu_mask_bf16")?,
            conformer_dw_conv1d_silu_bf16: ctx.pipeline("conformer_dw_conv1d_silu_bf16")?,
            enc_qkv_split_norm_rope_bf16: ctx.pipeline("enc_qkv_split_norm_rope_bf16")?,
            encoder_flash_attn_bf16: ctx.pipeline("encoder_flash_attn_bf16")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            encoder_flash_attn_nax_d64: if use_nax {
                Some(ctx.pipeline("encoder_flash_attn_nax_d64_bf16")?)
            } else {
                None
            },
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            encoder_flash_attn_nax_d96: if use_nax {
                Some(ctx.pipeline("encoder_flash_attn_nax_d96_bf16")?)
            } else {
                None
            },
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            encoder_flash_attn_nax_d128: if use_nax {
                Some(ctx.pipeline("encoder_flash_attn_nax_d128_bf16")?)
            } else {
                None
            },
            #[cfg(feature = "cuda")]
            encoder_flash_attn_fa2_bf16: ctx.pipeline("encoder_flash_attn_fa2_bf16")?,
            dec_qkv_split_norm_rope_kv_bf16: ctx.pipeline("dec_qkv_split_norm_rope_kv_bf16")?,
            dec_qkv_split_norm_rope_kv_devpos_bf16: ctx
                .pipeline("dec_qkv_split_norm_rope_kv_devpos_bf16")?,
            decoder_causal_gqa_batched_devpos_bf16: ctx
                .pipeline("decoder_causal_gqa_batched_devpos_bf16")?,
            ctc_head_tiled_f32: ctx.pipeline("ctc_head_tiled_f32")?,
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            ctc_head_nax_f32: if use_nax {
                Some(ctx.pipeline("ctc_head_nax_f32")?)
            } else {
                None
            },
            boundary_enc_proj_f32: ctx.pipeline("boundary_enc_proj_f32")?,
            boundary_projector_preproj_f32: ctx.pipeline("boundary_projector_preproj_f32")?,
            masked_groupnorm1_f32: ctx.pipeline("masked_groupnorm1_f32")?,
            boundary_dilated_conv_gelu_v4_f32: ctx.pipeline("boundary_dilated_conv_gelu_v4_f32")?,
            boundary_pw_conv_v4_f32: ctx.pipeline("boundary_pw_conv_v4_f32")?,
        });

        Ok(Self { ctx, shared, psos })
    }

    /// Returns the underlying [`MetalContext`].
    #[must_use]
    pub fn ctx(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Dispatches `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` via shared [`SharedBf16Ops`]
    /// (automatically picking GEMV/QMV for `M == 1`, register-tiled small-M GEMV/QMV for
    /// `2 <= M <= 4`, Metal 4 NAX GEMM/QMM on M5+, and Tensor Core GEMM/QMM on CUDA SM80+).
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds validation error.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &WeightMatrix,
        bias: Option<&MetalBuffer>,
        y_buf: &MetalBuffer,
        y_off: usize,
        m_dim: usize,
    ) -> Result<(), MetalError> {
        let n_dim = w.out_dim();
        let k_dim = w.in_dim();
        let x_slice = BufferSlice::from_offset(x_buf, x_off)?;
        let y_slice = BufferSlice::from_offset(y_buf, y_off)?;

        match w {
            WeightMatrix::Bf16 { weights, .. } => {
                self.shared.linear_bf16(
                    batch,
                    x_slice,
                    weights,
                    bias,
                    y_slice,
                    m_dim,
                    k_dim,
                    n_dim,
                    m_dim >= 5 && k_dim.is_multiple_of(32),
                )?;
            }
            WeightMatrix::Q8 {
                weights,
                scales,
                zeros,
                ..
            } => {
                self.shared.linear_affine_quantized(
                    batch, x_slice, weights, scales, zeros, bias, y_slice, m_dim, k_dim, n_dim, 64,
                    8,
                )?;
            }
            WeightMatrix::Q4 {
                weights,
                scales,
                zeros,
                ..
            } => {
                self.shared.linear_affine_quantized(
                    batch, x_slice, weights, scales, zeros, bias, y_slice, m_dim, k_dim, n_dim, 64,
                    4,
                )?;
            }
        }
        Ok(())
    }

    /// Adds `bias[n_dim]` to every row of `y[m_dim, n_dim]` via shared `tensa-ops`
    /// `bias_add_rows_bf16`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    pub fn add_bias_rows(
        &self,
        batch: &CommandBatch,
        y_buf: &MetalBuffer,
        y_off: usize,
        bias: &MetalBuffer,
        m_dim: usize,
        n_dim: usize,
    ) -> Result<(), MetalError> {
        if m_dim == 0 || n_dim == 0 {
            return Ok(());
        }
        batch.set_pipeline(&self.psos.bias_add_rows_bf16);
        batch.set_buffer(0, y_buf, y_off);
        batch.set_buffer(1, bias, 0);
        batch.set_bytes(2, &(m_dim as u32));
        batch.set_bytes(3, &(n_dim as u32));
        batch.dispatch_threads((n_dim, m_dim, 1), (16.min(n_dim), 16.min(m_dim), 1));
        Ok(())
    }

    /// Per-row RMSNorm in BF16.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds error.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        weight: &MetalBuffer,
        y_buf: &MetalBuffer,
        y_off: usize,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let x = BufferSlice::from_offset(x_buf, x_off)?;
        let y = BufferSlice::from_offset(y_buf, y_off)?;
        self.shared
            .rmsnorm_bf16(batch, x, weight, y, rows, d_dim, eps)?;
        Ok(())
    }

    /// Fused scaled residual add + RMSNorm:
    /// `res_out = a + scale * b` and `norm_out = weight * rmsnorm(res_out, eps)`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds error.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm(
        &self,
        batch: &CommandBatch,
        a_buf: &MetalBuffer,
        a_off: usize,
        b_buf: &MetalBuffer,
        b_off: usize,
        weight: &MetalBuffer,
        res_buf: &MetalBuffer,
        res_off: usize,
        norm_buf: &MetalBuffer,
        norm_off: usize,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let a = BufferSlice::from_offset(a_buf, a_off)?;
        let b = BufferSlice::from_offset(b_buf, b_off)?;
        let res = BufferSlice::from_offset(res_buf, res_off)?;
        let norm = BufferSlice::from_offset(norm_buf, norm_off)?;
        self.shared
            .add_rmsnorm_bf16(batch, a, b, weight, res, norm, scale, rows, d_dim, eps)?;
        Ok(())
    }

    /// Elementwise SwiGLU (`silu(gate) * up`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds error.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(
        &self,
        batch: &CommandBatch,
        gate_buf: &MetalBuffer,
        gate_off: usize,
        up_buf: &MetalBuffer,
        up_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        count: usize,
    ) -> Result<(), MetalError> {
        let gate = BufferSlice::from_offset(gate_buf, gate_off)?;
        let up = BufferSlice::from_offset(up_buf, up_off)?;
        let out = BufferSlice::from_offset(out_buf, out_off)?;
        self.shared.swiglu_bf16(batch, gate, up, out, count)?;
        Ok(())
    }

    /// Fused split SwiGLU from concatenated `[rows, 2 * inter]` Gate+Up output.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds error.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_split(
        &self,
        batch: &CommandBatch,
        gate_up_buf: &MetalBuffer,
        gate_up_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        rows: usize,
        inter: usize,
    ) -> Result<(), MetalError> {
        let gu = BufferSlice::from_offset(gate_up_buf, gate_up_off)?;
        let out = BufferSlice::from_offset(out_buf, out_off)?;
        self.shared.swiglu_split_bf16(batch, gu, out, rows, inter)?;
        Ok(())
    }

    /// Scaled residual add (`dst = a + scale * b`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds error.
    #[allow(clippy::too_many_arguments)]
    pub fn add_scaled(
        &self,
        batch: &CommandBatch,
        a_buf: &MetalBuffer,
        a_off: usize,
        b_buf: &MetalBuffer,
        b_off: usize,
        dst_buf: &MetalBuffer,
        dst_off: usize,
        scale: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        let a = BufferSlice::from_offset(a_buf, a_off)?;
        let b = BufferSlice::from_offset(b_buf, b_off)?;
        let dst = BufferSlice::from_offset(dst_buf, dst_off)?;
        self.shared
            .add_scaled_bf16(batch, a, b, dst, scale, count)?;
        Ok(())
    }

    /// Converts FP32 buffer to BF16.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds error.
    pub fn f32_to_bf16(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        dst: &MetalBuffer,
        dst_off: usize,
        count: usize,
    ) -> Result<(), MetalError> {
        let dst_s = BufferSlice::from_offset(dst, dst_off)?;
        self.shared
            .f32_to_bf16(batch, src.as_slice(), dst_s, count)?;
        Ok(())
    }

    // ---- Conformer Subsampler & Block Kernels ----

    /// Layer 0 of 8x subsampler (`Conv2d(1 -> C, k=3, s=2, p=1) + SiLU + mask`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_conv0(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_in: usize,
        f_in: usize,
        c_out: usize,
        t_out: usize,
        f_out: usize,
        valid_t_out: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.subsampler_conv0_bf16);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_in as u32));
        batch.set_bytes(5, &(f_in as u32));
        batch.set_bytes(6, &(c_out as u32));
        batch.set_bytes(7, &(t_out as u32));
        batch.set_bytes(8, &(f_out as u32));
        batch.set_bytes(9, &(valid_t_out as u32));
        batch.dispatch_threads(
            (f_out, t_out, c_out),
            (8.min(f_out), 8.min(t_out), 4.min(c_out)),
        );
        Ok(())
    }

    /// Depthwise 2D Conv for subsampler layers 2 and 5 (`k=3, s=2, p=1` + mask).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_dw_conv2d(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        channels: usize,
        t_in: usize,
        f_in: usize,
        t_out: usize,
        f_out: usize,
        valid_t_out: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.subsampler_dw_conv2d_bf16);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(channels as u32));
        batch.set_bytes(5, &(t_in as u32));
        batch.set_bytes(6, &(f_in as u32));
        batch.set_bytes(7, &(t_out as u32));
        batch.set_bytes(8, &(f_out as u32));
        batch.set_bytes(9, &(valid_t_out as u32));
        batch.dispatch_threads(
            (f_out, t_out, channels),
            (8.min(f_out), 8.min(t_out), 4.min(channels)),
        );
        Ok(())
    }

    /// Pointwise 1x1 2D Conv + SiLU + mask for subsampler layers 3 and 6.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_pw_conv2d_silu(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        channels: usize,
        t_dim: usize,
        f_dim: usize,
        valid_t: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.subsampler_pw_conv2d_silu_bf16);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(channels as u32));
        batch.set_bytes(5, &(t_dim as u32));
        batch.set_bytes(6, &(f_dim as u32));
        batch.set_bytes(7, &(valid_t as u32));
        batch.dispatch_threads(
            (f_dim, t_dim, channels),
            (8.min(f_dim), 8.min(t_dim), 4.min(channels)),
        );
        Ok(())
    }

    /// Transposes `[C, T, F]` -> `[T, C * F]`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn subsampler_flatten(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        channels: usize,
        t_dim: usize,
        f_dim: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.subsampler_flatten_bf16);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, out_buf, out_off);
        batch.set_bytes(2, &(channels as u32));
        batch.set_bytes(3, &(t_dim as u32));
        batch.set_bytes(4, &(f_dim as u32));
        batch.dispatch_threads(
            (f_dim, channels, t_dim),
            (8.min(f_dim), 8.min(channels), 4.min(t_dim)),
        );
        Ok(())
    }

    /// Conformer GLU + frame padding mask (`[T, 2C]` -> `[T, C]`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn conformer_glu_mask(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_dim: usize,
        c_dim: usize,
        valid_t: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.conformer_glu_mask_bf16);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, out_buf, out_off);
        batch.set_bytes(2, &(t_dim as u32));
        batch.set_bytes(3, &(c_dim as u32));
        batch.set_bytes(4, &(valid_t as u32));
        batch.dispatch_threads((c_dim, t_dim, 1), (16.min(c_dim), 16.min(t_dim), 1));
        Ok(())
    }

    /// Conformer depthwise Conv1d (with pre-folded BatchNorm) + SiLU.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn conformer_dw_conv1d_silu(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_dim: usize,
        c_dim: usize,
        kernel_size: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.conformer_dw_conv1d_silu_bf16);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_dim as u32));
        batch.set_bytes(5, &(c_dim as u32));
        batch.set_bytes(6, &(kernel_size as u32));
        batch.dispatch_threads((c_dim, t_dim, 1), (16.min(c_dim), 16.min(t_dim), 1));
        Ok(())
    }

    /// Fused Encoder QKV split + per-head QK-Norm + half-split RoPE.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn enc_qkv_split_norm_rope(
        &self,
        batch: &CommandBatch,
        qkv_buf: &MetalBuffer,
        qkv_off: usize,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_buf: &MetalBuffer,
        k_off: usize,
        v_buf: &MetalBuffer,
        v_off: usize,
        t_dim: usize,
        num_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.enc_qkv_split_norm_rope_bf16);
        batch.set_buffer(0, qkv_buf, qkv_off);
        batch.set_buffer(1, q_norm_w, 0);
        batch.set_buffer(2, k_norm_w, 0);
        batch.set_buffer(3, q_buf, q_off);
        batch.set_buffer(4, k_buf, k_off);
        batch.set_buffer(5, v_buf, v_off);
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.set_bytes(8, &rope_theta);
        batch.set_bytes(9, &eps);
        batch.dispatch_threadgroups((3 * num_heads, t_dim, 1), (32, 1, 1));
        Ok(())
    }

    /// Bidirectional online-softmax FlashAttention for FastConformer Encoder.
    /// Automatically selects tiled Metal 4 NAX FlashAttention-2 (`D in {64, 96, 128}`) on M5+,
    /// SM80 BF16 Tensor Core FlashAttention-2 on CUDA (`D % 16 == 0 && D <= 128`), and falls
    /// back to portable warp-per-query FlashAttention otherwise.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn encoder_flash_attn(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_buf: &MetalBuffer,
        k_off: usize,
        v_buf: &MetalBuffer,
        v_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_dim: usize,
        valid_t: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if t_dim >= 32 {
            let nax_pso = match head_dim {
                64 => self.psos.encoder_flash_attn_nax_d64.as_ref(),
                96 => self.psos.encoder_flash_attn_nax_d96.as_ref(),
                128 => self.psos.encoder_flash_attn_nax_d128.as_ref(),
                _ => None,
            };
            if let Some(pso) = nax_pso {
                batch.set_pipeline(pso);
                batch.set_buffer(0, q_buf, q_off);
                batch.set_buffer(1, k_buf, k_off);
                batch.set_buffer(2, v_buf, v_off);
                batch.set_buffer(3, out_buf, out_off);
                batch.set_bytes(4, &(t_dim as u32));
                batch.set_bytes(5, &(valid_t as u32));
                batch.set_bytes(6, &(num_heads as u32));
                batch.dispatch_threadgroups((num_heads, t_dim.div_ceil(32), 1), (128, 1, 1));
                return Ok(());
            }
        }

        #[cfg(feature = "cuda")]
        if t_dim >= 32 && head_dim <= 128 && head_dim.is_multiple_of(16) {
            batch.set_pipeline(&self.psos.encoder_flash_attn_fa2_bf16);
            batch.set_buffer(0, q_buf, q_off);
            batch.set_buffer(1, k_buf, k_off);
            batch.set_buffer(2, v_buf, v_off);
            batch.set_buffer(3, out_buf, out_off);
            batch.set_bytes(4, &(t_dim as u32));
            batch.set_bytes(5, &(valid_t as u32));
            batch.set_bytes(6, &(num_heads as u32));
            batch.set_bytes(7, &(head_dim as u32));
            batch.dispatch_threadgroups((num_heads, t_dim.div_ceil(64), 1), (128, 1, 1));
            return Ok(());
        }

        batch.set_pipeline(&self.psos.encoder_flash_attn_bf16);
        batch.set_buffer(0, q_buf, q_off);
        batch.set_buffer(1, k_buf, k_off);
        batch.set_buffer(2, v_buf, v_off);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_dim as u32));
        batch.set_bytes(5, &(valid_t as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.dispatch_threadgroups((num_heads, t_dim, 1), (32, 1, 1));
        Ok(())
    }

    // ---- Decoder Kernels ----

    /// Token embedding lookup (`[T]` u32 -> `[T, D]` bf16).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup(
        &self,
        batch: &CommandBatch,
        ids: &MetalBuffer,
        table: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        seq_len: usize,
        hidden_size: usize,
    ) -> Result<(), MetalError> {
        let out_slice = BufferSlice::from_offset(out_buf, out_off)?;
        let vocab_size = if hidden_size == 0 {
            0
        } else {
            table.byte_len() / (hidden_size * 2)
        };
        self.shared.embed_lookup_bf16(
            batch,
            ids.as_slice(),
            table,
            out_slice,
            seq_len,
            hidden_size,
            vocab_size,
            1.0,
        )?;
        Ok(())
    }

    /// Per-head RMSNorm without RoPE (for Cross-Attention Q and K) via shared `tensa-ops`
    /// `infer_rms_norm_bf16`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_only(
        &self,
        batch: &CommandBatch,
        buf: &MetalBuffer,
        off: usize,
        norm_w: &MetalBuffer,
        t_dim: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let rows = t_dim * num_heads;
        if rows == 0 || head_dim == 0 {
            return Ok(());
        }
        let params = InferNormParams {
            m: rows as u32,
            d: head_dim as u32,
            eps,
        };
        batch.set_pipeline(&self.psos.infer_rms_norm_bf16);
        batch.set_buffer(0, buf, off);
        batch.set_buffer(1, norm_w, 0);
        batch.set_buffer(2, buf, off);
        batch.set_bytes(3, &params);
        batch.dispatch_threadgroups((rows, 1, 1), (32, 1, 1));
        Ok(())
    }

    /// Writes `K, V` into static KV cache at `pos_offset` via shared `tensa-ops`
    /// `nope_kv_append_bf16`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write(
        &self,
        batch: &CommandBatch,
        k_buf: &MetalBuffer,
        k_off: usize,
        v_buf: &MetalBuffer,
        v_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        seq_len: usize,
        kv_dim: usize,
        pos_offset: usize,
    ) -> Result<(), MetalError> {
        if seq_len == 0 || kv_dim == 0 {
            return Ok(());
        }
        let capacity = k_cache.byte_len() / (kv_dim * 2);
        let params = NopeKvAppendParams {
            num_tokens: seq_len as u32,
            n_kv_heads: 1,
            head_dim: kv_dim as u32,
            start_pos: pos_offset as u32,
            capacity: capacity as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        batch.set_pipeline(&self.psos.nope_kv_append_bf16);
        batch.set_buffer(0, k_buf, k_off);
        batch.set_buffer(1, v_buf, v_off);
        batch.set_buffer(2, k_cache, 0);
        batch.set_buffer(3, v_cache, 0);
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((kv_dim.div_ceil(64), seq_len, 1), (64, 1, 1));
        Ok(())
    }

    /// Fused Decoder QKV split + per-head QK-Norm + half-split RoPE + batched KV cache write.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn dec_qkv_split_norm_rope_kv(
        &self,
        batch: &CommandBatch,
        qkv_buf: &MetalBuffer,
        qkv_off: usize,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        batch_size: usize,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        pos_offset: usize,
        kv_cache_stride: usize,
        batch_slot_offset: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.dec_qkv_split_norm_rope_kv_bf16);
        batch.set_buffer(0, qkv_buf, qkv_off);
        batch.set_buffer(1, q_norm_w, 0);
        batch.set_buffer(2, k_norm_w, 0);
        batch.set_buffer(3, q_buf, q_off);
        batch.set_buffer(4, k_cache, 0);
        batch.set_buffer(5, v_cache, 0);
        batch.set_bytes(6, &(seq_len as u32));
        batch.set_bytes(7, &(num_q_heads as u32));
        batch.set_bytes(8, &(num_kv_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_bytes(10, &(pos_offset as u32));
        batch.set_bytes(11, &(kv_cache_stride as u32));
        batch.set_bytes(12, &(batch_slot_offset as u32));
        batch.set_bytes(13, &rope_theta);
        batch.set_bytes(14, &eps);
        batch.dispatch_threadgroups(
            (num_q_heads + 2 * num_kv_heads, batch_size * seq_len, 1),
            (32, 1, 1),
        );
        Ok(())
    }

    /// Graph-invariant fused Decoder QKV split + QK-Norm + RoPE + KV write reading `pos_offset`
    /// from device buffer `pos_offset_dev[0]` (zero scalar param updates across decode steps).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn dec_qkv_split_norm_rope_kv_devpos(
        &self,
        batch: &CommandBatch,
        qkv_buf: &MetalBuffer,
        qkv_off: usize,
        q_norm_w: &MetalBuffer,
        k_norm_w: &MetalBuffer,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        pos_offset_dev: &MetalBuffer,
        batch_size: usize,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_cache_stride: usize,
        batch_slot_offset: usize,
        rope_theta: f32,
        eps: f32,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.dec_qkv_split_norm_rope_kv_devpos_bf16);
        batch.set_buffer(0, qkv_buf, qkv_off);
        batch.set_buffer(1, q_norm_w, 0);
        batch.set_buffer(2, k_norm_w, 0);
        batch.set_buffer(3, q_buf, q_off);
        batch.set_buffer(4, k_cache, 0);
        batch.set_buffer(5, v_cache, 0);
        batch.set_bytes(6, &(seq_len as u32));
        batch.set_bytes(7, &(num_q_heads as u32));
        batch.set_bytes(8, &(num_kv_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_buffer(10, pos_offset_dev, 0);
        batch.set_bytes(11, &(kv_cache_stride as u32));
        batch.set_bytes(12, &(batch_slot_offset as u32));
        batch.set_bytes(13, &rope_theta);
        batch.set_bytes(14, &eps);
        batch.dispatch_threadgroups(
            (num_q_heads + 2 * num_kv_heads, batch_size * seq_len, 1),
            (32, 1, 1),
        );
        Ok(())
    }

    /// Causal GQA Self-Attention over static self-KV cache via shared `tensa-ops`
    /// `infer_causal_gqa_attn_bf16` (4-warp Split-KV FlashDecoding).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn decoder_causal_gqa(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_q: usize,
        pos_offset: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        self.decoder_causal_gqa_batched(
            batch,
            q_buf,
            q_off,
            k_cache,
            v_cache,
            out_buf,
            out_off,
            1,
            t_q,
            pos_offset,
            0,
            0,
            num_q_heads,
            num_kv_heads,
            head_dim,
        )
    }

    /// 4-warp Split-KV Batched Causal GQA Self-Attention supporting both `B = 1` and `B = 2`
    /// via shared `tensa-ops` `infer_causal_gqa_attn_bf16` (or `nope_gqa_attn_bf16` fallback).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn decoder_causal_gqa_batched(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        batch_size: usize,
        t_q: usize,
        pos_offset: usize,
        kv_cache_stride: usize,
        batch_slot_offset: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        if batch_size == 0 || t_q == 0 || num_q_heads == 0 {
            return Ok(());
        }
        let scale = (head_dim as f32).sqrt().recip();
        let q_batch_bytes = t_q * num_q_heads * head_dim * 2;
        let kv_slot_bytes = kv_cache_stride * num_kv_heads * head_dim * 2;
        let use_infer_4warp = head_dim <= 128 && head_dim.is_multiple_of(4);

        for b in 0..batch_size {
            let qb_off = q_off + b * q_batch_bytes;
            let ob_off = out_off + b * q_batch_bytes;
            let kv_off = (b + batch_slot_offset) * kv_slot_bytes;
            if use_infer_4warp {
                let params = InferCausalAttnParams {
                    m: t_q as u32,
                    start_pos: pos_offset as u32,
                    n_heads: num_q_heads as u32,
                    n_kv: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    scale,
                };
                batch.set_pipeline(&self.psos.infer_causal_gqa_attn_bf16);
                batch.set_buffer(0, q_buf, qb_off);
                batch.set_buffer(1, k_cache, kv_off);
                batch.set_buffer(2, v_cache, kv_off);
                batch.set_buffer(3, out_buf, ob_off);
                batch.set_bytes(4, &params);
                batch.dispatch_threadgroups((num_q_heads, t_q, 1), (128, 1, 1));
            } else {
                let kv_len = pos_offset + t_q;
                let gqa = num_q_heads / num_kv_heads;
                let params = NopeAttnParams {
                    q_len: t_q as u32,
                    kv_len: kv_len as u32,
                    start_pos: pos_offset as u32,
                    n_heads: num_q_heads as u32,
                    n_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    num_splits: 1,
                    group_size: 0,
                    scale,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                };
                batch.set_pipeline(&self.psos.nope_gqa_attn_bf16);
                batch.set_buffer(0, q_buf, qb_off);
                batch.set_buffer(1, k_cache, kv_off);
                batch.set_buffer(2, v_cache, kv_off);
                batch.set_buffer(3, out_buf, ob_off);
                batch.set_bytes(4, &params);
                batch.dispatch_threadgroups((num_kv_heads * gqa.div_ceil(16), t_q, 1), (128, 1, 1));
            }
        }
        Ok(())
    }

    /// Graph-invariant 4-warp Split-KV Batched Causal GQA Self-Attention reading `pos_offset` from
    /// device buffer `pos_offset_dev[0]` (zero scalar param updates across decode steps).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn decoder_causal_gqa_batched_devpos(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        pos_offset_dev: &MetalBuffer,
        batch_size: usize,
        t_q: usize,
        kv_cache_stride: usize,
        batch_slot_offset: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.decoder_causal_gqa_batched_devpos_bf16);
        batch.set_buffer(0, q_buf, q_off);
        batch.set_buffer(1, k_cache, 0);
        batch.set_buffer(2, v_cache, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_q as u32));
        batch.set_buffer(5, pos_offset_dev, 0);
        batch.set_bytes(6, &(kv_cache_stride as u32));
        batch.set_bytes(7, &(batch_slot_offset as u32));
        batch.set_bytes(8, &(num_q_heads as u32));
        batch.set_bytes(9, &(num_kv_heads as u32));
        batch.set_bytes(10, &(head_dim as u32));
        batch.dispatch_threadgroups((num_q_heads, batch_size * t_q, 1), (128, 1, 1));
        Ok(())
    }

    /// Cross-Attention over static Encoder KV cache via shared `tensa-ops`
    /// `infer_causal_gqa_attn_bf16` (4-warp Split-KV for `t_q == 1`) and `nope_gqa_attn_bf16`
    /// (`start_pos = valid_enc` non-causal full-KV for `t_q > 1`).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn decoder_cross_attn(
        &self,
        batch: &CommandBatch,
        q_buf: &MetalBuffer,
        q_off: usize,
        k_enc: &MetalBuffer,
        v_enc: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_q: usize,
        valid_enc: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        if t_q == 0 || num_heads == 0 {
            return Ok(());
        }
        let scale = (head_dim as f32).sqrt().recip();
        if t_q == 1 && valid_enc > 0 && head_dim <= 128 && head_dim.is_multiple_of(4) {
            let params = InferCausalAttnParams {
                m: 1,
                start_pos: (valid_enc - 1) as u32,
                n_heads: num_heads as u32,
                n_kv: num_heads as u32,
                head_dim: head_dim as u32,
                scale,
            };
            batch.set_pipeline(&self.psos.infer_causal_gqa_attn_bf16);
            batch.set_buffer(0, q_buf, q_off);
            batch.set_buffer(1, k_enc, 0);
            batch.set_buffer(2, v_enc, 0);
            batch.set_buffer(3, out_buf, out_off);
            batch.set_bytes(4, &params);
            batch.dispatch_threadgroups((num_heads, 1, 1), (128, 1, 1));
        } else {
            let params = NopeAttnParams {
                q_len: t_q as u32,
                kv_len: valid_enc as u32,
                start_pos: valid_enc as u32,
                n_heads: num_heads as u32,
                n_kv_heads: num_heads as u32,
                head_dim: head_dim as u32,
                num_splits: 1,
                group_size: 0,
                scale,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            batch.set_pipeline(&self.psos.nope_gqa_attn_bf16);
            batch.set_buffer(0, q_buf, q_off);
            batch.set_buffer(1, k_enc, 0);
            batch.set_buffer(2, v_enc, 0);
            batch.set_buffer(3, out_buf, out_off);
            batch.set_bytes(4, &params);
            batch.dispatch_threadgroups((num_heads, t_q, 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Two-pass GPU argmax writing a single `u32` token ID into `out_id` via shared `tensa-ops`
    /// `infer_argmax_stage1_bf16` + `infer_argmax_stage2_f32`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_bf16(
        &self,
        batch: &CommandBatch,
        logits: &MetalBuffer,
        logits_off: usize,
        block_vals: &MetalBuffer,
        block_idxs: &MetalBuffer,
        out_id: &MetalBuffer,
        vocab_size: usize,
    ) -> Result<(), MetalError> {
        self.argmax_batched_bf16(
            batch, logits, logits_off, block_vals, block_idxs, out_id, 1, vocab_size,
        )
    }

    /// Batched two-pass GPU argmax over `[B, vocab_size]` writing `B` `u32` token IDs into
    /// `out_id` via shared `tensa-ops` `infer_argmax_stage1_bf16` + `infer_argmax_stage2_f32`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_batched_bf16(
        &self,
        batch: &CommandBatch,
        logits: &MetalBuffer,
        logits_off: usize,
        block_vals: &MetalBuffer,
        block_idxs: &MetalBuffer,
        out_id: &MetalBuffer,
        batch_size: usize,
        vocab_size: usize,
    ) -> Result<(), MetalError> {
        if batch_size == 0 || vocab_size == 0 {
            return Ok(());
        }
        let params = InferArgmaxParams {
            m: batch_size as u32,
            n: vocab_size as u32,
            num_blocks: 64,
        };
        batch.set_pipeline(&self.psos.infer_argmax_stage1_bf16);
        batch.set_buffer(0, logits, logits_off);
        batch.set_buffer(1, block_vals, 0);
        batch.set_buffer(2, block_idxs, 0);
        batch.set_bytes(3, &params);
        batch.dispatch_threadgroups((64, batch_size, 1), (256, 1, 1));

        batch.set_pipeline(&self.psos.infer_argmax_stage2_f32);
        batch.set_buffer(0, block_vals, 0);
        batch.set_buffer(1, block_idxs, 0);
        batch.set_buffer(2, out_id, 0);
        batch.set_bytes(3, &params);
        batch.dispatch_threadgroups((1, batch_size, 1), (256, 1, 1));
        Ok(())
    }

    /// Gathers the last row of each sequence `[B, seq_len, d_dim]` -> `[B, d_dim]` via shared
    /// `tensa-ops` `infer_copy_bf16`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_last_rows(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        dst_off: usize,
        batch_size: usize,
        seq_len: usize,
        d_dim: usize,
    ) -> Result<(), MetalError> {
        if batch_size == 0 || seq_len == 0 || d_dim == 0 {
            return Ok(());
        }
        let row_bytes = d_dim * 2;
        let count_u = d_dim as u32;
        batch.set_pipeline(&self.psos.infer_copy_bf16);
        for b in 0..batch_size {
            let s_off = src_off + (b * seq_len + (seq_len - 1)) * row_bytes;
            let d_off = dst_off + b * row_bytes;
            batch.set_buffer(0, src, s_off);
            batch.set_buffer(1, dst, d_off);
            batch.set_bytes(2, &count_u);
            batch.dispatch_threads((d_dim, 1, 1), (256.min(d_dim), 1, 1));
        }
        Ok(())
    }

    /// Converts BF16 logits slice to FP32 for stochastic sampling.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    pub fn logits_bf16_to_f32(
        &self,
        batch: &CommandBatch,
        src: &MetalBuffer,
        src_off: usize,
        dst: &MetalBuffer,
        count: usize,
    ) -> Result<(), MetalError> {
        let src_slice = BufferSlice::from_offset(src, src_off)?;
        self.shared
            .bf16_to_f32(batch, src_slice, dst.as_slice(), count)?;
        Ok(())
    }

    // ---- FP32 Alignment Head Kernels ----

    /// CTC word timestamp head (`[T_enc, D_enc]` bf16 -> `[T_enc, V_ctc]` exact FP32).
    /// Automatically dispatches Metal 4 NAX on M5+, SM80 Tensor Core on CUDA, and tiled
    /// `simdgroup_float8x8` on Metal 3.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn ctc_head(
        &self,
        batch: &CommandBatch,
        h_buf: &MetalBuffer,
        h_off: usize,
        w: &MetalBuffer,
        bias: &MetalBuffer,
        out_f32: &MetalBuffer,
        t_enc: usize,
        d_enc: usize,
        vocab: usize,
    ) -> Result<(), MetalError> {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        if let Some(nax) = &self.psos.ctc_head_nax_f32 {
            batch.set_pipeline(nax);
            batch.set_buffer(0, h_buf, h_off);
            batch.set_buffer(1, w, 0);
            batch.set_buffer(2, bias, 0);
            batch.set_buffer(3, out_f32, 0);
            batch.set_bytes(4, &(t_enc as u32));
            batch.set_bytes(5, &(d_enc as u32));
            batch.set_bytes(6, &(vocab as u32));
            batch.dispatch_threadgroups((vocab.div_ceil(64), t_enc.div_ceil(32), 1), (128, 1, 1));
            return Ok(());
        }

        if t_enc == 0 || vocab == 0 {
            return Ok(());
        }

        batch.set_pipeline(&self.psos.ctc_head_tiled_f32);
        batch.set_buffer(0, h_buf, h_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, bias, 0);
        batch.set_buffer(3, out_f32, 0);
        batch.set_bytes(4, &(t_enc as u32));
        batch.set_bytes(5, &(d_enc as u32));
        batch.set_bytes(6, &(vocab as u32));
        #[cfg(feature = "cuda")]
        let bn = 64usize;
        #[cfg(not(feature = "cuda"))]
        let bn = 32usize;
        batch.dispatch_threadgroups((vocab.div_ceil(bn), t_enc.div_ceil(32), 1), (128, 1, 1));
        Ok(())
    }

    /// Precomputes `enc_proj[t_enc, c_align]` ONCE per encoder frame (8x less work than per-mel).
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn boundary_enc_proj(
        &self,
        batch: &CommandBatch,
        h18_buf: &MetalBuffer,
        h18_off: usize,
        enc_w: &MetalBuffer,
        enc_b: &MetalBuffer,
        enc_proj_buf: &MetalBuffer,
        enc_proj_off: usize,
        t_enc: usize,
        d_enc: usize,
        c_align: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.boundary_enc_proj_f32);
        batch.set_buffer(0, h18_buf, h18_off);
        batch.set_buffer(1, enc_w, 0);
        batch.set_buffer(2, enc_b, 0);
        batch.set_buffer(3, enc_proj_buf, enc_proj_off);
        batch.set_bytes(4, &(t_enc as u32));
        batch.set_bytes(5, &(d_enc as u32));
        batch.set_bytes(6, &(c_align as u32));
        batch.dispatch_threadgroups((c_align, t_enc, 1), (32, 1, 1));
        Ok(())
    }

    /// Vectorized boundary projector consuming precomputed `enc_proj` + transposed `mel_w_t`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn boundary_projector_preproj(
        &self,
        batch: &CommandBatch,
        enc_proj_buf: &MetalBuffer,
        enc_proj_off: usize,
        sub: &MetalBuffer,
        mel_f32: &MetalBuffer,
        mel_w_t: &MetalBuffer,
        mel_b: &MetalBuffer,
        out_f32: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        t_enc: usize,
        num_mel: usize,
        c_align: usize,
        sub_factor: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.boundary_projector_preproj_f32);
        batch.set_buffer(0, enc_proj_buf, enc_proj_off);
        batch.set_buffer(1, sub, 0);
        batch.set_buffer(2, mel_f32, 0);
        batch.set_buffer(3, mel_w_t, 0);
        batch.set_buffer(4, mel_b, 0);
        batch.set_buffer(5, out_f32, out_off);
        batch.set_bytes(6, &(t_mel as u32));
        batch.set_bytes(7, &(t_enc as u32));
        batch.set_bytes(8, &(num_mel as u32));
        batch.set_bytes(9, &(c_align as u32));
        batch.set_bytes(10, &(sub_factor as u32));
        batch.dispatch_threads((c_align, t_mel, 1), (16.min(c_align), 16.min(t_mel), 1));
        Ok(())
    }

    /// Masked GroupNorm(1) over `[0..valid_t) x C` in FP32.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn masked_groupnorm1(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        b: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        valid_t: usize,
        c_dim: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.masked_groupnorm1_f32);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_mel as u32));
        batch.set_bytes(5, &(valid_t as u32));
        batch.set_bytes(6, &(c_dim as u32));
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Vectorized dilated Conv1d (`k=5`, `dilation=d`) + exact GELU using transposed `w_t[C, 5,
    /// C]`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn boundary_dilated_conv_gelu_v4(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w_t: &MetalBuffer,
        b: &MetalBuffer,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        c_dim: usize,
        dilation: usize,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.boundary_dilated_conv_gelu_v4_f32);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w_t, 0);
        batch.set_buffer(2, b, 0);
        batch.set_buffer(3, out_buf, out_off);
        batch.set_bytes(4, &(t_mel as u32));
        batch.set_bytes(5, &(c_dim as u32));
        batch.set_bytes(6, &(dilation as u32));
        batch.dispatch_threads((c_dim, t_mel, 1), (16.min(c_dim), 16.min(t_mel), 1));
        Ok(())
    }

    /// Pointwise 1x1 Conv1d with optional residual add and optional `valid_t` masking in FP32.
    ///
    /// # Errors
    /// Returns [`MetalError`] on dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn boundary_pw_conv(
        &self,
        batch: &CommandBatch,
        x_buf: &MetalBuffer,
        x_off: usize,
        w: &MetalBuffer,
        b: &MetalBuffer,
        res_buf: &MetalBuffer,
        res_off: usize,
        out_buf: &MetalBuffer,
        out_off: usize,
        t_mel: usize,
        valid_t: usize,
        c_in: usize,
        c_out: usize,
        add_residual: bool,
        apply_mask: bool,
    ) -> Result<(), MetalError> {
        batch.set_pipeline(&self.psos.boundary_pw_conv_v4_f32);
        batch.set_buffer(0, x_buf, x_off);
        batch.set_buffer(1, w, 0);
        batch.set_buffer(2, b, 0);
        batch.set_buffer(3, res_buf, res_off);
        batch.set_buffer(4, out_buf, out_off);
        batch.set_bytes(5, &(t_mel as u32));
        batch.set_bytes(6, &(valid_t as u32));
        batch.set_bytes(7, &(c_in as u32));
        batch.set_bytes(8, &(c_out as u32));
        batch.set_bytes(9, &u32::from(add_residual));
        batch.set_bytes(10, &u32::from(apply_mask));
        batch.dispatch_threads((c_out, t_mel, 1), (16.min(c_out), 16.min(t_mel), 1));
        Ok(())
    }
}

//! Safe, bounds-validated FP32 dense, 8-bit affine quantized, normalization, activation,
//! elementwise, `RoPE`, and attention Metal compute dispatchers (`MetalOps`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    reason = "Metal shader `uint` dimensions and tensor axes"
)]

use tensa_ops::{SharedBf16Ops, SharedF32Ops};

use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext},
    loader::{AnyLinearF32, LinearWeightF32, QuantizedLinearF32},
};

/// Unary FP32 activation selector matching `unary_act_f32` in `dense_ops.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum UnaryAct {
    /// Exact error-function GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluExact = 0,
    /// GPT-2 tanh-approximate GELU.
    GeluApprox = 1,
    /// `SiLU` / Swish: `x * sigmoid(x)`.
    Silu = 2,
    /// Mish: `x * tanh(softplus(x))`.
    Mish = 3,
    /// `ReLU`: `max(x, 0)`.
    Relu = 4,
    /// Logistic sigmoid.
    Sigmoid = 5,
    /// Hyperbolic tangent.
    Tanh = 6,
    /// Vocos `safe_log`: `ln(max(x, 1e-5))`.
    SafeLog = 7,
}

/// Gated split activation selector matching `gated_split_f32` in `dense_ops.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GatedSplitMode {
    /// `a * sigmoid(b)`.
    GluSigmoid = 0,
    /// `a * gelu_exact(b)`.
    GeGlu = 1,
    /// `tanh(a) * sigmoid(b)`.
    WaveNet = 2,
    /// `silu(a) * b`.
    SwiGlu = 3,
}

/// Binary elementwise FP32 operation matching `binary_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BinaryOp {
    /// `a + b`.
    Add = 0,
    /// `a - b`.
    Sub = 1,
    /// `a * b`.
    Mul = 2,
    /// `a + alpha * b`.
    AddScaled = 3,
}

/// Maximum `(batch * num_heads * l_q)` elements supported by preallocated FP32 LSE scratch for
/// shared `tensa-ops` `vbf16_mha_sdpa_fa2_d64_lse` (falls back to `nope_gqa_attn_bf16` above this).
const LSE_SCRATCH_ELEMS: usize = 262_144;

#[repr(C)]
#[derive(Clone, Copy)]
struct VisionActParams {
    count: u32,
    act_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioInferElemActParams {
    count: u32,
    mode: u32,
    alpha: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioElemParams {
    n: u32,
    param: f32,
    beta: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GeGluParams {
    rows: u32,
    half_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AddScaledParams {
    count: u32,
    alpha: f32,
    beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConcatChannelsParams {
    batch: u32,
    c1: u32,
    c2: u32,
    hw: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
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

#[repr(C)]
#[derive(Clone, Copy)]
struct MhaSdpaParams {
    batch: u32,
    num_heads: u32,
    q_len: u32,
    k_len: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NopeAttnParams {
    q_len: u32,
    kv_len: u32,
    start_pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    num_splits: u32,
    group_size: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Precompiled FP32 compute pipelines for TTS and general Transformer workloads.
pub struct MetalOps {
    shared: SharedF32Ops,
    shared_bf16: SharedBf16Ops,
    groupnorm1_f32: ComputePipeline,
    eval_batchnorm_f32: ComputePipeline,
    l2_norm_f32: ComputePipeline,
    unary_act_special_f32: ComputePipeline,
    vision_act_f32: ComputePipeline,
    audio_gelu_fwd_f32: ComputePipeline,
    audio_infer_elem_act_f32: ComputePipeline,
    vision_geglu_f32: ComputePipeline,
    gated_split_f32: ComputePipeline,
    clip_f32: ComputePipeline,
    add_scaled_f32: ComputePipeline,
    audio_axpby_f32: ComputePipeline,
    mul_f32: ComputePipeline,
    affine_scalar_f32: ComputePipeline,
    broadcast_col_f32: ComputePipeline,
    broadcast_row_mul_f32: ComputePipeline,
    adaln_modulate_f32: ComputePipeline,
    gated_residual_f32: ComputePipeline,
    embedding_gather_f32: ComputePipeline,
    concat_channels_f32: ComputePipeline,
    slice_last_dim_f32: ComputePipeline,
    repeat_2x_f32: ComputePipeline,
    transpose_2d_f32: ComputePipeline,
    cfm_cfg_euler_step_f32: ComputePipeline,
    argmax_f32: ComputePipeline,
    rope_traditional_f32: ComputePipeline,
    sdpa_causal_kv_f32: ComputePipeline,
    gpt_head_attn_weights_f32: ComputePipeline,
    sdpa_full_f32: ComputePipeline,
    mha_sdpa_fa2_f32: Option<ComputePipeline>,
    rel_key_attn_f32: ComputePipeline,
    rel_pos_attn_f32: ComputePipeline,
    rmsnorm_adaln_bf16: ComputePipeline,
    vbf16_concat_channels_nhwc: ComputePipeline,
    wavenet_act_bf16: ComputePipeline,
    wavenet_rs_add_bf16: ComputePipeline,
    im2col_1d_bf16: ComputePipeline,
    copy_bf16: ComputePipeline,
    split_qkv_rope_traditional_bf16: ComputePipeline,
    vbf16_mha_sdpa_fa2_d64_lse: Option<ComputePipeline>,
    nope_gqa_attn_bf16: ComputePipeline,
    lse_scratch: MetalBuffer,
    dummy_buf: MetalBuffer,
}

impl std::fmt::Debug for MetalOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalOps")
            .field("nax_enabled", &self.shared.f32_gemm_nax().is_some())
            .finish_non_exhaustive()
    }
}

impl MetalOps {
    /// Compiles and caches all FP32 compute pipelines from `ctx` and shared [`SharedF32Ops`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if any kernel is missing or pipeline compilation fails.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let shared = ctx.load_shared_f32_ops()?;
        let shared_bf16 = ctx.load_shared_bf16_ops()?;
        let shared_ops = ctx.load_shared_ops_library()?;
        Ok(Self {
            shared,
            shared_bf16,
            groupnorm1_f32: ctx.pipeline("groupnorm1_f32")?,
            eval_batchnorm_f32: ctx.pipeline("eval_batchnorm_f32")?,
            l2_norm_f32: ctx.pipeline("l2_norm_f32")?,
            unary_act_special_f32: ctx.pipeline("unary_act_special_f32")?,
            vision_act_f32: shared_ops.pipeline("vision_act_f32")?,
            audio_gelu_fwd_f32: shared_ops.pipeline("audio_gelu_fwd_f32")?,
            audio_infer_elem_act_f32: shared_ops.pipeline("audio_infer_elem_act_f32")?,
            vision_geglu_f32: shared_ops.pipeline("vision_geglu_f32")?,
            gated_split_f32: ctx.pipeline("gated_split_f32")?,
            clip_f32: ctx.pipeline("clip_f32")?,
            add_scaled_f32: shared_ops.pipeline("add_scaled_f32")?,
            audio_axpby_f32: shared_ops.pipeline("audio_axpby_f32")?,
            mul_f32: ctx.pipeline("mul_f32")?,
            affine_scalar_f32: ctx.pipeline("affine_scalar_f32")?,
            broadcast_col_f32: ctx.pipeline("broadcast_col_f32")?,
            broadcast_row_mul_f32: ctx.pipeline("broadcast_row_mul_f32")?,
            adaln_modulate_f32: ctx.pipeline("adaln_modulate_f32")?,
            gated_residual_f32: ctx.pipeline("gated_residual_f32")?,
            embedding_gather_f32: ctx.pipeline("embedding_gather_f32")?,
            concat_channels_f32: shared_ops.pipeline("concat_channels_f32")?,
            slice_last_dim_f32: ctx.pipeline("slice_last_dim_f32")?,
            repeat_2x_f32: ctx.pipeline("repeat_2x_f32")?,
            transpose_2d_f32: ctx.pipeline("transpose_2d_f32")?,
            cfm_cfg_euler_step_f32: ctx.pipeline("cfm_cfg_euler_step_f32")?,
            argmax_f32: ctx.pipeline("argmax_f32")?,
            rope_traditional_f32: ctx.pipeline("rope_traditional_f32")?,
            sdpa_causal_kv_f32: ctx.pipeline("sdpa_causal_kv_f32")?,
            gpt_head_attn_weights_f32: ctx.pipeline("gpt_head_attn_weights_f32")?,
            sdpa_full_f32: ctx.pipeline("sdpa_full_f32")?,
            mha_sdpa_fa2_f32: shared_ops.pipeline("mha_sdpa_fa2_f32").ok(),
            rel_key_attn_f32: ctx.pipeline("rel_key_attn_f32")?,
            rel_pos_attn_f32: ctx.pipeline("rel_pos_attn_f32")?,
            rmsnorm_adaln_bf16: ctx.pipeline("rmsnorm_adaln_bf16")?,
            vbf16_concat_channels_nhwc: shared_ops.pipeline("vbf16_concat_channels_nhwc")?,
            wavenet_act_bf16: ctx.pipeline("wavenet_act_bf16")?,
            wavenet_rs_add_bf16: ctx.pipeline("wavenet_rs_add_bf16")?,
            im2col_1d_bf16: ctx.pipeline("im2col_1d_bf16")?,
            copy_bf16: shared_ops.pipeline("infer_copy_bf16")?,
            split_qkv_rope_traditional_bf16: ctx.pipeline("split_qkv_rope_traditional_bf16")?,
            vbf16_mha_sdpa_fa2_d64_lse: shared_ops.pipeline("vbf16_mha_sdpa_fa2_d64_lse").ok(),
            nope_gqa_attn_bf16: shared_ops.pipeline("nope_gqa_attn_bf16")?,
            lse_scratch: ctx.alloc_buffer(LSE_SCRATCH_ELEMS * 4)?,
            dummy_buf: ctx.alloc_buffer(64)?,
        })
    }

    /// Encodes a dense or 8-bit quantized linear projection `Y[m, N] = X[m, K] @ W^T + bias`.
    pub fn linear_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &AnyLinearF32,
        y: BufferSlice<'_>,
        m: usize,
    ) {
        match w {
            AnyLinearF32::Dense(dense) => self.dense_linear_f32(batch, x, dense, y, m),
            AnyLinearF32::Quantized(quant) => self.quantized_linear_f32(batch, x, quant, y, m),
        }
    }

    /// Encodes a dense FP32 linear projection `Y[m, N] = X[m, K] @ W[N, K]^T + bias`.
    pub fn dense_linear_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &LinearWeightF32,
        y: BufferSlice<'_>,
        m: usize,
    ) {
        self.matmul_f32(
            batch,
            x,
            w.weight.as_slice(),
            w.bias.as_ref().map(MetalBuffer::as_slice),
            y,
            m,
            w.in_features,
            w.out_features,
        );
    }

    /// Encodes raw FP32 `Y[m, n] = X[m, k] @ W[n, k]^T + optional bias[n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if m == 0 || k == 0 || n == 0 {
            return;
        }
        let bias_slice = bias.unwrap_or_else(|| self.dummy_buf.as_slice());
        let has_bias: u32 = u32::from(bias.is_some());

        if m == 1 {
            batch.set_pipeline(self.shared.f32_gemv());
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(k as u32));
            batch.set_bytes(5, &(n as u32));
            batch.set_bytes(6, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        } else {
            let (pso, tile) = if let Some(nax) = self.shared.f32_gemm_nax()
                && m >= 32
                && n >= 32
            {
                (nax, 64usize)
            } else {
                (self.shared.f32_gemm(), 32usize)
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_slice(1, w);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &(m as u32));
            batch.set_bytes(5, &(k as u32));
            batch.set_bytes(6, &(n as u32));
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(tile), m.div_ceil(tile), 1), (128, 1, 1));
        }
    }

    /// Encodes an 8-bit MLX affine quantized linear projection in FP32.
    pub fn quantized_linear_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &QuantizedLinearF32,
        y: BufferSlice<'_>,
        m: usize,
    ) {
        self.qmatmul_f32(
            batch,
            x,
            w.wq.as_slice(),
            w.scales.as_slice(),
            w.zeros.as_slice(),
            w.bias.as_ref().map(MetalBuffer::as_slice),
            y,
            m,
            w.in_features,
            w.out_features,
            w.group_size,
        );
    }

    /// Encodes an 8-bit MLX affine quantized matmul in FP32 directly from [`BufferSlice`] views.
    #[allow(clippy::too_many_arguments)]
    pub fn qmatmul_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        wq: BufferSlice<'_>,
        scales: BufferSlice<'_>,
        zeros: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
    ) {
        if m == 0 || k == 0 || n == 0 {
            return;
        }
        let bias_slice = bias.unwrap_or_else(|| self.dummy_buf.as_slice());
        let has_bias: u32 = u32::from(bias.is_some());

        if m == 1 {
            #[cfg(feature = "cuda")]
            let rows_per_tg = 8usize;
            #[cfg(not(feature = "cuda"))]
            let rows_per_tg = 16usize;
            batch.set_pipeline(self.shared.qmv_affine_8b_f32());
            batch.set_slice(0, x);
            batch.set_slice(1, wq);
            batch.set_slice(2, scales);
            batch.set_slice(3, zeros);
            batch.set_slice(4, bias_slice);
            batch.set_slice(5, y);
            batch.set_bytes(6, &(k as u32));
            batch.set_bytes(7, &(n as u32));
            batch.set_bytes(8, &(group_size as u32));
            batch.set_bytes(9, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        } else {
            batch.set_pipeline(self.shared.qmm_affine_8b_f32());
            batch.set_slice(0, x);
            batch.set_slice(1, wq);
            batch.set_slice(2, scales);
            batch.set_slice(3, zeros);
            batch.set_slice(4, bias_slice);
            batch.set_slice(5, y);
            batch.set_bytes(6, &(m as u32));
            batch.set_bytes(7, &(k as u32));
            batch.set_bytes(8, &(n as u32));
            batch.set_bytes(9, &(group_size as u32));
            batch.set_bytes(10, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
        }
    }

    /// Row-wise FP32 `LayerNorm` over `[rows, cols]` with optional `(weight, bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: Option<BufferSlice<'_>>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let has_affine = u32::from(weight.is_some() && bias.is_some());
        batch.set_pipeline(self.shared.layernorm_f32());
        batch.set_slice(0, x);
        batch.set_slice(1, weight.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(2, bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(3, y);
        batch.set_bytes(4, &(rows as u32));
        batch.set_bytes(5, &(cols as u32));
        batch.set_bytes(6, &eps);
        batch.set_bytes(7, &has_affine);
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// Row-wise FP32 `RMSNorm` over `[rows, cols]` with optional `weight`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let has_weight = u32::from(weight.is_some());
        batch.set_pipeline(self.shared.rmsnorm_f32());
        batch.set_slice(0, x);
        batch.set_slice(1, weight.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(2, y);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.set_bytes(5, &eps);
        batch.set_bytes(6, &has_weight);
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// `PyTorch` `GroupNorm(1, C, eps)` over `[batch, time, channels]` with optional fused Mish.
    #[allow(clippy::too_many_arguments)]
    pub fn groupnorm1_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        bias: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
        eps: f32,
        apply_mish: bool,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        let mish_flag = u32::from(apply_mish);
        batch.set_pipeline(&self.groupnorm1_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(time as u32));
        batch.set_bytes(6, &(channels as u32));
        batch.set_bytes(7, &eps);
        batch.set_bytes(8, &mish_flag);
        batch.dispatch_threadgroups((b, 1, 1), (256, 1, 1));
    }

    /// Pre-folded Eval `BatchNorm` over `[rows, channels]` with optional fused `ReLU`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_batchnorm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        channels: usize,
        apply_relu: bool,
    ) {
        if rows == 0 || channels == 0 {
            return;
        }
        let relu_flag = u32::from(apply_relu);
        batch.set_pipeline(&self.eval_batchnorm_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, scale);
        batch.set_slice(2, shift);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(rows as u32));
        batch.set_bytes(5, &(channels as u32));
        batch.set_bytes(6, &relu_flag);
        batch.dispatch_threads((channels, rows, 1), (channels.min(32), rows.min(8), 1));
    }

    /// Row-wise L2 normalization over `[rows, cols]`.
    pub fn l2_norm_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.l2_norm_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.set_bytes(4, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// Applies an elementwise unary activation over `count` FP32 elements.
    pub fn unary_act_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        count: usize,
        act: UnaryAct,
    ) {
        if count == 0 {
            return;
        }
        match act {
            UnaryAct::GeluExact => {
                let params = AudioElemParams {
                    n: count as u32,
                    param: 0.0,
                    beta: 0.0,
                    _pad0: 0,
                };
                batch.set_pipeline(&self.audio_gelu_fwd_f32);
                batch.set_slice(0, x);
                batch.set_slice(1, y);
                batch.set_bytes(2, &params);
            }
            UnaryAct::Silu | UnaryAct::Relu | UnaryAct::Sigmoid | UnaryAct::Tanh => {
                let act_mode = match act {
                    UnaryAct::Silu => 1u32,
                    UnaryAct::Relu => 2u32,
                    UnaryAct::Sigmoid => 3u32,
                    UnaryAct::Tanh => 4u32,
                    _ => unreachable!(),
                };
                let params = VisionActParams {
                    count: count as u32,
                    act_mode,
                };
                batch.set_pipeline(&self.vision_act_f32);
                batch.set_slice(0, x);
                batch.set_slice(1, y);
                batch.set_bytes(2, &params);
            }
            UnaryAct::Mish => {
                let params = AudioInferElemActParams {
                    count: count as u32,
                    mode: 1,
                    alpha: 0.0,
                    _pad: 0,
                };
                batch.set_pipeline(&self.audio_infer_elem_act_f32);
                batch.set_slice(0, x);
                batch.set_slice(1, y);
                batch.set_bytes(2, &params);
            }
            UnaryAct::GeluApprox | UnaryAct::SafeLog => {
                let mode = if act == UnaryAct::GeluApprox {
                    0u32
                } else {
                    1u32
                };
                batch.set_pipeline(&self.unary_act_special_f32);
                batch.set_slice(0, x);
                batch.set_slice(1, y);
                batch.set_bytes(2, &(count as u32));
                batch.set_bytes(3, &mode);
            }
        }
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Applies gated split activation on `[rows, 2 * dim] -> [rows, dim]`.
    pub fn gated_split_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        mode: GatedSplitMode,
    ) {
        if rows == 0 || dim == 0 {
            return;
        }
        if mode == GatedSplitMode::GeGlu {
            let total = rows * dim;
            let params = GeGluParams {
                rows: rows as u32,
                half_dim: dim as u32,
            };
            batch.set_pipeline(&self.vision_geglu_f32);
            batch.set_slice(0, x);
            batch.set_slice(1, y);
            batch.set_bytes(2, &params);
            batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
            return;
        }
        let m = mode as u32;
        batch.set_pipeline(&self.gated_split_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(dim as u32));
        batch.set_bytes(4, &m);
        batch.dispatch_threads((dim, rows, 1), (dim.min(32), rows.min(8), 1));
    }

    /// Split-buffer `SwiGLU`: `y[i] = silu(gate[i]) * up[i]`.
    pub fn swiglu_f32(
        &self,
        batch: &CommandBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        y: BufferSlice<'_>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(self.shared.swiglu_f32());
        batch.set_slice(0, gate);
        batch.set_slice(1, up);
        batch.set_slice(2, y);
        batch.set_bytes(3, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Clips `count` FP32 elements to `[lo, hi]`.
    pub fn clip_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        count: usize,
        lo: f32,
        hi: f32,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.clip_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, y);
        batch.set_bytes(2, &(count as u32));
        batch.set_bytes(3, &lo);
        batch.set_bytes(4, &hi);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Elementwise binary FP32 op (`Add`, `Sub`, `Mul`, `AddScaled`).
    #[allow(clippy::too_many_arguments)]
    pub fn binary_f32(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
        op: BinaryOp,
        alpha: f32,
    ) {
        if count == 0 {
            return;
        }
        match op {
            BinaryOp::Mul => {
                batch.set_pipeline(&self.mul_f32);
                batch.set_slice(0, a);
                batch.set_slice(1, b);
                batch.set_slice(2, dst);
                batch.set_bytes(3, &(count as u32));
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::AddScaled => {
                let beta = match op {
                    BinaryOp::Add => 1.0_f32,
                    BinaryOp::Sub => -1.0_f32,
                    BinaryOp::AddScaled => alpha,
                    BinaryOp::Mul => unreachable!(),
                };
                let params = AddScaledParams {
                    count: count as u32,
                    alpha: 1.0,
                    beta,
                };
                batch.set_pipeline(&self.add_scaled_f32);
                batch.set_slice(0, a);
                batch.set_slice(1, b);
                batch.set_slice(2, dst);
                batch.set_bytes(3, &params);
            }
        }
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Affine scalar transform `dst[i] = x[i] * scale + bias`.
    pub fn affine_scalar_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
        scale: f32,
        bias: f32,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.affine_scalar_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(count as u32));
        batch.set_bytes(3, &scale);
        batch.set_bytes(4, &bias);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Broadcasts `v[cols]` across every row of `x[rows, cols]` (`is_mul=false` adds, `true`
    /// multiplies).
    #[allow(clippy::too_many_arguments)]
    pub fn broadcast_col_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        v: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        is_mul: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let mode = u32::from(is_mul);
        batch.set_pipeline(&self.broadcast_col_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, v);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.set_bytes(5, &mode);
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// Multiplies each row `r` of `x[rows, cols]` by scalar `mask[r]`.
    pub fn broadcast_row_mul_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        mask: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.broadcast_row_mul_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, mask);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// `AdaLN` modulation for `[batch, time, channels]`: `x * (1 + scale) + shift`.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        scale: BufferSlice<'_>,
        shift: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.adaln_modulate_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, scale);
        batch.set_slice(2, shift);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(time as u32));
        batch.set_bytes(6, &(channels as u32));
        batch.dispatch_threads((channels, time, b), (channels.min(32), time.min(8), 1));
    }

    /// Gated residual for `[batch, time, channels]`: `residual + gate * x`.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_residual_f32(
        &self,
        batch: &CommandBatch,
        residual: BufferSlice<'_>,
        x: BufferSlice<'_>,
        gate: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.gated_residual_f32);
        batch.set_slice(0, residual);
        batch.set_slice(1, x);
        batch.set_slice(2, gate);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(time as u32));
        batch.set_bytes(6, &(channels as u32));
        batch.dispatch_threads((channels, time, b), (channels.min(32), time.min(8), 1));
    }

    /// Gathers rows from `table[vocab_size, dim]` using `ids[count]` (`i32`).
    #[allow(clippy::too_many_arguments)]
    pub fn embedding_gather_f32(
        &self,
        batch: &CommandBatch,
        table: BufferSlice<'_>,
        ids: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
        dim: usize,
        vocab_size: usize,
    ) {
        if count == 0 || dim == 0 {
            return;
        }
        batch.set_pipeline(&self.embedding_gather_f32);
        batch.set_slice(0, table);
        batch.set_slice(1, ids);
        batch.set_slice(2, out);
        batch.set_bytes(3, &(count as u32));
        batch.set_bytes(4, &(dim as u32));
        batch.set_bytes(5, &(vocab_size as u32));
        batch.dispatch_threads((dim, count, 1), (dim.min(32), count.min(8), 1));
    }

    /// Concatenates `a[rows, ca]` and `b[rows, cb]` into `dst[rows, ca + cb]`.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_last_dim_f32(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        ca: usize,
        cb: usize,
    ) {
        let total_c = ca + cb;
        if rows == 0 || total_c == 0 {
            return;
        }
        let total = rows * total_c;
        let params = ConcatChannelsParams {
            batch: rows as u32,
            c1: ca as u32,
            c2: cb as u32,
            hw: 1,
        };
        batch.set_pipeline(&self.concat_channels_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
    }

    /// Extracts `src[rows, c_in][:, col_start..col_start + c_out]` into `dst[rows, c_out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_last_dim_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        c_in: usize,
        col_start: usize,
        c_out: usize,
    ) {
        if rows == 0 || c_out == 0 {
            return;
        }
        batch.set_pipeline(&self.slice_last_dim_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(c_in as u32));
        batch.set_bytes(4, &(col_start as u32));
        batch.set_bytes(5, &(c_out as u32));
        batch.dispatch_threads((c_out, rows, 1), (c_out.min(32), rows.min(8), 1));
    }

    /// Repeats `[rows, cols]` 2x (interleaved per row if `interleave=true`, stacked if `false`).
    pub fn repeat_2x_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        interleave: bool,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        let flag = u32::from(interleave);
        batch.set_pipeline(&self.repeat_2x_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.set_bytes(4, &flag);
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// 2D transpose `[rows, cols] -> [cols, rows]`.
    pub fn transpose_2d_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.transpose_2d_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// In-place CFM CFG Euler step: `x += dt * ((1 + cfg_rate) * v_cond - cfg_rate * v_uncond)`.
    #[allow(clippy::too_many_arguments)]
    pub fn cfm_cfg_euler_step_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        v_cond: BufferSlice<'_>,
        v_uncond: BufferSlice<'_>,
        count: usize,
        dt: f32,
        cfg_rate: f32,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.cfm_cfg_euler_step_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, v_cond);
        batch.set_slice(2, v_uncond);
        batch.set_bytes(3, &(count as u32));
        batch.set_bytes(4, &dt);
        batch.set_bytes(5, &cfg_rate);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Row-wise argmax over `[rows, cols]` writing `u32` indices into `out_idx[rows]`.
    pub fn argmax_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out_idx: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.argmax_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, out_idx);
        batch.set_bytes(2, &(rows as u32));
        batch.set_bytes(3, &(cols as u32));
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// Copies `count` FP32 elements from `src` to `dst`.
    pub fn copy_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let params = AudioElemParams {
            n: count as u32,
            param: 1.0,
            beta: 0.0,
            _pad0: 0,
        };
        batch.set_pipeline(&self.audio_axpby_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, src);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Applies traditional interleaved-pair `RoPE` in-place to `x[b, seq_len, num_heads,
    /// head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_traditional_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        cos_table: BufferSlice<'_>,
        sin_table: BufferSlice<'_>,
        b: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
    ) {
        if b == 0 || seq_len == 0 || num_heads == 0 || head_dim < 2 {
            return;
        }
        let half_d = head_dim / 2;
        batch.set_pipeline(&self.rope_traditional_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, cos_table);
        batch.set_slice(2, sin_table);
        batch.set_bytes(3, &(seq_len as u32));
        batch.set_bytes(4, &(num_heads as u32));
        batch.set_bytes(5, &(head_dim as u32));
        batch.set_bytes(6, &(pos_offset as u32));
        batch.dispatch_threads(
            (half_d, num_heads, b * seq_len),
            (half_d.min(32), num_heads.min(8), 1),
        );
    }

    /// Writes `seq_len` steps of `K/V[seq_len, kv_stride]` into `k_cache/v_cache` at `pos_offset`.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write_f32(
        &self,
        batch: &CommandBatch,
        k_in: BufferSlice<'_>,
        v_in: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        v_cache: BufferSlice<'_>,
        seq_len: usize,
        kv_stride: usize,
        pos_offset: usize,
    ) {
        let elems = seq_len.saturating_mul(kv_stride);
        if elems == 0 {
            return;
        }
        let byte_off = pos_offset.saturating_mul(kv_stride).saturating_mul(4);
        let byte_len = elems.saturating_mul(4);
        if let (Ok(k_dst), Ok(v_dst)) = (
            k_cache.subslice(byte_off, byte_len),
            v_cache.subslice(byte_off, byte_len),
        ) {
            self.copy_f32(batch, k_in, k_dst, elems);
            self.copy_f32(batch, v_in, v_dst, elems);
        }
    }

    /// Causal MHA/GQA SDPA in FP32 (`B == 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal_kv_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        v_cache: BufferSlice<'_>,
        out: BufferSlice<'_>,
        l_q: usize,
        total_kv_len: usize,
        q_offset: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if l_q == 0 || total_kv_len == 0 || num_heads == 0 {
            return;
        }
        batch.set_pipeline(&self.sdpa_causal_kv_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k_cache);
        batch.set_slice(2, v_cache);
        batch.set_slice(3, out);
        batch.set_bytes(4, &(l_q as u32));
        batch.set_bytes(5, &(total_kv_len as u32));
        batch.set_bytes(6, &(q_offset as u32));
        batch.set_bytes(7, &(num_heads as u32));
        batch.set_bytes(8, &(num_kv_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_bytes(10, &scale);
        batch.dispatch_threadgroups((num_heads, l_q, 1), (32, 1, 1));
    }

    /// Extracts causal softmax attention weights `[l_q, total_kv_len]` for `target_head`.
    #[allow(clippy::too_many_arguments)]
    pub fn gpt_head_attn_weights_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: BufferSlice<'_>,
        attn_out: BufferSlice<'_>,
        l_q: usize,
        total_kv_len: usize,
        q_offset: usize,
        num_heads: usize,
        head_dim: usize,
        target_head: usize,
        scale: f32,
    ) {
        if l_q == 0 || total_kv_len == 0 {
            return;
        }
        batch.set_pipeline(&self.gpt_head_attn_weights_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k_cache);
        batch.set_slice(2, attn_out);
        batch.set_bytes(3, &(l_q as u32));
        batch.set_bytes(4, &(total_kv_len as u32));
        batch.set_bytes(5, &(q_offset as u32));
        batch.set_bytes(6, &(num_heads as u32));
        batch.set_bytes(7, &(head_dim as u32));
        batch.set_bytes(8, &(target_head as u32));
        batch.set_bytes(9, &scale);
        batch.dispatch_threadgroups((1, l_q, 1), (32, 1, 1));
    }

    /// Bidirectional or cross MHA/GQA SDPA in FP32 with optional `[B, l_k]` additive key bias.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_full_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        key_bias: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if b == 0 || l_q == 0 || l_k == 0 || num_heads == 0 {
            return;
        }
        if key_bias.is_none()
            && num_heads == num_kv_heads
            && head_dim <= 128
            && (head_dim & 7) == 0
            && l_q >= 8
            && let Some(fa2) = &self.mha_sdpa_fa2_f32
        {
            let params = MhaSdpaParams {
                batch: b as u32,
                num_heads: num_heads as u32,
                q_len: l_q as u32,
                k_len: l_k as u32,
                head_dim: head_dim as u32,
                scale,
            };
            batch.set_pipeline(fa2);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_bytes(4, &params);
            batch.dispatch_threadgroups((l_q.div_ceil(16), b * num_heads, 1), (64, 1, 1));
            return;
        }
        let has_bias = u32::from(key_bias.is_some());
        batch.set_pipeline(&self.sdpa_full_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, key_bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(4, out);
        batch.set_bytes(5, &(b as u32));
        batch.set_bytes(6, &(l_q as u32));
        batch.set_bytes(7, &(l_k as u32));
        batch.set_bytes(8, &(num_heads as u32));
        batch.set_bytes(9, &(num_kv_heads as u32));
        batch.set_bytes(10, &(head_dim as u32));
        batch.set_bytes(11, &scale);
        batch.set_bytes(12, &has_bias);
        batch.dispatch_threadgroups((num_heads, l_q, b), (32, 1, 1));
    }

    /// Fused online-softmax Relative-Key Self-Attention for `SemanticModel` (`w2v-bert-2.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn rel_key_attn_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        dist_emb: BufferSlice<'_>,
        key_bias: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        left_max: i32,
        right_max: i32,
        scale: f32,
    ) {
        if b == 0 || seq_len == 0 || num_heads == 0 {
            return;
        }
        let has_bias = u32::from(key_bias.is_some());
        batch.set_pipeline(&self.rel_key_attn_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, dist_emb);
        batch.set_slice(4, key_bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(5, out);
        batch.set_bytes(6, &(b as u32));
        batch.set_bytes(7, &(seq_len as u32));
        batch.set_bytes(8, &(num_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_bytes(10, &left_max);
        batch.set_bytes(11, &right_max);
        batch.set_bytes(12, &scale);
        batch.set_bytes(13, &has_bias);
        batch.dispatch_threadgroups((num_heads, seq_len, b), (32, 1, 1));
    }

    /// Fused online-softmax Transformer-XL Relative-Position Attention for `EmoVec`.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_pos_attn_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        p: BufferSlice<'_>,
        pos_bias_u: BufferSlice<'_>,
        pos_bias_v: BufferSlice<'_>,
        key_bias: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if b == 0 || seq_len == 0 || num_heads == 0 {
            return;
        }
        let has_bias = u32::from(key_bias.is_some());
        batch.set_pipeline(&self.rel_pos_attn_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, p);
        batch.set_slice(4, pos_bias_u);
        batch.set_slice(5, pos_bias_v);
        batch.set_slice(6, key_bias.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(7, out);
        batch.set_bytes(8, &(b as u32));
        batch.set_bytes(9, &(seq_len as u32));
        batch.set_bytes(10, &(num_heads as u32));
        batch.set_bytes(11, &(head_dim as u32));
        batch.set_bytes(12, &scale);
        batch.set_bytes(13, &has_bias);
        batch.dispatch_threadgroups((num_heads, seq_len, b), (32, 1, 1));
    }

    // ------------------------------------------------------------------------
    // BF16 Hardware-Accelerated CFM DiT & WaveNet Dispatchers
    // ------------------------------------------------------------------------

    /// Encodes BF16 dense linear `Y[m, n] = X[m, k] @ W[n, k]^T + optional bias[n]` via shared
    /// `tensa-ops` Metal 4 NAX / CUDA SM80 Tensor Cores.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &MetalBuffer,
        bias: Option<&MetalBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), MetalError> {
        self.shared_bf16
            .linear_bf16(batch, x, w, bias, y, m, k, n, true)?;
        Ok(())
    }

    /// Encodes fused split SwiGLU from concatenated `[rows, 2 * inter]` Gate+Up BF16 buffer.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds violation.
    pub fn swiglu_split_bf16(
        &self,
        batch: &CommandBatch,
        gate_up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        inter: usize,
    ) -> Result<(), MetalError> {
        self.shared_bf16
            .swiglu_split_bf16(batch, gate_up, out, rows, inter)?;
        Ok(())
    }

    /// Encodes `dst[i] = a[i] + scale * b[i]` in BF16.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds violation.
    pub fn add_scaled_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        scale: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared_bf16
            .add_scaled_bf16(batch, a, b, dst, scale, count)?;
        Ok(())
    }

    /// Converts `count` elements from FP32 to BF16 on GPU.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds violation.
    pub fn f32_to_bf16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared_bf16.f32_to_bf16(batch, src, dst, count)?;
        Ok(())
    }

    /// Converts `count` elements from BF16 to FP32 on GPU.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds violation.
    pub fn bf16_to_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared_bf16.bf16_to_f32(batch, src, dst, count)?;
        Ok(())
    }

    /// Fused CFM AdaLN: `dst = bf16(w * norm_w * rmsnorm(x, eps) + b)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_adaln_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        norm_w: BufferSlice<'_>,
        wb_f32: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) {
        if rows == 0 || d_dim == 0 {
            return;
        }
        batch.set_pipeline(&self.rmsnorm_adaln_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, norm_w);
        batch.set_slice(2, wb_f32);
        batch.set_slice(3, dst);
        batch.set_bytes(4, &(d_dim as u32));
        batch.set_bytes(5, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
    }

    /// Concatenates `a[rows, dim_a]` and `b[rows, dim_b]` into `dst[rows, dim_a + dim_b]` in BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_last_dim_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        dim_a: usize,
        dim_b: usize,
    ) {
        let total = dim_a + dim_b;
        if rows == 0 || total == 0 {
            return;
        }
        let params = Vbf16ConcatParams {
            batch: 1,
            c_a: dim_a as u32,
            c_b: dim_b as u32,
            hw: rows as u32,
            beta_a: 0.0,
            beta_b: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_pipeline(&self.vbf16_concat_channels_nhwc);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((total, rows, 1), (total.min(64), rows.min(4), 1));
    }

    /// Fused WaveNet conditioning add + `tanh(a) * sigmoid(b)` in BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn wavenet_act_bf16(
        &self,
        batch: &CommandBatch,
        acts: BufferSlice<'_>,
        g_i_f32: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        half_dim: usize,
    ) {
        if rows == 0 || half_dim == 0 {
            return;
        }
        batch.set_pipeline(&self.wavenet_act_bf16);
        batch.set_slice(0, acts);
        batch.set_slice(1, g_i_f32);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(half_dim as u32));
        batch.dispatch_threads((half_dim, rows, 1), (half_dim.min(64), rows.min(4), 1));
    }

    /// Fused WaveNet residual + skip split-accumulate in BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn wavenet_rs_add_bf16(
        &self,
        batch: &CommandBatch,
        rs: BufferSlice<'_>,
        h: BufferSlice<'_>,
        out_dst: BufferSlice<'_>,
        rows: usize,
        dim: usize,
        is_first: bool,
    ) {
        if rows == 0 || dim == 0 {
            return;
        }
        let first_u = u32::from(is_first);
        batch.set_pipeline(&self.wavenet_rs_add_bf16);
        batch.set_slice(0, rs);
        batch.set_slice(1, h);
        batch.set_slice(2, out_dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(dim as u32));
        batch.set_bytes(5, &first_u);
        batch.dispatch_threads((dim, rows, 1), (dim.min(64), rows.min(4), 1));
    }

    /// BF16 1D im2col `[B, T_in, C_in] -> [B * T_out, K * C_in]`.
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_1d_bf16(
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
        batch.set_pipeline(&self.im2col_1d_bf16);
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

    /// Copies `count` BF16 elements from `src` to `dst`.
    pub fn copy_bf16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.copy_bf16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (256, 1, 1));
    }

    /// Fused split of `qkv[B * L, 3 * H * D]` (BF16) into `q`, `k`, `v` with traditional
    /// interleaved-pair RoPE applied to `q` and `k`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_rope_traditional_bf16(
        &self,
        batch: &CommandBatch,
        qkv: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_out: BufferSlice<'_>,
        v_out: BufferSlice<'_>,
        cos_table: BufferSlice<'_>,
        sin_table: BufferSlice<'_>,
        b: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) {
        let bl = b * seq_len;
        let half_d = head_dim / 2;
        if bl == 0 || num_heads == 0 || half_d == 0 {
            return;
        }
        batch.set_pipeline(&self.split_qkv_rope_traditional_bf16);
        batch.set_slice(0, qkv);
        batch.set_slice(1, q_out);
        batch.set_slice(2, k_out);
        batch.set_slice(3, v_out);
        batch.set_slice(4, cos_table);
        batch.set_slice(5, sin_table);
        batch.set_bytes(6, &(seq_len as u32));
        batch.set_bytes(7, &(num_heads as u32));
        batch.set_bytes(8, &(head_dim as u32));
        batch.dispatch_threads((half_d, 3 * num_heads, bl), (half_d.min(32), 4, 1));
    }

    /// Hardware-accelerated tiled bidirectional FlashAttention-2 in BF16 for `head_dim == 64`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_full_d64_bf16(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        b: usize,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        num_kv_heads: usize,
        scale: f32,
    ) {
        if b == 0 || l_q == 0 || l_k == 0 || num_heads == 0 || num_kv_heads == 0 {
            return;
        }
        if num_heads == num_kv_heads
            && b.saturating_mul(num_heads).saturating_mul(l_q) <= LSE_SCRATCH_ELEMS
            && let Some(fa2) = &self.vbf16_mha_sdpa_fa2_d64_lse
        {
            let params = MhaSdpaParams {
                batch: b as u32,
                num_heads: num_heads as u32,
                q_len: l_q as u32,
                k_len: l_k as u32,
                head_dim: 64,
                scale,
            };
            batch.set_pipeline(fa2);
            batch.set_slice(0, q);
            batch.set_slice(1, k);
            batch.set_slice(2, v);
            batch.set_slice(3, out);
            batch.set_slice(4, self.lse_scratch.as_slice());
            batch.set_bytes(5, &params);
            batch.dispatch_threadgroups((1, l_q.div_ceil(64), b * num_heads), (128, 1, 1));
            return;
        }
        let q_batch_bytes = l_q * num_heads * 64 * 2;
        let kv_batch_bytes = l_k * num_kv_heads * 64 * 2;
        let gqa = num_heads / num_kv_heads;
        let g_blocks = gqa.div_ceil(16);
        let params = NopeAttnParams {
            q_len: l_q as u32,
            kv_len: l_k as u32,
            start_pos: l_k as u32,
            n_heads: num_heads as u32,
            n_kv_heads: num_kv_heads as u32,
            head_dim: 64,
            num_splits: 1,
            group_size: 32,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        for bi in 0..b {
            if let (Ok(qb), Ok(kb), Ok(vb), Ok(ob)) = (
                q.subslice(bi * q_batch_bytes, q_batch_bytes),
                k.subslice(bi * kv_batch_bytes, kv_batch_bytes),
                v.subslice(bi * kv_batch_bytes, kv_batch_bytes),
                out.subslice(bi * q_batch_bytes, q_batch_bytes),
            ) {
                batch.set_pipeline(&self.nope_gqa_attn_bf16);
                batch.set_slice(0, qb);
                batch.set_slice(1, kb);
                batch.set_slice(2, vb);
                batch.set_slice(3, ob);
                batch.set_bytes(4, &params);
                batch.dispatch_threadgroups((num_kv_heads * g_blocks, l_q, 1), (128, 1, 1));
            }
        }
    }
}

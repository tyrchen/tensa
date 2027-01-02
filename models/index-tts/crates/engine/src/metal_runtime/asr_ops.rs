//! Safe FP16 compute dispatchers for native ASR inference (`SenseVoice`, `Paraformer`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    reason = "Metal shader `uint` dimensions and tensor axes (`b, m, k, n, x, w, y`)"
)]

use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext},
};

/// Elementwise FP16 operation matching `elem_f16` in `asr_f16_ops.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ElemF16Op {
    /// `max(a, 0)`.
    Relu = 0,
    /// `a + b`.
    Add = 1,
    /// `a * b`.
    Mul = 2,
    /// `a * alpha`.
    Scale = 3,
    /// `1 / (1 + exp(-a))`.
    Sigmoid = 4,
}

const ARGMAX_CHUNK_ROWS: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioInferGemmParams {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    apply_gelu: u32,
    add_residual: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InferArgmaxParams {
    m: u32,
    n: u32,
    num_blocks: u32,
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
struct SplitChannelsParams {
    batch: u32,
    c1: u32,
    c2: u32,
    hw: u32,
    beta_a: f32,
    beta_b: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    beta: f32,
}

/// Precompiled FP16 ASR compute pipelines.
pub struct AsrMetalOps {
    f32_to_f16: ComputePipeline,
    f16_to_f32: ComputePipeline,
    f16_gemm: ComputePipeline,
    add_bias_f32_to_f16: ComputePipeline,
    layernorm_f16: ComputePipeline,
    sdpa_full_f16: ComputePipeline,
    dw_conv1d_fsmn_f16: ComputePipeline,
    elem_f16: ComputePipeline,
    argmax_stage1_f16: ComputePipeline,
    split_2_f16: ComputePipeline,
    split_3_f16: ComputePipeline,
    mask_frames_f16: ComputePipeline,
    im2col_k3_f16: ComputePipeline,
    batched_bmm_nn_f16: ComputePipeline,
    sensevoice_ctc_emissions_f16: ComputePipeline,
    dw_conv1d_f32: ComputePipeline,
    add_scaled_f32: ComputePipeline,
    sdpa_full_f32: ComputePipeline,
    split_channels_f32: ComputePipeline,
    audio_qkv_split_f32: ComputePipeline,
    mask_frames_f32: ComputePipeline,
    im2col_1d_f32: ComputePipeline,
    batched_bmm_nn_f32: ComputePipeline,
    argmax_f32: ComputePipeline,
    sensevoice_ctc_emissions_f32: ComputePipeline,
    argmax_vals: MetalBuffer,
    dummy_buf: MetalBuffer,
}

impl std::fmt::Debug for AsrMetalOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsrMetalOps").finish_non_exhaustive()
    }
}

impl AsrMetalOps {
    /// Compiles and caches all FP16 ASR pipelines from `ctx`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if any kernel is missing or pipeline compilation fails.
    pub fn new(ctx: &MetalContext) -> Result<Self, MetalError> {
        let shared_ops = ctx.load_shared_ops_library()?;
        Ok(Self {
            f32_to_f16: shared_ops.pipeline("mamba2_ssm_state_f32_to_f16")?,
            f16_to_f32: shared_ops.pipeline("mamba2_ssm_state_f16_to_f32")?,
            f16_gemm: shared_ops.pipeline("audio_infer_gemm_tiled_f16")?,
            add_bias_f32_to_f16: ctx.pipeline("add_bias_f32_to_f16")?,
            layernorm_f16: ctx.pipeline("layernorm_f16")?,
            sdpa_full_f16: ctx.pipeline("sdpa_full_f16")?,
            dw_conv1d_fsmn_f16: ctx.pipeline("dw_conv1d_fsmn_f16")?,
            elem_f16: ctx.pipeline("elem_f16")?,
            argmax_stage1_f16: shared_ops.pipeline("infer_argmax_stage1_f16")?,
            split_2_f16: ctx.pipeline("split_2_f16")?,
            split_3_f16: ctx.pipeline("split_3_f16")?,
            mask_frames_f16: ctx.pipeline("mask_frames_f16")?,
            im2col_k3_f16: ctx.pipeline("im2col_k3_f16")?,
            batched_bmm_nn_f16: ctx.pipeline("batched_bmm_nn_f16")?,
            sensevoice_ctc_emissions_f16: ctx.pipeline("sensevoice_ctc_emissions_f16")?,
            dw_conv1d_f32: ctx.pipeline("dw_conv1d_f32")?,
            add_scaled_f32: shared_ops.pipeline("add_scaled_f32")?,
            sdpa_full_f32: ctx.pipeline("asr_sdpa_full_f32")?,
            split_channels_f32: shared_ops.pipeline("split_channels_f32")?,
            audio_qkv_split_f32: shared_ops.pipeline("audio_qkv_split_f32")?,
            mask_frames_f32: ctx.pipeline("mask_frames_f32")?,
            im2col_1d_f32: ctx.pipeline("im2col_1d_f32")?,
            batched_bmm_nn_f32: ctx.pipeline("batched_bmm_nn_f32")?,
            argmax_f32: ctx.pipeline("argmax_f32")?,
            sensevoice_ctc_emissions_f32: ctx.pipeline("sensevoice_ctc_emissions_f32")?,
            argmax_vals: ctx.alloc_buffer(ARGMAX_CHUNK_ROWS * 4)?,
            dummy_buf: ctx.alloc_buffer(64)?,
        })
    }

    /// Casts `count` elements from `f32` to `f16`.
    pub fn f32_to_f16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.f32_to_f16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Casts `count` elements from `f16` to `f32`.
    pub fn f16_to_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        batch.set_pipeline(&self.f16_to_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(count as u32));
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// FP16 GEMV/GEMM (`Y[m, n] = X[m, k] @ W[n, k]^T + optional bias_f32[n]`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_f16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        bias_f32: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if m == 0 || k == 0 || n == 0 {
            return;
        }
        let params = AudioInferGemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            has_bias: 0,
            apply_gelu: 0,
            add_residual: 0,
        };
        batch.set_pipeline(&self.f16_gemm);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, self.dummy_buf.as_slice());
        batch.set_slice(3, y);
        batch.set_bytes(4, &params);
        batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
        if let Some(bias) = bias_f32 {
            batch.set_pipeline(&self.add_bias_f32_to_f16);
            batch.set_slice(0, y);
            batch.set_slice(1, bias);
            batch.set_bytes(2, &(m as u32));
            batch.set_bytes(3, &(n as u32));
            batch.dispatch_threads((n, m, 1), (n.min(32), m.min(8), 1));
        }
    }

    /// FP16 `LayerNorm` with FP32 `(weight, bias)` and FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_f16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight_f32: BufferSlice<'_>,
        bias_f32: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        batch.set_pipeline(&self.layernorm_f16);
        batch.set_slice(0, x);
        batch.set_slice(1, weight_f32);
        batch.set_slice(2, bias_f32);
        batch.set_slice(3, y);
        batch.set_bytes(4, &(rows as u32));
        batch.set_bytes(5, &(cols as u32));
        batch.set_bytes(6, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (128, 1, 1));
    }

    /// FP16 bidirectional/cross MHA SDPA with optional `u8` key mask (`1=keep, 0=mask`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_full_f16(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        key_mask: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if b == 0 || l_q == 0 || l_k == 0 || num_heads == 0 {
            return;
        }
        let has_mask = u32::from(key_mask.is_some());
        batch.set_pipeline(&self.sdpa_full_f16);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, key_mask.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(4, out);
        batch.set_bytes(5, &(b as u32));
        batch.set_bytes(6, &(l_q as u32));
        batch.set_bytes(7, &(l_k as u32));
        batch.set_bytes(8, &(num_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_bytes(10, &scale);
        batch.set_bytes(11, &has_mask);
        batch.dispatch_threadgroups((num_heads, l_q, b), (32, 1, 1));
    }

    /// FP16 FSMN depthwise 1D convolution (`k = 11`, symmetric zero-pad, optional residual add).
    #[allow(clippy::too_many_arguments)]
    pub fn dw_conv1d_fsmn_f16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
        kernel_size: usize,
        pad_left: i32,
        add_residual: bool,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        let res_flag = u32::from(add_residual);
        batch.set_pipeline(&self.dw_conv1d_fsmn_f16);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, y);
        batch.set_bytes(3, &(b as u32));
        batch.set_bytes(4, &(time as u32));
        batch.set_bytes(5, &(channels as u32));
        batch.set_bytes(6, &(kernel_size as u32));
        batch.set_bytes(7, &pad_left);
        batch.set_bytes(8, &res_flag);
        batch.dispatch_threads((channels, time, b), (channels.min(32), time.min(8), 1));
    }

    /// Elementwise FP16 op (`Relu`, `Add`, `Mul`, `Scale`).
    #[allow(clippy::too_many_arguments)]
    pub fn elem_f16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: Option<BufferSlice<'_>>,
        dst: BufferSlice<'_>,
        count: usize,
        op: ElemF16Op,
        alpha: f32,
    ) {
        if count == 0 {
            return;
        }
        let mode = op as u32;
        batch.set_pipeline(&self.elem_f16);
        batch.set_slice(0, a);
        batch.set_slice(1, b.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(count as u32));
        batch.set_bytes(4, &mode);
        batch.set_bytes(5, &alpha);
        batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    }

    /// Row-wise argmax over FP16 `[rows, cols]` -> `out_idx[rows]` (`u32`).
    pub fn argmax_f16(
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
        let mut start = 0usize;
        while start < rows {
            let chunk = (rows - start).min(ARGMAX_CHUNK_ROWS);
            let x_off = start * cols * 2;
            let x_len = chunk * cols * 2;
            let o_off = start * 4;
            let o_len = chunk * 4;
            if let (Ok(x_sub), Ok(o_sub)) =
                (x.subslice(x_off, x_len), out_idx.subslice(o_off, o_len))
            {
                let params = InferArgmaxParams {
                    m: chunk as u32,
                    n: cols as u32,
                    num_blocks: 1,
                };
                batch.set_pipeline(&self.argmax_stage1_f16);
                batch.set_slice(0, x_sub);
                batch.set_slice(1, self.argmax_vals.as_slice());
                batch.set_slice(2, o_sub);
                batch.set_bytes(3, &params);
                batch.dispatch_threadgroups((1, chunk, 1), (256, 1, 1));
            }
            start += chunk;
        }
    }

    /// Splits FP16 `[rows, 2 * dim]` into `a[rows, dim]` and `b[rows, dim]`.
    pub fn split_2_f16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        rows: usize,
        dim: usize,
    ) {
        if rows == 0 || dim == 0 {
            return;
        }
        batch.set_pipeline(&self.split_2_f16);
        batch.set_slice(0, src);
        batch.set_slice(1, a);
        batch.set_slice(2, b);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(dim as u32));
        batch.dispatch_threads((dim, rows, 1), (dim.min(32), rows.min(8), 1));
    }

    /// Splits FP16 `[rows, 3 * dim]` into `a`, `b`, `c` (`[rows, dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn split_3_f16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        c: BufferSlice<'_>,
        rows: usize,
        dim: usize,
    ) {
        if rows == 0 || dim == 0 {
            return;
        }
        batch.set_pipeline(&self.split_3_f16);
        batch.set_slice(0, src);
        batch.set_slice(1, a);
        batch.set_slice(2, b);
        batch.set_slice(3, c);
        batch.set_bytes(4, &(rows as u32));
        batch.set_bytes(5, &(dim as u32));
        batch.dispatch_threads((dim, rows, 1), (dim.min(32), rows.min(8), 1));
    }

    /// Zeroes padded frames in FP16 `[rows, cols]` where `mask[r] == 0`.
    pub fn mask_frames_f16(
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
        batch.set_pipeline(&self.mask_frames_f16);
        batch.set_slice(0, x);
        batch.set_slice(1, mask);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// 1D im2col (`k=3, stride=1, pad=1`) on FP16 `[B, T, C]` -> `[B, T, 3 * C]`.
    pub fn im2col_k3_f16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        batch.set_pipeline(&self.im2col_k3_f16);
        batch.set_slice(0, x);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(b as u32));
        batch.set_bytes(3, &(time as u32));
        batch.set_bytes(4, &(channels as u32));
        batch.dispatch_threads((channels, time, b), (channels.min(32), time.min(8), 1));
    }

    /// Batched FP16 matrix multiply (`C[b, m, n] = A[b, m, k] @ B[b, k, n]`) with FP32 acc.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_bmm_nn_f16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b_mat: BufferSlice<'_>,
        c: BufferSlice<'_>,
        b: usize,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if b == 0 || m == 0 || k == 0 || n == 0 {
            return;
        }
        batch.set_pipeline(&self.batched_bmm_nn_f16);
        batch.set_slice(0, a);
        batch.set_slice(1, b_mat);
        batch.set_slice(2, c);
        batch.set_bytes(3, &(b as u32));
        batch.set_bytes(4, &(m as u32));
        batch.set_bytes(5, &(k as u32));
        batch.set_bytes(6, &(n as u32));
        batch.dispatch_threads((n, m, b), (n.min(32), m.min(8), 1));
    }

    /// Fused `SenseVoice` CTC emission log-probabilities for selected vocabulary columns.
    #[allow(clippy::too_many_arguments)]
    pub fn sensevoice_ctc_emissions_f16(
        &self,
        batch: &CommandBatch,
        logits: BufferSlice<'_>,
        cols: BufferSlice<'_>,
        out_f32: BufferSlice<'_>,
        b: usize,
        total_t: usize,
        tag_frames: usize,
        vocab: usize,
        num_cols: usize,
    ) {
        if b == 0 || total_t <= tag_frames || vocab == 0 || num_cols == 0 {
            return;
        }
        let text_t = total_t - tag_frames;
        batch.set_pipeline(&self.sensevoice_ctc_emissions_f16);
        batch.set_slice(0, logits);
        batch.set_slice(1, cols);
        batch.set_slice(2, out_f32);
        batch.set_bytes(3, &(b as u32));
        batch.set_bytes(4, &(total_t as u32));
        batch.set_bytes(5, &(tag_frames as u32));
        batch.set_bytes(6, &(vocab as u32));
        batch.set_bytes(7, &(num_cols as u32));
        batch.dispatch_threadgroups((text_t, b, 1), (128, 1, 1));
    }

    /// FP32 FSMN depthwise 1D convolution (causal/symmetric zero-pad, optional residual add).
    #[allow(clippy::too_many_arguments)]
    pub fn dw_conv1d_fsmn_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: BufferSlice<'_>,
        y: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
        kernel_size: usize,
        pad_left: i32,
        add_residual: bool,
    ) {
        if b == 0 || time == 0 || channels == 0 {
            return;
        }
        let one: u32 = 1;
        let zero: u32 = 0;
        batch.set_pipeline(&self.dw_conv1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, w);
        batch.set_slice(2, self.dummy_buf.as_slice());
        batch.set_slice(3, y);
        batch.set_bytes(4, &(b as u32));
        batch.set_bytes(5, &(time as u32));
        batch.set_bytes(6, &(time as u32));
        batch.set_bytes(7, &(channels as u32));
        batch.set_bytes(8, &(kernel_size as u32));
        batch.set_bytes(9, &one);
        batch.set_bytes(10, &one);
        batch.set_bytes(11, &pad_left);
        batch.set_bytes(12, &zero);
        batch.dispatch_threads((channels, time, b), (channels.min(32), time.min(8), 1));
        if add_residual {
            let count = b * time * channels;
            let params = AddScaledParams {
                count: count as u32,
                alpha: 1.0,
                beta: 1.0,
            };
            batch.set_pipeline(&self.add_scaled_f32);
            batch.set_slice(0, y);
            batch.set_slice(1, x);
            batch.set_slice(2, y);
            batch.set_bytes(3, &params);
            batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
        }
    }

    /// FP32 bidirectional/cross MHA SDPA with optional `u8` key mask (`1=keep, 0=mask`).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_full_f32(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        key_mask: Option<BufferSlice<'_>>,
        out: BufferSlice<'_>,
        b: usize,
        l_q: usize,
        l_k: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        if b == 0 || l_q == 0 || l_k == 0 || num_heads == 0 {
            return;
        }
        let has_mask = u32::from(key_mask.is_some());
        batch.set_pipeline(&self.sdpa_full_f32);
        batch.set_slice(0, q);
        batch.set_slice(1, k);
        batch.set_slice(2, v);
        batch.set_slice(3, key_mask.unwrap_or_else(|| self.dummy_buf.as_slice()));
        batch.set_slice(4, out);
        batch.set_bytes(5, &(b as u32));
        batch.set_bytes(6, &(l_q as u32));
        batch.set_bytes(7, &(l_k as u32));
        batch.set_bytes(8, &(num_heads as u32));
        batch.set_bytes(9, &(head_dim as u32));
        batch.set_bytes(10, &scale);
        batch.set_bytes(11, &has_mask);
        batch.dispatch_threadgroups((num_heads, l_q, b), (32, 1, 1));
    }

    /// Splits FP32 `[rows, 2 * dim]` into `a[rows, dim]` and `b[rows, dim]`.
    pub fn split_2_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        rows: usize,
        dim: usize,
    ) {
        if rows == 0 || dim == 0 {
            return;
        }
        let total = rows * dim * 2;
        let params = SplitChannelsParams {
            batch: rows as u32,
            c1: dim as u32,
            c2: dim as u32,
            hw: 1,
            beta_a: 0.0,
            beta_b: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_pipeline(&self.split_channels_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, a);
        batch.set_slice(2, b);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((total, 1, 1), (total.min(256), 1, 1));
    }

    /// Splits FP32 `[rows, 3 * dim]` into `a`, `b`, `c` (`[rows, dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn split_3_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        c: BufferSlice<'_>,
        rows: usize,
        dim: usize,
    ) {
        if rows == 0 || dim == 0 {
            return;
        }
        let params = AudioNormParams {
            rows: rows as u32,
            cols: dim as u32,
            eps: 0.0,
            beta: 0.0,
        };
        batch.set_pipeline(&self.audio_qkv_split_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, a);
        batch.set_slice(2, b);
        batch.set_slice(3, c);
        batch.set_bytes(4, &params);
        batch.dispatch_threads((dim, rows, 1), (dim.min(32), rows.min(8), 1));
    }

    /// Zeroes padded frames in FP32 `[rows, cols]` where `mask[r] == 0`.
    pub fn mask_frames_f32(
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
        batch.set_pipeline(&self.mask_frames_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, mask);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &(rows as u32));
        batch.set_bytes(4, &(cols as u32));
        batch.dispatch_threads((cols, rows, 1), (cols.min(32), rows.min(8), 1));
    }

    /// 1D im2col (`k=3, stride=1, pad=1`) on FP32 `[B, T, C]` -> `[B, T, 3 * C]`.
    pub fn im2col_k3_f32(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        time: usize,
        channels: usize,
    ) {
        let total_kc = channels.saturating_mul(3);
        if b == 0 || time == 0 || total_kc == 0 {
            return;
        }
        let k3: u32 = 3;
        let one: u32 = 1;
        let pad_left: i32 = 1;
        batch.set_pipeline(&self.im2col_1d_f32);
        batch.set_slice(0, x);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &(b as u32));
        batch.set_bytes(3, &(time as u32));
        batch.set_bytes(4, &(time as u32));
        batch.set_bytes(5, &(channels as u32));
        batch.set_bytes(6, &k3);
        batch.set_bytes(7, &one);
        batch.set_bytes(8, &one);
        batch.set_bytes(9, &pad_left);
        batch.dispatch_threads((total_kc, time, b), (total_kc.min(64), time.min(4), 1));
    }

    /// Batched FP32 matrix multiply (`C[b, m, n] = A[b, m, k] @ B[b, k, n]`).
    #[allow(clippy::too_many_arguments)]
    pub fn batched_bmm_nn_f32(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b_mat: BufferSlice<'_>,
        c: BufferSlice<'_>,
        b: usize,
        m: usize,
        k: usize,
        n: usize,
    ) {
        if b == 0 || m == 0 || k == 0 || n == 0 {
            return;
        }
        batch.set_pipeline(&self.batched_bmm_nn_f32);
        batch.set_slice(0, a);
        batch.set_slice(1, b_mat);
        batch.set_slice(2, c);
        batch.set_bytes(3, &(b as u32));
        batch.set_bytes(4, &(m as u32));
        batch.set_bytes(5, &(k as u32));
        batch.set_bytes(6, &(n as u32));
        batch.dispatch_threads((n, m, b), (n.min(32), m.min(8), 1));
    }

    /// Row-wise argmax over FP32 `[rows, cols]` -> `out_idx[rows]` (`u32`).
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

    /// Fused `SenseVoice` CTC emission log-probabilities for FP32 logits.
    #[allow(clippy::too_many_arguments)]
    pub fn sensevoice_ctc_emissions_f32(
        &self,
        batch: &CommandBatch,
        logits: BufferSlice<'_>,
        cols: BufferSlice<'_>,
        out_f32: BufferSlice<'_>,
        b: usize,
        total_t: usize,
        tag_frames: usize,
        vocab: usize,
        num_cols: usize,
    ) {
        if b == 0 || total_t <= tag_frames || vocab == 0 || num_cols == 0 {
            return;
        }
        let text_t = total_t - tag_frames;
        batch.set_pipeline(&self.sensevoice_ctc_emissions_f32);
        batch.set_slice(0, logits);
        batch.set_slice(1, cols);
        batch.set_slice(2, out_f32);
        batch.set_bytes(3, &(b as u32));
        batch.set_bytes(4, &(total_t as u32));
        batch.set_bytes(5, &(tag_frames as u32));
        batch.set_bytes(6, &(vocab as u32));
        batch.set_bytes(7, &(num_cols as u32));
        batch.dispatch_threadgroups((text_t, b, 1), (128, 1, 1));
    }
}

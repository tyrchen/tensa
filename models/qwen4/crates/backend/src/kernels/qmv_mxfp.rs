//! Quantized GEMV/GEMM, MXFP4/MXFP8, embedding, requantization, and LoRA launchers.

use tensa_core::{
    Backend, BackendError, CommandList, KernelEncoder, QuantView, QuantWeight, Result,
};
use tensa_ops::{InferLoraDownParams, InferLoraUpAddParams};

use super::Qwen4Kernels;
use crate::params::{EmbedParams, LoraParams, MoeParams, RequantParams};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` for an MLX-packed affine weight, picking the
    /// fastest kernel for `m` (matrix-vector at `m == 1`, small-M tiles, matrix-unit GEMM).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] on mismatched buffer sizes or an unsupported
    /// `bits`/`group_size`.
    pub fn qmv_or_qmm(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        self.quant.qmv_or_qmm(batch, x, w, y, m)
    }

    /// Requantizes an affine [`QuantWeight`] on GPU into an [`crate::MxfpWeight`] (`Mxfp4`,
    /// `Mxfp8`, or `Int4Row`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or shape is invalid.
    pub fn requantize_to_mxfp(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        src: &QuantWeight<B>,
        format: crate::MxfpFormat,
    ) -> Result<crate::MxfpWeight<B>> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "requantize_to_mxfp",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.requantize_from_affine(dev, batch, src, format)
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` for an [`crate::MxfpWeightView`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or shape is invalid.
    pub fn mxfp_matmul(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: crate::MxfpWeightView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "mxfp_matmul",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.matmul(batch, x, w, y, m)
    }

    /// Encodes fused `y [M, N] = silu(x @ W_gate^T) * (x @ W_up^T)` for dual MXFP4 weights.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or weights mismatch.
    pub fn mxfp4_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w_gate: crate::MxfpWeightView<'_, B>,
        w_up: crate::MxfpWeightView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "mxfp4_swiglu",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.mxfp4_swiglu(batch, x, w_gate, w_up, y, m)
    }

    /// Requantizes a 3D stacked affine MoE expert weight tensor `[E * rows, K]` directly to
    /// OCP MXFP4 `(w_q [E * rows, K/2], scales [E * rows, K/32])` on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable or shape is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn requantize_moe_raw_to_mxfp4(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        src_w: B::View<'_>,
        src_s: B::View<'_>,
        src_b: B::View<'_>,
        total_rows: u32,
        k: u32,
        bits: u32,
        group_size: u32,
    ) -> Result<(B::Buffer, B::Buffer)> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "requantize_moe_raw_to_mxfp4",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.requantize_moe_raw_to_mxfp4(
            dev, batch, src_w, src_s, src_b, total_rows, k, bits, group_size,
        )
    }

    /// Encodes `S=1` decode MXFP4 MoE `gate+up+SwiGLU` -> barrier -> `down+shared_combine`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_decode_and_combine_mxfp4(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_decode_and_combine_mxfp4",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        mxfp.moe_decode_and_combine_mxfp4(
            batch,
            x,
            top_idx,
            top_weights,
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
            shared_out,
            shared_gate_logit,
            inter_buf,
            out,
            params,
        )
    }

    /// Encodes `S >= 2` grouped MXFP4 MoE (`compact_qmv_mxfp4` for `S <= 16` or M1–M4; Metal 4.1
    /// hardware multi-plane FP4 NAX for `S >= 17`) followed by `moe_combine_shared`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] when MXFP kernels are unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_mxfp4_and_combine(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        down_w: B::View<'_>,
        down_s: B::View<'_>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        inter_buf: B::View<'_>,
        expert_out_buf: B::View<'_>,
        out: B::View<'_>,
        params: MoeParams,
        presorted: bool,
    ) -> Result<()> {
        let Some(mxfp) = &self.mxfp else {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_grouped_mxfp4_and_combine",
                reason: "MXFP kernels unavailable on this backend".to_owned(),
            });
        };
        if !presorted {
            batch.set_kernel(&self.moe_bucket_sort)?;
            batch.set_buffer(0, top_idx)?;
            batch.set_buffer(1, expert_offsets)?;
            batch.set_buffer(2, sorted_slots)?;
            batch.set_bytes(3, &params)?;
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))?;
            batch.barrier()?;
        }
        mxfp.moe_grouped_mxfp4(
            batch,
            x,
            expert_offsets,
            sorted_slots,
            top_weights,
            gate_w,
            gate_s,
            up_w,
            up_s,
            down_w,
            down_s,
            inter_buf,
            expert_out_buf,
            params,
        )?;
        batch.barrier()?;

        batch.set_kernel(&self.moe_combine_shared)?;
        batch.set_buffer(0, expert_out_buf)?;
        batch.set_buffer(1, shared_out)?;
        batch.set_buffer(2, shared_gate_logit)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (d4.min(256), 1, 1))
    }

    /// Encodes affine re-quantization of `params.n` rows from `(src_bits, src_g)` into
    /// `(dst_bits, 64)`, reading `src_*` and writing `dst_*`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn requantize_affine_g64(
        &self,
        batch: &mut B::Batch,
        src_w: B::View<'_>,
        src_s: B::View<'_>,
        src_b: B::View<'_>,
        dst_w: B::View<'_>,
        dst_s: B::View<'_>,
        dst_b: B::View<'_>,
        params: RequantParams,
    ) -> Result<()> {
        batch.set_kernel(&self.requantize)?;
        batch.set_buffer(0, src_w)?;
        batch.set_buffer(1, src_s)?;
        batch.set_buffer(2, src_b)?;
        batch.set_buffer(3, dst_w)?;
        batch.set_buffer(4, dst_s)?;
        batch.set_buffer(5, dst_b)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads(
            (32, (params.k / 64) as usize, params.n as usize),
            (32, 1, 1),
        )
    }

    /// Encodes quantized embedding lookup + 4-stream HC tiling `[S] -> [S, HC * D]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn embedding_tile(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        h_out: B::View<'_>,
        params: EmbedParams,
    ) -> Result<()> {
        batch.set_kernel(&self.embed_tile)?;
        batch.set_buffer(0, token_ids)?;
        batch.set_buffer(1, w_q)?;
        batch.set_buffer(2, scales)?;
        batch.set_buffer(3, biases)?;
        batch.set_buffer(4, h_out)?;
        batch.set_bytes(5, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes Stage 1 of dynamic LoRA hot-mount projection (`mid[S, R] = scale * x[S, K] @
    /// A[R, K]^T`, FP32 accumulation) via `tensa-ops` `SharedInferOps::lora_down`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `tensa-ops` is unavailable or dimensions are zero.
    pub fn lora_project_a_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        a: B::View<'_>,
        mid: B::View<'_>,
        params: LoraParams,
    ) -> Result<()> {
        let Some(ops) = &self.ops else {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_project_a_bf16",
                reason: "LoRA kernels unavailable on this backend".to_owned(),
            });
        };
        if params.s == 0 || params.in_dim == 0 || params.rank == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_project_a_bf16",
                reason: format!(
                    "invalid LoRA A shape s={} in_dim={} rank={}",
                    params.s, params.in_dim, params.rank
                ),
            });
        }
        ops.infer_bf16.lora_down(
            batch,
            x,
            a,
            mid,
            InferLoraDownParams {
                m: params.s,
                k: params.in_dim,
                r: params.rank,
                scale: params.scale,
            },
        )
    }

    /// Encodes Stage 2 of dynamic LoRA hot-mount projection (`y[s, col_offset..+N] += mid[s, :] @
    /// B[N, R]^T`, in-place BF16 add) via `tensa-ops` `SharedInferOps::lora_up_add`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `tensa-ops` is unavailable or output slice
    /// exceeds `out_stride`.
    pub fn lora_add_b_bf16(
        &self,
        batch: &mut B::Batch,
        mid: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        params: LoraParams,
    ) -> Result<()> {
        let Some(ops) = &self.ops else {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_add_b_bf16",
                reason: "LoRA kernels unavailable on this backend".to_owned(),
            });
        };
        if params.s == 0
            || params.rank == 0
            || params.out_dim == 0
            || params.col_offset.saturating_add(params.out_dim) > params.out_stride
        {
            return Err(BackendError::InvalidArgs {
                kernel: "lora_add_b_bf16",
                reason: format!(
                    "invalid LoRA B shape s={} rank={} out_dim={} col_offset={} out_stride={}",
                    params.s, params.rank, params.out_dim, params.col_offset, params.out_stride
                ),
            });
        }
        ops.infer_bf16.lora_up_add(
            batch,
            mid,
            b,
            y,
            InferLoraUpAddParams {
                m: params.s,
                n: params.out_dim,
                r: params.rank,
                out_row_stride: params.out_stride,
                col_offset: params.col_offset,
                col_stride: 1,
            },
        )
    }
}

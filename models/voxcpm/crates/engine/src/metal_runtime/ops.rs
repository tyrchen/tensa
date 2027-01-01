//! High-level safe Metal compute kernel dispatchers for VoxCPM2 (`clade:DES-418`).

use std::sync::Arc;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_ops::SharedBf16Ops;
#[cfg(feature = "cuda")]
use tensa_ops::cuda::SharedBf16Ops;
use tensa_ops::{InferCausalAttnParams, NopeAttnParams, NopeKvAppendParams};

use crate::metal_runtime::{
    MetalError,
    context::{
        BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext, ScratchArena,
    },
    loader::{EmbeddingWeight, LinearWeight, LoraWeights},
};

type Pso = ComputePipeline;

const SPLITKV_NUM_SPLITS: usize = 8;
const SPLITKV_MAX_HEADS: usize = 64;
const SPLITKV_MAX_HEAD_DIM: usize = 256;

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
struct AddScaledF32Params {
    count: u32,
    alpha: f32,
    beta: f32,
}

/// Pre-compiled Metal compute pipelines and safe dispatchers for VoxCPM2 inference.
pub struct MetalOps {
    ctx: Arc<MetalContext>,
    shared: SharedBf16Ops,
    fsq_tanh_round_bf16: Pso,
    masked_blend_bf16: Pso,
    mask_rows_bf16: Pso,
    concat_channels_bf16: Pso,
    prepend_cls_token_bf16: Pso,
    gather_seq_pos_bf16: Pso,
    add_scaled_f32: Pso,
    cfm_cfg_euler_step: Pso,
    assemble_dit_tokens_bf16: Pso,
    slice_seq_tail_bf16: Pso,
    copy_bf16: Pso,
    apply_rope_bf16: Pso,
    kv_append_bf16: Pso,
    split_qkv_rope_bf16: Pso,
    split_qkv_rope_devpos_bf16: Pso,
    dummy_f32_buf: MetalBuffer,
    infer_causal_gqa_attn_bf16: Pso,
    nope_gqa_attn_bf16: Pso,
    nope_splitkv_devlen_pass1_bf16: Pso,
    nope_splitkv_pass2_bf16: Pso,
    splitkv_partial_o: MetalBuffer,
    splitkv_partial_lse: MetalBuffer,
    sdpa_full_bf16: Pso,
}

impl std::fmt::Debug for MetalOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalOps")
            .field("device", &self.ctx.device_name())
            .field("nax", &self.shared.supports_nax())
            .finish()
    }
}

impl MetalOps {
    /// Compiles and caches all core compute pipelines from the embedded AOT `.metallib` and
    /// shared [`tensa_ops::SharedBf16Ops`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if any shader pipeline fails to compile.
    pub fn new(ctx: Arc<MetalContext>) -> Result<Self, MetalError> {
        let shared = ctx.load_shared_bf16_ops()?;
        let shared_ops = ctx.load_shared_ops_library()?;
        Ok(Self {
            fsq_tanh_round_bf16: ctx.pipeline("fsq_tanh_round_bf16")?,
            masked_blend_bf16: ctx.pipeline("masked_blend_bf16")?,
            mask_rows_bf16: ctx.pipeline("mask_rows_bf16")?,
            concat_channels_bf16: shared_ops.pipeline("vbf16_concat_channels_nhwc")?,
            prepend_cls_token_bf16: ctx.pipeline("prepend_cls_token_bf16")?,
            gather_seq_pos_bf16: ctx.pipeline("gather_seq_pos_bf16")?,
            add_scaled_f32: shared_ops.pipeline("add_scaled_f32")?,
            cfm_cfg_euler_step: ctx.pipeline("cfm_cfg_euler_step")?,
            assemble_dit_tokens_bf16: ctx.pipeline("assemble_dit_tokens_bf16")?,
            slice_seq_tail_bf16: ctx.pipeline("slice_seq_tail_bf16")?,
            copy_bf16: shared_ops.pipeline("infer_copy_bf16")?,
            apply_rope_bf16: ctx.pipeline("apply_rope_bf16")?,
            kv_append_bf16: shared_ops.pipeline("nope_kv_append_bf16")?,
            split_qkv_rope_bf16: ctx.pipeline("split_qkv_rope_bf16")?,
            split_qkv_rope_devpos_bf16: ctx.pipeline("split_qkv_rope_devpos_bf16")?,
            dummy_f32_buf: ctx.alloc_buffer(64)?,
            infer_causal_gqa_attn_bf16: shared_ops.pipeline("infer_causal_gqa_attn_bf16")?,
            nope_gqa_attn_bf16: shared_ops.pipeline("nope_gqa_attn_bf16")?,
            nope_splitkv_devlen_pass1_bf16: shared_ops
                .pipeline("nope_gqa_decode_splitkv_devlen_pass1_bf16")?,
            nope_splitkv_pass2_bf16: shared_ops.pipeline("nope_gqa_decode_splitkv_pass2_bf16")?,
            splitkv_partial_o: ctx
                .alloc_buffer(SPLITKV_MAX_HEADS * SPLITKV_NUM_SPLITS * SPLITKV_MAX_HEAD_DIM * 4)?,
            splitkv_partial_lse: ctx
                .alloc_buffer(SPLITKV_MAX_HEADS * SPLITKV_NUM_SPLITS * 2 * 4)?,
            sdpa_full_bf16: ctx.pipeline("sdpa_full_bf16")?,
            ctx,
            shared,
        })
    }

    /// Underlying [`MetalContext`].
    #[must_use]
    pub fn ctx(&self) -> &Arc<MetalContext> {
        &self.ctx
    }

    /// Encodes `y[M, N] = x[M, K] @ W[N, K]^T (+ bias)` for dense BF16 or MLX affine 4/8-bit
    /// weights, automatically choosing GEMV/QMV (`M == 1`), NAX (`M >= 4` on M5+), or Metal 3
    /// GEMM/QMM via [`SharedBf16Ops`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if dimensions or buffer sizes are invalid.
    pub fn linear(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        w: &LinearWeight,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<(), MetalError> {
        let k = w.in_features();
        let n = w.out_features();
        match w {
            LinearWeight::Bf16 { weight, bias, .. } => {
                self.shared
                    .linear_bf16(batch, x, weight, bias.as_ref(), y, m, k, n, true)?;
            }
            LinearWeight::AffineQuantized {
                weight,
                scales,
                biases,
                bias,
                group_size,
                bits,
                ..
            } => {
                let bits_u8 = u8::try_from(*bits)
                    .map_err(|_| MetalError::Shape(format!("unsupported affine bits {bits}")))?;
                self.shared.linear_affine_quantized(
                    batch,
                    x,
                    weight,
                    scales,
                    biases,
                    bias.as_ref(),
                    y,
                    m,
                    k,
                    n,
                    *group_size,
                    bits_u8,
                )?;
            }
        }
        Ok(())
    }

    /// Encodes `y += scale * ((x @ A^T) @ B^T)` for an attached [`LoraWeights`] adapter, using
    /// temporary storage from `arena`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds or arena overflow.
    pub fn add_lora(
        &self,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        lora: &LoraWeights,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("lora.x", x, m, lora.in_features)?;
        check_bf16_bounds("lora.y", y, m, lora.out_features)?;
        if m == 0 || lora.rank == 0 {
            return Ok(());
        }
        let mark = arena.mark();
        let h_bytes = checked_bf16_bytes("lora.h", m, lora.rank)?;
        let d_bytes = checked_bf16_bytes("lora.delta", m, lora.out_features)?;
        let h_slice = arena.alloc_slice(h_bytes)?;
        let d_slice = arena.alloc_slice(d_bytes)?;

        // Down-projection: h[m, rank] = x[m, in] @ A[rank, in]^T
        self.shared.linear_bf16(
            batch,
            x,
            &lora.lora_a,
            None,
            h_slice,
            m,
            lora.in_features,
            lora.rank,
            false,
        )?;

        // Up-projection: delta[m, out] = h[m, rank] @ B[out, rank]^T
        self.shared.linear_bf16(
            batch,
            h_slice,
            &lora.lora_b,
            None,
            d_slice,
            m,
            lora.rank,
            lora.out_features,
            false,
        )?;

        // Accumulate: y += scale * delta
        let count = m
            .checked_mul(lora.out_features)
            .ok_or_else(|| MetalError::Shape("lora element count overflow".to_owned()))?;
        self.add_scaled_bf16(batch, y, d_slice, y, lora.scale, count)?;
        arena.restore(mark);
        Ok(())
    }

    /// Encodes embedding lookup `out[seq_len, embed_dim] = table[ids] * scale`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    pub fn embed_lookup(
        &self,
        batch: &CommandBatch,
        ids: BufferSlice<'_>,
        table: &EmbeddingWeight,
        out: BufferSlice<'_>,
        seq_len: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        let embed_dim = table.embed_dim();
        match table {
            EmbeddingWeight::Bf16 {
                weight, vocab_size, ..
            } => {
                self.shared.embed_lookup_bf16(
                    batch,
                    ids,
                    weight,
                    out,
                    seq_len,
                    embed_dim,
                    *vocab_size,
                    scale,
                )?;
            }
            EmbeddingWeight::AffineQuantized {
                weight,
                scales,
                biases,
                vocab_size,
                group_size,
                bits,
                ..
            } => {
                let bits_u8 = u8::try_from(*bits).map_err(|_| {
                    MetalError::Shape(format!("unsupported embedding affine bits {bits}"))
                })?;
                self.shared.embed_lookup_affine_quantized(
                    batch,
                    ids,
                    weight,
                    scales,
                    biases,
                    out,
                    seq_len,
                    embed_dim,
                    *vocab_size,
                    *group_size,
                    bits_u8,
                    scale,
                )?;
            }
        }
        Ok(())
    }

    /// Encodes per-row RMSNorm `y[rows, d] = weight * rmsnorm(x, eps)`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        weight: &crate::metal_runtime::context::MetalBuffer,
        y: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        self.shared
            .rmsnorm_bf16(batch, x, weight, y, rows, d_dim, eps)?;
        Ok(())
    }

    /// Encodes fused scaled residual add + RMSNorm.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        weight: &crate::metal_runtime::context::MetalBuffer,
        res_out: BufferSlice<'_>,
        norm_out: BufferSlice<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        self.shared.add_rmsnorm_bf16(
            batch, a, b, weight, res_out, norm_out, scale, rows, d_dim, eps,
        )?;
        Ok(())
    }

    /// Encodes fused split SwiGLU from `[rows, 2 * inter]` Gate+Up buffer.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    pub fn swiglu_split_bf16(
        &self,
        batch: &CommandBatch,
        gate_up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        inter: usize,
    ) -> Result<(), MetalError> {
        self.shared
            .swiglu_split_bf16(batch, gate_up, out, rows, inter)?;
        Ok(())
    }

    /// Encodes SwiGLU `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    pub fn swiglu_bf16(
        &self,
        batch: &CommandBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared.swiglu_bf16(batch, gate, up, out, count)?;
        Ok(())
    }

    /// Encodes `out[i] = silu(x[i])`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    pub fn silu_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared.silu_bf16(batch, x, out, count)?;
        Ok(())
    }

    /// Encodes FSQ nonlinearity `out[i] = rint(tanh(x[i]) * scale) / scale`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn fsq_tanh_round_bf16(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        scale: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("fsq.x", x, 1, count)?;
        check_bf16_bounds("fsq.out", out, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("fsq.count", count)?;
        batch.set_pipeline(&self.fsq_tanh_round_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &scale);
        batch.set_bytes(3, &n_u);
        batch.dispatch_threads((count, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes `dst[i] = a[i] + scale * b[i]`.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    pub fn add_scaled_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        scale: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared
            .add_scaled_bf16(batch, a, b, dst, scale, count)?;
        Ok(())
    }

    /// Encodes row-wise masked blend `dst[r, c] = mask_a[r] * a[r, c] + mask_b[r] * b[r, c]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn masked_blend_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        mask_a: BufferSlice<'_>,
        mask_b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("masked_blend.a", a, rows, cols)?;
        check_bf16_bounds("masked_blend.b", b, rows, cols)?;
        check_bf16_bounds("masked_blend.dst", dst, rows, cols)?;
        check_f32_bounds("masked_blend.mask_a", mask_a, rows)?;
        check_f32_bounds("masked_blend.mask_b", mask_b, rows)?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let r_u = to_u32("masked_blend.rows", rows)?;
        let c_u = to_u32("masked_blend.cols", cols)?;
        batch.set_pipeline(&self.masked_blend_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, mask_a);
        batch.set_slice(3, mask_b);
        batch.set_slice(4, dst);
        batch.set_bytes(5, &r_u);
        batch.set_bytes(6, &c_u);
        batch.dispatch_threads((cols, rows, 1), (64, 4, 1));
        Ok(())
    }

    /// Encodes row-wise mask `dst[r, c] = mask[r] * a[r, c]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn mask_rows_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        mask: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("mask_rows.a", a, rows, cols)?;
        check_bf16_bounds("mask_rows.dst", dst, rows, cols)?;
        check_f32_bounds("mask_rows.mask", mask, rows)?;
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let r_u = to_u32("mask_rows.rows", rows)?;
        let c_u = to_u32("mask_rows.cols", cols)?;
        batch.set_pipeline(&self.mask_rows_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, mask);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &r_u);
        batch.set_bytes(4, &c_u);
        batch.dispatch_threads((cols, rows, 1), (64, 4, 1));
        Ok(())
    }

    /// Concatenates `a[rows, d1]` and `b[rows, d2]` along the last axis into `dst[rows, d1+d2]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_last_dim_bf16(
        &self,
        batch: &CommandBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
        d1: usize,
        d2: usize,
    ) -> Result<(), MetalError> {
        let total = d1
            .checked_add(d2)
            .ok_or_else(|| MetalError::Shape("concat_last_dim overflow".to_owned()))?;
        check_bf16_bounds("concat.a", a, rows, d1)?;
        check_bf16_bounds("concat.b", b, rows, d2)?;
        check_bf16_bounds("concat.dst", dst, rows, total)?;
        if rows == 0 || total == 0 {
            return Ok(());
        }
        let params = Vbf16ConcatParams {
            batch: 1,
            c_a: to_u32("concat.d1", d1)?,
            c_b: to_u32("concat.d2", d2)?,
            hw: to_u32("concat.rows", rows)?,
            beta_a: 0.0,
            beta_b: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_pipeline(&self.concat_channels_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((total, rows, 1), (64, 4, 1));
        Ok(())
    }

    /// Prepends `cls_tok[hidden]` to each of `batch` body sequences `[batch, body_len, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn prepend_cls_token_bf16(
        &self,
        batch_enc: &CommandBatch,
        cls_tok: &MetalBuffer,
        body: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        body_len: usize,
        hidden: usize,
    ) -> Result<(), MetalError> {
        let b_in = batch
            .checked_mul(body_len)
            .ok_or_else(|| MetalError::Shape("prepend_cls overflow".to_owned()))?;
        let b_out = batch
            .checked_mul(body_len + 1)
            .ok_or_else(|| MetalError::Shape("prepend_cls out overflow".to_owned()))?;
        check_bf16_bounds("prepend_cls.body", body, b_in, hidden)?;
        check_bf16_bounds("prepend_cls.dst", dst, b_out, hidden)?;
        if batch == 0 || hidden == 0 {
            return Ok(());
        }
        let b_u = to_u32("prepend_cls.batch", batch)?;
        let l_u = to_u32("prepend_cls.body_len", body_len)?;
        let h_u = to_u32("prepend_cls.hidden", hidden)?;
        batch_enc.set_pipeline(&self.prepend_cls_token_bf16);
        batch_enc.set_buffer(0, cls_tok, 0);
        batch_enc.set_slice(1, body);
        batch_enc.set_slice(2, dst);
        batch_enc.set_bytes(3, &b_u);
        batch_enc.set_bytes(4, &l_u);
        batch_enc.set_bytes(5, &h_u);
        batch_enc.dispatch_threads((hidden, body_len + 1, batch), (64, 4, 1));
        Ok(())
    }

    /// Extracts position `pos_idx` from `[batch, seq_len, hidden]` -> `[batch, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_seq_pos_bf16(
        &self,
        batch_enc: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        seq_len: usize,
        hidden: usize,
        pos_idx: usize,
    ) -> Result<(), MetalError> {
        if pos_idx >= seq_len {
            return Err(MetalError::Shape(format!(
                "gather_seq_pos: pos_idx {pos_idx} >= seq_len {seq_len}"
            )));
        }
        let b_in = batch
            .checked_mul(seq_len)
            .ok_or_else(|| MetalError::Shape("gather_seq_pos overflow".to_owned()))?;
        check_bf16_bounds("gather_seq_pos.src", src, b_in, hidden)?;
        check_bf16_bounds("gather_seq_pos.dst", dst, batch, hidden)?;
        if batch == 0 || hidden == 0 {
            return Ok(());
        }
        let b_u = to_u32("gather.batch", batch)?;
        let l_u = to_u32("gather.seq_len", seq_len)?;
        let h_u = to_u32("gather.hidden", hidden)?;
        let p_u = to_u32("gather.pos_idx", pos_idx)?;
        batch_enc.set_pipeline(&self.gather_seq_pos_bf16);
        batch_enc.set_slice(0, src);
        batch_enc.set_slice(1, dst);
        batch_enc.set_bytes(2, &b_u);
        batch_enc.set_bytes(3, &l_u);
        batch_enc.set_bytes(4, &h_u);
        batch_enc.set_bytes(5, &p_u);
        batch_enc.dispatch_threads((hidden, batch, 1), (64, 4, 1));
        Ok(())
    }

    /// Casts F32 buffer to BF16.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    pub fn f32_to_bf16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared.f32_to_bf16(batch, src, dst, count)?;
        Ok(())
    }

    /// Casts BF16 buffer to F32.
    ///
    /// # Errors
    /// Returns [`MetalError`] on bounds mismatch.
    pub fn bf16_to_f32(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        self.shared.bf16_to_f32(batch, src, dst, count)?;
        Ok(())
    }

    /// Applies an in-place F32 Euler step `x[i] -= dt * v[i]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn f32_euler_step(
        &self,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        v: BufferSlice<'_>,
        dt: f32,
        count: usize,
    ) -> Result<(), MetalError> {
        check_f32_bounds("f32_euler_step.x", x, count)?;
        check_f32_bounds("f32_euler_step.v", v, count)?;
        if count == 0 {
            return Ok(());
        }
        let params = AddScaledF32Params {
            count: to_u32("f32_euler_step.count", count)?,
            alpha: -dt,
            beta: 1.0,
        };
        batch.set_pipeline(&self.add_scaled_f32);
        batch.set_slice(0, v);
        batch.set_slice(1, x);
        batch.set_slice(2, x);
        batch.set_bytes(3, &params);
        batch.dispatch_threads((count, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Fused CFG / CFG-Zero\* guidance + F32 Euler update `x -= dt * guided`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn cfm_cfg_euler_step(
        &self,
        batch_enc: &CommandBatch,
        x_f32: BufferSlice<'_>,
        pos_bf16: BufferSlice<'_>,
        neg_bf16: BufferSlice<'_>,
        batch: usize,
        count_per_batch: usize,
        cfg_value: f32,
        dt: f32,
        use_cfg_zero_star: bool,
    ) -> Result<(), MetalError> {
        let total = batch
            .checked_mul(count_per_batch)
            .ok_or_else(|| MetalError::Shape("cfm_cfg_euler_step overflow".to_owned()))?;
        check_f32_bounds("cfm_cfg.x", x_f32, total)?;
        check_bf16_bounds("cfm_cfg.pos", pos_bf16, batch, count_per_batch)?;
        check_bf16_bounds("cfm_cfg.neg", neg_bf16, batch, count_per_batch)?;
        if batch == 0 || count_per_batch == 0 {
            return Ok(());
        }
        let c_u = to_u32("cfm_cfg.count_per_batch", count_per_batch)?;
        let zs_u: u32 = u32::from(use_cfg_zero_star);
        batch_enc.set_pipeline(&self.cfm_cfg_euler_step);
        batch_enc.set_slice(0, x_f32);
        batch_enc.set_slice(1, pos_bf16);
        batch_enc.set_slice(2, neg_bf16);
        batch_enc.set_bytes(3, &c_u);
        batch_enc.set_bytes(4, &cfg_value);
        batch_enc.set_bytes(5, &dt);
        batch_enc.set_bytes(6, &zs_u);
        batch_enc.dispatch_threadgroups((batch, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Assembles `LocDiT V2` input sequence `[batch, num_mu + 1 + prefix_len + x_len, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_dit_tokens_bf16(
        &self,
        batch_enc: &CommandBatch,
        mu: BufferSlice<'_>,
        t_comb: BufferSlice<'_>,
        cond_proj: BufferSlice<'_>,
        x_proj: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        num_mu: usize,
        prefix_len: usize,
        x_len: usize,
        hidden: usize,
    ) -> Result<(), MetalError> {
        let total = num_mu + 1 + prefix_len + x_len;
        check_bf16_bounds("dit_asm.mu", mu, num_mu, hidden)?;
        check_bf16_bounds("dit_asm.t", t_comb, 1, hidden)?;
        check_bf16_bounds("dit_asm.cond", cond_proj, prefix_len, hidden)?;
        check_bf16_bounds("dit_asm.x", x_proj, x_len, hidden)?;
        check_bf16_bounds("dit_asm.dst", dst, batch * total, hidden)?;
        let b_u = to_u32("dit_asm.batch", batch)?;
        let nm_u = to_u32("dit_asm.num_mu", num_mu)?;
        let pl_u = to_u32("dit_asm.prefix_len", prefix_len)?;
        let xl_u = to_u32("dit_asm.x_len", x_len)?;
        let h_u = to_u32("dit_asm.hidden", hidden)?;
        batch_enc.set_pipeline(&self.assemble_dit_tokens_bf16);
        batch_enc.set_slice(0, mu);
        batch_enc.set_slice(1, t_comb);
        batch_enc.set_slice(2, cond_proj);
        batch_enc.set_slice(3, x_proj);
        batch_enc.set_slice(4, dst);
        batch_enc.set_bytes(5, &b_u);
        batch_enc.set_bytes(6, &nm_u);
        batch_enc.set_bytes(7, &pl_u);
        batch_enc.set_bytes(8, &xl_u);
        batch_enc.set_bytes(9, &h_u);
        batch_enc.dispatch_threads((hidden, total, batch), (64, 4, 1));
        Ok(())
    }

    /// Slices `[start_pos .. start_pos + take_len)` per batch item from `[batch, seq_len, hidden]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_seq_tail_bf16(
        &self,
        batch_enc: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        batch: usize,
        seq_len: usize,
        start_pos: usize,
        take_len: usize,
        hidden: usize,
    ) -> Result<(), MetalError> {
        if start_pos + take_len > seq_len {
            return Err(MetalError::Shape(format!(
                "slice_seq_tail out of bounds: {start_pos}+{take_len} > {seq_len}"
            )));
        }
        check_bf16_bounds("slice_tail.src", src, batch * seq_len, hidden)?;
        check_bf16_bounds("slice_tail.dst", dst, batch * take_len, hidden)?;
        let b_u = to_u32("slice_tail.batch", batch)?;
        let l_u = to_u32("slice_tail.seq_len", seq_len)?;
        let s_u = to_u32("slice_tail.start_pos", start_pos)?;
        let t_u = to_u32("slice_tail.take_len", take_len)?;
        let h_u = to_u32("slice_tail.hidden", hidden)?;
        batch_enc.set_pipeline(&self.slice_seq_tail_bf16);
        batch_enc.set_slice(0, src);
        batch_enc.set_slice(1, dst);
        batch_enc.set_bytes(2, &b_u);
        batch_enc.set_bytes(3, &l_u);
        batch_enc.set_bytes(4, &s_u);
        batch_enc.set_bytes(5, &t_u);
        batch_enc.set_bytes(6, &h_u);
        batch_enc.dispatch_threads((hidden, take_len, batch), (64, 4, 1));
        Ok(())
    }

    /// Elementwise BF16 buffer copy (`dst[0..count] = src[0..count]`), keeping device buffer
    /// addresses constant across steps for single-variant CUDA Graph capture.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    pub fn copy_bf16(
        &self,
        batch: &CommandBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("copy_bf16.src", src, 1, count)?;
        check_bf16_bounds("copy_bf16.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("copy_bf16.count", count)?;
        batch.set_pipeline(&self.copy_bf16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Applies precomputed LongRoPE `(cos_table, sin_table)` in-place to `x[batch, seq_len,
    /// num_heads, head_dim]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch or odd `head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope_bf16(
        &self,
        batch_enc: &CommandBatch,
        x: BufferSlice<'_>,
        cos_table: &MetalBuffer,
        sin_table: &MetalBuffer,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Result<(), MetalError> {
        if !head_dim.is_multiple_of(2) || head_dim == 0 {
            return Err(MetalError::Shape(format!(
                "apply_rope head_dim must be non-zero even, got {head_dim}"
            )));
        }
        let bl = batch
            .checked_mul(seq_len)
            .ok_or_else(|| MetalError::Shape("apply_rope bl overflow".to_owned()))?;
        let hd = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| MetalError::Shape("apply_rope hd overflow".to_owned()))?;
        check_bf16_bounds("apply_rope.x", x, bl, hd)?;
        if bl == 0 || num_heads == 0 {
            return Ok(());
        }
        let need_table_bytes = pos_offset
            .checked_add(seq_len)
            .and_then(|rows| rows.checked_mul(head_dim))
            .and_then(|elems| elems.checked_mul(4))
            .ok_or_else(|| MetalError::Shape("apply_rope table byte size overflow".to_owned()))?;
        if cos_table.byte_len() < need_table_bytes || sin_table.byte_len() < need_table_bytes {
            return Err(MetalError::Shape(format!(
                "apply_rope cos/sin table too small (cos={}, sin={}, need={need_table_bytes})",
                cos_table.byte_len(),
                sin_table.byte_len()
            )));
        }
        let l_u = to_u32("rope.seq_len", seq_len)?;
        let h_u = to_u32("rope.num_heads", num_heads)?;
        let d_u = to_u32("rope.head_dim", head_dim)?;
        let off_u = to_u32("rope.pos_offset", pos_offset)?;
        batch_enc.set_pipeline(&self.apply_rope_bf16);
        batch_enc.set_slice(0, x);
        batch_enc.set_buffer(1, cos_table, 0);
        batch_enc.set_buffer(2, sin_table, 0);
        batch_enc.set_bytes(3, &l_u);
        batch_enc.set_bytes(4, &h_u);
        batch_enc.set_bytes(5, &d_u);
        batch_enc.set_bytes(6, &off_u);
        batch_enc.dispatch_threads((head_dim / 2, num_heads, bl), (32, 4, 1));
        Ok(())
    }

    /// Writes `k_in[seq_len, kv_stride]` and `v_in[seq_len, kv_stride]` into `k_cache`/`v_cache`
    /// starting at `pos_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write_bf16(
        &self,
        batch: &CommandBatch,
        k_in: BufferSlice<'_>,
        v_in: BufferSlice<'_>,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        seq_len: usize,
        kv_stride: usize,
        pos_offset: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("kv_write.k_in", k_in, seq_len, kv_stride)?;
        check_bf16_bounds("kv_write.v_in", v_in, seq_len, kv_stride)?;
        let end_rows = pos_offset
            .checked_add(seq_len)
            .ok_or_else(|| MetalError::Shape("kv_write pos_offset overflow".to_owned()))?;
        let need_cache = checked_bf16_bytes("kv_write.cache", end_rows, kv_stride)?;
        if k_cache.byte_len() < need_cache || v_cache.byte_len() < need_cache {
            return Err(MetalError::Shape(format!(
                "KV cache capacity too small: need {need_cache} bytes, have k={} v={}",
                k_cache.byte_len(),
                v_cache.byte_len()
            )));
        }
        if seq_len == 0 || kv_stride == 0 {
            return Ok(());
        }
        let params = NopeKvAppendParams {
            n_kv_heads: 1,
            head_dim: to_u32("kv_write.kv_stride", kv_stride)?,
            num_tokens: to_u32("kv_write.seq_len", seq_len)?,
            start_pos: to_u32("kv_write.pos_offset", pos_offset)?,
            capacity: to_u32("kv_write.capacity", end_rows)?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        batch.set_pipeline(&self.kv_append_bf16);
        batch.set_slice(0, k_in);
        batch.set_slice(1, v_in);
        batch.set_buffer(2, k_cache, 0);
        batch.set_buffer(3, v_cache, 0);
        batch.set_bytes(4, &params);
        batch.dispatch_threads((kv_stride, seq_len, 1), (64, 4, 1));
        Ok(())
    }

    /// Splits fused `qkv[batch * seq_len, (num_heads + 2*num_kv_heads) * head_dim]` into `q_out`,
    /// `k_dst[kv_pos_offset..]`, and `v_dst[kv_pos_offset..]`, optionally applying LongRoPE to
    /// `Q` and `K` in the same kernel.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch or odd `head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_rope_bf16(
        &self,
        batch_enc: &CommandBatch,
        qkv: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_dst: BufferSlice<'_>,
        v_dst: BufferSlice<'_>,
        rope: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_pos_offset: usize,
    ) -> Result<(), MetalError> {
        if !head_dim.is_multiple_of(2) || head_dim == 0 {
            return Err(MetalError::Shape(format!(
                "split_qkv_rope head_dim must be non-zero even, got {head_dim}"
            )));
        }
        let bl = batch
            .checked_mul(seq_len)
            .ok_or_else(|| MetalError::Shape("split_qkv_rope bl overflow".to_owned()))?;
        let total_heads = num_heads + 2 * num_kv_heads;
        check_bf16_bounds("split_qkv.qkv", qkv, bl, total_heads * head_dim)?;
        check_bf16_bounds("split_qkv.q", q_out, bl, num_heads * head_dim)?;
        check_bf16_bounds(
            "split_qkv.k",
            k_dst,
            kv_pos_offset + bl,
            num_kv_heads * head_dim,
        )?;
        check_bf16_bounds(
            "split_qkv.v",
            v_dst,
            kv_pos_offset + bl,
            num_kv_heads * head_dim,
        )?;
        if bl == 0 || total_heads == 0 {
            return Ok(());
        }
        let (cos_buf, sin_buf, rope_off, apply_rope) = match rope {
            Some((c, s, off)) => (c, s, off, 1u32),
            None => (&self.dummy_f32_buf, &self.dummy_f32_buf, 0usize, 0u32),
        };
        let l_u = to_u32("split_qkv.seq_len", seq_len)?;
        let h_u = to_u32("split_qkv.num_heads", num_heads)?;
        let kh_u = to_u32("split_qkv.num_kv_heads", num_kv_heads)?;
        let d_u = to_u32("split_qkv.head_dim", head_dim)?;
        let ro_u = to_u32("split_qkv.rope_offset", rope_off)?;
        let kvo_u = to_u32("split_qkv.kv_pos_offset", kv_pos_offset)?;
        batch_enc.set_pipeline(&self.split_qkv_rope_bf16);
        batch_enc.set_slice(0, qkv);
        batch_enc.set_slice(1, q_out);
        batch_enc.set_slice(2, k_dst);
        batch_enc.set_slice(3, v_dst);
        batch_enc.set_buffer(4, cos_buf, 0);
        batch_enc.set_buffer(5, sin_buf, 0);
        batch_enc.set_bytes(6, &l_u);
        batch_enc.set_bytes(7, &h_u);
        batch_enc.set_bytes(8, &kh_u);
        batch_enc.set_bytes(9, &d_u);
        batch_enc.set_bytes(10, &ro_u);
        batch_enc.set_bytes(11, &kvo_u);
        batch_enc.set_bytes(12, &apply_rope);
        batch_enc.dispatch_threads((head_dim / 2, total_heads, bl), (32, 4, 1));
        Ok(())
    }

    /// Graph-invariant fused QKV split + LongRoPE + KV cache write reading `pos_offset` from
    /// device buffer `pos_dev[0]` (zero scalar param updates per decode step).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch or odd `head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_rope_devpos_bf16(
        &self,
        batch_enc: &CommandBatch,
        qkv: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_dst: BufferSlice<'_>,
        v_dst: BufferSlice<'_>,
        rope: Option<(&MetalBuffer, &MetalBuffer)>,
        pos_dev: &MetalBuffer,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        if !head_dim.is_multiple_of(2) || head_dim == 0 {
            return Err(MetalError::Shape(format!(
                "split_qkv_rope_devpos head_dim must be non-zero even, got {head_dim}"
            )));
        }
        let bl = batch
            .checked_mul(seq_len)
            .ok_or_else(|| MetalError::Shape("split_qkv_rope_devpos bl overflow".to_owned()))?;
        let total_heads = num_heads + 2 * num_kv_heads;
        check_bf16_bounds("split_qkv_devpos.qkv", qkv, bl, total_heads * head_dim)?;
        check_bf16_bounds("split_qkv_devpos.q", q_out, bl, num_heads * head_dim)?;
        if bl == 0 || total_heads == 0 {
            return Ok(());
        }
        let (cos_buf, sin_buf, apply_rope) = match rope {
            Some((c, s)) => (c, s, 1u32),
            None => (&self.dummy_f32_buf, &self.dummy_f32_buf, 0u32),
        };
        let l_u = to_u32("split_qkv_devpos.seq_len", seq_len)?;
        let h_u = to_u32("split_qkv_devpos.num_heads", num_heads)?;
        let kh_u = to_u32("split_qkv_devpos.num_kv_heads", num_kv_heads)?;
        let d_u = to_u32("split_qkv_devpos.head_dim", head_dim)?;
        batch_enc.set_pipeline(&self.split_qkv_rope_devpos_bf16);
        batch_enc.set_slice(0, qkv);
        batch_enc.set_slice(1, q_out);
        batch_enc.set_slice(2, k_dst);
        batch_enc.set_slice(3, v_dst);
        batch_enc.set_buffer(4, cos_buf, 0);
        batch_enc.set_buffer(5, sin_buf, 0);
        batch_enc.set_bytes(6, &l_u);
        batch_enc.set_bytes(7, &h_u);
        batch_enc.set_bytes(8, &kh_u);
        batch_enc.set_bytes(9, &d_u);
        batch_enc.set_buffer(10, pos_dev, 0);
        batch_enc.set_bytes(11, &apply_rope);
        batch_enc.dispatch_threads((head_dim / 2, total_heads, bl), (32, 4, 1));
        Ok(())
    }

    /// Encodes causal GQA SDPA (`B == 1`) against pre-allocated KV caches.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer sizes are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal_gqa_bf16(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: BufferSlice<'_>,
        l_q: usize,
        total_kv_len: usize,
        q_offset: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        if head_dim == 0
            || head_dim > 256
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(MetalError::Shape(format!(
                "invalid SDPA heads/dim: H={num_heads}, H_kv={num_kv_heads}, D={head_dim}"
            )));
        }
        let q_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| MetalError::Shape("sdpa q_stride overflow".to_owned()))?;
        let kv_stride = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| MetalError::Shape("sdpa kv_stride overflow".to_owned()))?;
        check_bf16_bounds("sdpa_causal.q", q, l_q, q_stride)?;
        check_bf16_bounds("sdpa_causal.out", out, l_q, q_stride)?;
        let kv_need = checked_bf16_bytes("sdpa_causal.kv", total_kv_len, kv_stride)?;
        if k_cache.byte_len() < kv_need || v_cache.byte_len() < kv_need {
            return Err(MetalError::Shape(format!(
                "sdpa_causal KV cache too small: need {kv_need}"
            )));
        }
        if l_q == 0 || total_kv_len == 0 {
            return Ok(());
        }
        if q_offset
            .checked_add(l_q)
            .is_some_and(|end| end <= total_kv_len)
            && head_dim <= 128
            && head_dim.is_multiple_of(4)
        {
            let params = InferCausalAttnParams {
                m: to_u32("sdpa.l_q", l_q)?,
                n_heads: to_u32("sdpa.num_heads", num_heads)?,
                n_kv: to_u32("sdpa.num_kv_heads", num_kv_heads)?,
                head_dim: to_u32("sdpa.head_dim", head_dim)?,
                start_pos: to_u32("sdpa.q_offset", q_offset)?,
                scale,
            };
            batch.set_pipeline(&self.infer_causal_gqa_attn_bf16);
            batch.set_slice(0, q);
            batch.set_buffer(1, k_cache, 0);
            batch.set_buffer(2, v_cache, 0);
            batch.set_slice(3, out);
            batch.set_bytes(4, &params);
            batch.dispatch_threadgroups((num_heads, l_q, 1), (128, 1, 1));
        } else {
            let params = NopeAttnParams {
                q_len: to_u32("sdpa.l_q", l_q)?,
                kv_len: to_u32("sdpa.total_kv_len", total_kv_len)?,
                start_pos: to_u32("sdpa.q_offset", q_offset)?,
                n_heads: to_u32("sdpa.num_heads", num_heads)?,
                n_kv_heads: to_u32("sdpa.num_kv_heads", num_kv_heads)?,
                head_dim: to_u32("sdpa.head_dim", head_dim)?,
                scale,
                num_splits: 1,
                group_size: 0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            };
            let gqa = num_heads / num_kv_heads;
            let g_blocks = gqa.div_ceil(16);
            batch.set_pipeline(&self.nope_gqa_attn_bf16);
            batch.set_slice(0, q);
            batch.set_buffer(1, k_cache, 0);
            batch.set_buffer(2, v_cache, 0);
            batch.set_slice(3, out);
            batch.set_bytes(4, &params);
            batch.dispatch_threadgroups((num_kv_heads * g_blocks, l_q, 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Graph-invariant causal GQA SDPA (`B == 1`, `l_q == 1`) reading `total_kv_len` from device
    /// buffer `kv_len_dev[0]` via 8-way Split-KV FlashDecoding (zero scalar param updates per
    /// step).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer sizes are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal_gqa_devlen_bf16(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: BufferSlice<'_>,
        kv_len_dev: &MetalBuffer,
        _pos_dev: &MetalBuffer,
        l_q: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        if head_dim == 0
            || head_dim > SPLITKV_MAX_HEAD_DIM
            || num_heads > SPLITKV_MAX_HEADS
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(MetalError::Shape(format!(
                "invalid SDPA devlen heads/dim: H={num_heads}, H_kv={num_kv_heads}, D={head_dim}"
            )));
        }
        let q_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| MetalError::Shape("sdpa_devlen q_stride overflow".to_owned()))?;
        check_bf16_bounds("sdpa_causal_devlen.q", q, l_q, q_stride)?;
        check_bf16_bounds("sdpa_causal_devlen.out", out, l_q, q_stride)?;
        if l_q == 0 {
            return Ok(());
        }
        if l_q != 1 {
            return Err(MetalError::Shape(format!(
                "sdpa_causal_gqa_devlen_bf16 requires l_q == 1, got {l_q}"
            )));
        }
        let params = NopeAttnParams {
            q_len: 1,
            kv_len: 0,
            start_pos: 0,
            n_heads: to_u32("sdpa_devlen.num_heads", num_heads)?,
            n_kv_heads: to_u32("sdpa_devlen.num_kv_heads", num_kv_heads)?,
            head_dim: to_u32("sdpa_devlen.head_dim", head_dim)?,
            scale,
            num_splits: SPLITKV_NUM_SPLITS as u32,
            group_size: 0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        batch.set_pipeline(&self.nope_splitkv_devlen_pass1_bf16);
        batch.set_slice(0, q);
        batch.set_buffer(1, k_cache, 0);
        batch.set_buffer(2, v_cache, 0);
        batch.set_buffer(3, &self.splitkv_partial_o, 0);
        batch.set_buffer(4, &self.splitkv_partial_lse, 0);
        batch.set_buffer(5, kv_len_dev, 0);
        batch.set_bytes(6, &params);
        batch.dispatch_threadgroups((num_heads, SPLITKV_NUM_SPLITS, 1), (32, 1, 1));

        batch.set_pipeline(&self.nope_splitkv_pass2_bf16);
        batch.set_buffer(0, &self.splitkv_partial_o, 0);
        batch.set_buffer(1, &self.splitkv_partial_lse, 0);
        batch.set_slice(2, out);
        batch.set_bytes(3, &params);
        batch.dispatch_threadgroups((num_heads, 1, 1), (32, 1, 1));
        Ok(())
    }

    /// Encodes non-causal bidirectional GQA/MHA SDPA for batched `[batch, seq_len, H, D]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer sizes are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_full_bf16(
        &self,
        batch_enc: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        if head_dim == 0
            || head_dim > 256
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(MetalError::Shape(format!(
                "invalid sdpa_full heads/dim: H={num_heads}, H_kv={num_kv_heads}, D={head_dim}"
            )));
        }
        let bl = batch
            .checked_mul(seq_len)
            .ok_or_else(|| MetalError::Shape("sdpa_full bl overflow".to_owned()))?;
        let q_stride = num_heads
            .checked_mul(head_dim)
            .ok_or_else(|| MetalError::Shape("sdpa_full q_stride overflow".to_owned()))?;
        let kv_stride = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(|| MetalError::Shape("sdpa_full kv_stride overflow".to_owned()))?;
        check_bf16_bounds("sdpa_full.q", q, bl, q_stride)?;
        check_bf16_bounds("sdpa_full.k", k, bl, kv_stride)?;
        check_bf16_bounds("sdpa_full.v", v, bl, kv_stride)?;
        check_bf16_bounds("sdpa_full.out", out, bl, q_stride)?;
        if bl == 0 {
            return Ok(());
        }
        let b_u = to_u32("sdpa_full.batch", batch)?;
        let l_u = to_u32("sdpa_full.seq_len", seq_len)?;
        let nh_u = to_u32("sdpa_full.num_heads", num_heads)?;
        let nkv_u = to_u32("sdpa_full.num_kv_heads", num_kv_heads)?;
        let hd_u = to_u32("sdpa_full.head_dim", head_dim)?;
        batch_enc.set_pipeline(&self.sdpa_full_bf16);
        batch_enc.set_slice(0, q);
        batch_enc.set_slice(1, k);
        batch_enc.set_slice(2, v);
        batch_enc.set_slice(3, out);
        batch_enc.set_bytes(4, &b_u);
        batch_enc.set_bytes(5, &l_u);
        batch_enc.set_bytes(6, &nh_u);
        batch_enc.set_bytes(7, &nkv_u);
        batch_enc.set_bytes(8, &hd_u);
        batch_enc.set_bytes(9, &scale);
        batch_enc.dispatch_threadgroups((num_heads, seq_len, batch), (32, 1, 1));
        Ok(())
    }
}

fn to_u32(label: &str, v: usize) -> Result<u32, MetalError> {
    u32::try_from(v).map_err(|_| MetalError::Shape(format!("{label} ({v}) exceeds u32::MAX")))
}

fn checked_bf16_bytes(label: &str, rows: usize, cols: usize) -> Result<usize, MetalError> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| MetalError::Shape(format!("{label} byte size overflow ({rows}x{cols})")))
}

fn check_bf16_bounds(
    label: &str,
    slice: BufferSlice<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    if !slice.offset().is_multiple_of(2) {
        return Err(MetalError::Shape(format!(
            "{label}: bf16 slice offset {} is not 2-byte aligned",
            slice.offset()
        )));
    }
    let need = checked_bf16_bytes(label, rows, cols)?;
    if slice.len() < need {
        return Err(MetalError::Shape(format!(
            "{label}: buffer too small ({} < {need} bytes for {rows}x{cols} bf16)",
            slice.len()
        )));
    }
    Ok(())
}

fn check_f32_bounds(label: &str, slice: BufferSlice<'_>, count: usize) -> Result<(), MetalError> {
    if !slice.offset().is_multiple_of(4) {
        return Err(MetalError::Shape(format!(
            "{label}: f32 slice offset {} is not 4-byte aligned",
            slice.offset()
        )));
    }
    let need = count
        .checked_mul(4)
        .ok_or_else(|| MetalError::Shape(format!("{label} f32 byte size overflow")))?;
    if slice.len() < need {
        return Err(MetalError::Shape(format!(
            "{label}: buffer too small ({} < {need} bytes for {count} f32)",
            slice.len()
        )));
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use half::bf16;

    use super::*;

    fn det_vec(len: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = 0x517c_c1b7_2722_0a95_u64 ^ seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn to_bf16(vals: &[f32]) -> Vec<bf16> {
        vals.iter().map(|&v| bf16::from_f32(v)).collect()
    }

    fn run_dense_gemm_test(ops: &MetalOps, m: usize, k: usize, n: usize) {
        let ctx = ops.ctx();
        let x_f = det_vec(m * k, 0.5, 1);
        let w_f = det_vec(n * k, 0.5, 2);
        let b_f = det_vec(n, 0.2, 3);

        let x_b = to_bf16(&x_f);
        let w_b = to_bf16(&w_f);
        let b_b = to_bf16(&b_f);

        let x_buf = ctx.buffer_from_slice(&x_b).expect("x buf");
        let w_buf = ctx.buffer_from_slice(&w_b).expect("w buf");
        let b_buf = ctx.buffer_from_slice(&b_b).expect("b buf");
        let y_buf = ctx.alloc_buffer(m * n * 2).expect("y buf");

        let lw = LinearWeight::Bf16 {
            weight: w_buf,
            bias: Some(b_buf),
            in_features: k,
            out_features: n,
        };
        let batch = ctx.begin_batch().expect("batch");
        ops.linear(&batch, x_buf.as_slice(), &lw, y_buf.as_slice(), m)
            .expect("linear");
        batch.commit_and_wait().expect("commit");

        let got = y_buf.read_vec::<bf16>(0, m * n).expect("read");
        let mut max_err = 0.0_f32;
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    acc += x_b[r * k + kk].to_f32() * w_b[c * k + kk].to_f32();
                }
                acc += b_b[c].to_f32();
                let err = (got[r * n + c].to_f32() - acc).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(
            max_err < 0.05,
            "bf16 linear M={m} K={k} N={n} max_err={max_err}"
        );
    }

    #[test]
    fn test_should_match_cpu_for_bf16_gemv_gemm_and_nax() {
        let contexts = [
            MetalContext::new().expect("default metal ctx"),
            MetalContext::new_metal3().expect("metal3 ctx"),
            MetalContext::new_metal2().expect("metal2 ctx"),
        ];
        for ctx in contexts {
            let ops = MetalOps::new(Arc::new(ctx)).expect("ops");
            run_dense_gemm_test(&ops, 1, 128, 64);
            run_dense_gemm_test(&ops, 2, 128, 64);
            run_dense_gemm_test(&ops, 4, 128, 64);
            run_dense_gemm_test(&ops, 37, 128, 70);
            // Odd non-multiple-of-32 K dimension verifies scalar edge fallback in tiled GEMM.
            run_dense_gemm_test(&ops, 19, 45, 37);
        }
    }

    #[test]
    fn test_should_match_cpu_for_affine_q8_and_q4_across_m_regimes() {
        let contexts = [
            ("default", MetalContext::new().expect("default")),
            ("metal3", MetalContext::new_metal3().expect("m3")),
            ("metal2", MetalContext::new_metal2().expect("m2")),
        ];
        for (label, raw_ctx) in contexts {
            let ctx = Arc::new(raw_ctx);
            let ops = MetalOps::new(ctx.clone()).expect("ops");

            for (bits, group_size) in [(8usize, 64usize), (4usize, 64usize), (8usize, 32usize)] {
                for m in [1usize, 2, 5, 36] {
                    let k = 128;
                    let n = 40;
                    let n_groups = k / group_size;
                    let x_b = to_bf16(&det_vec(m * k, 0.5, 10));
                    let scales_b = to_bf16(&det_vec(n * n_groups, 0.05, 11));
                    let biases_b = to_bf16(&det_vec(n * n_groups, 0.2, 12));
                    let bias_b = to_bf16(&det_vec(n, 0.1, 13));

                    let packed_cols = (k * bits) / 8;
                    let mut wq = vec![0u8; n * packed_cols];
                    let mut raw_q = vec![0u8; n * k];
                    let mask = if bits == 8 { 0xFFu8 } else { 0x0Fu8 };
                    for row in 0..n {
                        for col in 0..k {
                            let v = ((row * 17 + col * 31 + 7) as u8) & mask;
                            raw_q[row * k + col] = v;
                            if bits == 8 {
                                wq[row * packed_cols + col] = v;
                            } else if col % 2 == 0 {
                                wq[row * packed_cols + col / 2] |= v;
                            } else {
                                wq[row * packed_cols + col / 2] |= v << 4;
                            }
                        }
                    }

                    let lw = LinearWeight::AffineQuantized {
                        weight: ctx.buffer_from_bytes(&wq).expect("wq"),
                        scales: ctx.buffer_from_slice(&scales_b).expect("scales"),
                        biases: ctx.buffer_from_slice(&biases_b).expect("biases"),
                        bias: Some(ctx.buffer_from_slice(&bias_b).expect("bias")),
                        in_features: k,
                        out_features: n,
                        group_size,
                        bits,
                    };
                    let x_buf = ctx.buffer_from_slice(&x_b).expect("x");
                    let y_buf = ctx.alloc_buffer(m * n * 2).expect("y");
                    let batch = ctx.begin_batch().expect("batch");
                    ops.linear(&batch, x_buf.as_slice(), &lw, y_buf.as_slice(), m)
                        .expect("linear");
                    batch.commit_and_wait().expect("commit");

                    let got = y_buf.read_vec::<bf16>(0, m * n).expect("read");
                    let mut max_rel_err = 0.0_f32;
                    for r in 0..m {
                        for c in 0..n {
                            let mut acc = 0.0_f32;
                            for kk in 0..k {
                                let g = kk / group_size;
                                let sc = scales_b[c * n_groups + g].to_f32();
                                let zr = biases_b[c * n_groups + g].to_f32();
                                let w_val = f32::from(raw_q[c * k + kk]) * sc + zr;
                                acc += x_b[r * k + kk].to_f32() * w_val;
                            }
                            acc += bias_b[c].to_f32();
                            let expected = bf16::from_f32(acc).to_f32();
                            let rel = (got[r * n + c].to_f32() - expected).abs()
                                / expected.abs().max(1.0);
                            max_rel_err = max_rel_err.max(rel);
                        }
                    }
                    assert!(
                        max_rel_err < 0.015,
                        "affine {bits}b gs={group_size} M={m} tier={label} \
                         max_rel_err={max_rel_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_for_rmsnorm_swiglu_fsq_and_rope_sdpa() {
        for raw_ctx in [
            MetalContext::new().expect("default ctx"),
            MetalContext::new_metal2().expect("metal2 ctx"),
        ] {
            let ctx = Arc::new(raw_ctx);
            let ops = MetalOps::new(ctx.clone()).expect("ops");

            // 1. RMSNorm + FSQ
            let rows = 3;
            let d = 64;
            let x_b = to_bf16(&det_vec(rows * d, 1.5, 21));
            let w_b = to_bf16(&det_vec(d, 1.0, 22));
            let x_buf = ctx.buffer_from_slice(&x_b).expect("x");
            let w_buf = ctx.buffer_from_slice(&w_b).expect("w");
            let y_buf = ctx.alloc_buffer(rows * d * 2).expect("y");
            let fsq_buf = ctx.alloc_buffer(rows * d * 2).expect("fsq");

            let batch = ctx.begin_batch().expect("batch");
            ops.rmsnorm_bf16(
                &batch,
                x_buf.as_slice(),
                &w_buf,
                y_buf.as_slice(),
                rows,
                d,
                1e-5,
            )
            .expect("rmsnorm");
            ops.fsq_tanh_round_bf16(&batch, y_buf.as_slice(), fsq_buf.as_slice(), 9.0, rows * d)
                .expect("fsq");
            batch.commit_and_wait().expect("commit");

            let got_rms = y_buf.read_vec::<bf16>(0, rows * d).expect("read rms");
            let got_fsq = fsq_buf.read_vec::<bf16>(0, rows * d).expect("read fsq");
            for r in 0..rows {
                let sum_sq: f32 = (0..d)
                    .map(|c| {
                        let v = x_b[r * d + c].to_f32();
                        v * v
                    })
                    .sum();
                let inv = 1.0 / (sum_sq / (d as f32) + 1e-5).sqrt();
                for c in 0..d {
                    let expected = x_b[r * d + c].to_f32() * inv * w_b[c].to_f32();
                    assert!((got_rms[r * d + c].to_f32() - expected).abs() < 0.03);
                    let exp_fsq =
                        (got_rms[r * d + c].to_f32().tanh() * 9.0).round_ties_even() / 9.0;
                    assert!((got_fsq[r * d + c].to_f32() - exp_fsq).abs() < 0.02);
                }
            }

            // 2. Causal GQA SDPA (prefill 4 tokens + 1 decode step)
            let h_q = 4;
            let h_kv = 2;
            let hd = 64;
            let max_seq = 16;
            let l = 4;
            let q_b = to_bf16(&det_vec(l * h_q * hd, 0.4, 30));
            let k_b = to_bf16(&det_vec(l * h_kv * hd, 0.4, 31));
            let v_b = to_bf16(&det_vec(l * h_kv * hd, 0.4, 32));
            let q_buf = ctx.buffer_from_slice(&q_b).expect("q");
            let k_buf = ctx.buffer_from_slice(&k_b).expect("k");
            let v_buf = ctx.buffer_from_slice(&v_b).expect("v");
            let k_cache = ctx.alloc_buffer(max_seq * h_kv * hd * 2).expect("kc");
            let v_cache = ctx.alloc_buffer(max_seq * h_kv * hd * 2).expect("vc");
            let out_buf = ctx.alloc_buffer(l * h_q * hd * 2).expect("out");
            let scale = 1.0 / (hd as f32).sqrt();

            let batch = ctx.begin_batch().expect("batch");
            ops.kv_cache_write_bf16(
                &batch,
                k_buf.as_slice(),
                v_buf.as_slice(),
                &k_cache,
                &v_cache,
                l,
                h_kv * hd,
                0,
            )
            .expect("kv write");
            ops.sdpa_causal_gqa_bf16(
                &batch,
                q_buf.as_slice(),
                &k_cache,
                &v_cache,
                out_buf.as_slice(),
                l,
                l,
                0,
                h_q,
                h_kv,
                hd,
                scale,
            )
            .expect("sdpa");
            batch.commit_and_wait().expect("commit");

            let got_out = out_buf.read_vec::<bf16>(0, l * h_q * hd).expect("read out");
            let mut max_err = 0.0_f32;
            for qp in 0..l {
                for h in 0..h_q {
                    let kvh = h / (h_q / h_kv);
                    let mut scores = Vec::with_capacity(qp + 1);
                    let mut m_val = f32::NEG_INFINITY;
                    for kp in 0..=qp {
                        let mut dot = 0.0_f32;
                        for dd in 0..hd {
                            let qv = q_b[(qp * h_q + h) * hd + dd].to_f32();
                            let kv = k_b[(kp * h_kv + kvh) * hd + dd].to_f32();
                            dot += qv * kv;
                        }
                        let sc = dot * scale;
                        m_val = m_val.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - m_val).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for dd in 0..hd {
                        let mut acc = 0.0_f32;
                        for kp in 0..=qp {
                            acc += (exps[kp] / sum) * v_b[(kp * h_kv + kvh) * hd + dd].to_f32();
                        }
                        let got = got_out[(qp * h_q + h) * hd + dd].to_f32();
                        max_err = max_err.max((got - acc).abs());
                    }
                }
            }
            assert!(max_err < 0.02, "causal GQA SDPA max_err={max_err}");
        }
    }

    #[test]
    fn test_should_match_cpu_for_rope_full_sdpa_lora_and_cfm_cfg_zero_star() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = MetalOps::new(ctx.clone()).expect("ops");

        // 1. LongRoPE rotate_half
        let batch_n = 2;
        let seq_len = 5;
        let heads = 4;
        let hd = 32;
        let half_d = hd / 2;
        let x_b = to_bf16(&det_vec(batch_n * seq_len * heads * hd, 0.8, 40));
        let cos_f = det_vec(16 * hd, 1.0, 41);
        let sin_f = det_vec(16 * hd, 1.0, 42);
        let x_buf = ctx.buffer_from_slice(&x_b).expect("x");
        let cos_buf = ctx.buffer_from_slice(&cos_f).expect("cos");
        let sin_buf = ctx.buffer_from_slice(&sin_f).expect("sin");
        let offset = 3;

        let batch = ctx.begin_batch().expect("batch");
        ops.apply_rope_bf16(
            &batch,
            x_buf.as_slice(),
            &cos_buf,
            &sin_buf,
            batch_n,
            seq_len,
            heads,
            hd,
            offset,
        )
        .expect("rope");
        batch.commit_and_wait().expect("commit");
        let got_rope = x_buf
            .read_vec::<bf16>(0, batch_n * seq_len * heads * hd)
            .expect("read rope");
        for b in 0..batch_n {
            for l in 0..seq_len {
                let pos = offset + l;
                for h in 0..heads {
                    let base = ((b * seq_len + l) * heads + h) * hd;
                    for d in 0..half_d {
                        let x0 = x_b[base + d].to_f32();
                        let x1 = x_b[base + d + half_d].to_f32();
                        let e0 = x0 * cos_f[pos * hd + d] - x1 * sin_f[pos * hd + d];
                        let e1 =
                            x1 * cos_f[pos * hd + d + half_d] + x0 * sin_f[pos * hd + d + half_d];
                        assert!((got_rope[base + d].to_f32() - e0).abs() < 0.02);
                        assert!((got_rope[base + d + half_d].to_f32() - e1).abs() < 0.02);
                    }
                }
            }
        }

        // 2. Fused CFG-Zero* Euler step
        let n_elems = 256;
        let mut x_f = det_vec(n_elems, 1.0, 50);
        let pos_b = to_bf16(&det_vec(n_elems, 0.7, 51));
        let neg_b = to_bf16(&det_vec(n_elems, 0.6, 52));
        let x_f_buf = ctx.buffer_from_slice(&x_f).expect("xf");
        let pos_buf = ctx.buffer_from_slice(&pos_b).expect("pos");
        let neg_buf = ctx.buffer_from_slice(&neg_b).expect("neg");
        let cfg = 2.0_f32;
        let dt = 0.1_f32;

        let batch = ctx.begin_batch().expect("batch");
        ops.cfm_cfg_euler_step(
            &batch,
            x_f_buf.as_slice(),
            pos_buf.as_slice(),
            neg_buf.as_slice(),
            1,
            n_elems,
            cfg,
            dt,
            true,
        )
        .expect("cfm");
        batch.commit_and_wait().expect("commit");
        let got_x = x_f_buf.read_vec::<f32>(0, n_elems).expect("read x");

        let dot: f32 = (0..n_elems)
            .map(|i| pos_b[i].to_f32() * neg_b[i].to_f32())
            .sum();
        let sq: f32 = (0..n_elems)
            .map(|i| {
                let v = neg_b[i].to_f32();
                v * v
            })
            .sum();
        let st_star = dot / (sq + 1e-8);
        for i in 0..n_elems {
            let ns = neg_b[i].to_f32() * st_star;
            let guided = ns + cfg * (pos_b[i].to_f32() - ns);
            x_f[i] -= dt * guided;
            assert!((got_x[i] - x_f[i]).abs() < 1e-4);
        }

        // 3. LoRA residual add
        let m = 2;
        let in_f = 32;
        let out_f = 24;
        let rank = 4;
        let lx_b = to_bf16(&det_vec(m * in_f, 0.5, 60));
        let la_b = to_bf16(&det_vec(rank * in_f, 0.4, 61));
        let lb_b = to_bf16(&det_vec(out_f * rank, 0.4, 62));
        let base_y = to_bf16(&det_vec(m * out_f, 0.3, 63));
        let lx_buf = ctx.buffer_from_slice(&lx_b).expect("lx");
        let ly_buf = ctx.buffer_from_slice(&base_y).expect("ly");
        let lora = LoraWeights {
            lora_a: ctx.buffer_from_slice(&la_b).expect("la"),
            lora_b: ctx.buffer_from_slice(&lb_b).expect("lb"),
            rank,
            in_features: in_f,
            out_features: out_f,
            scale: 2.0,
        };
        let arena = ScratchArena::new(&ctx, 1024 * 1024).expect("arena");
        let batch = ctx.begin_batch().expect("batch");
        ops.add_lora(
            &batch,
            &arena,
            lx_buf.as_slice(),
            &lora,
            ly_buf.as_slice(),
            m,
        )
        .expect("lora");
        batch.commit_and_wait().expect("commit");
        let got_ly = ly_buf.read_vec::<bf16>(0, m * out_f).expect("read ly");
        for r in 0..m {
            let mut h = vec![0.0_f32; rank];
            for rk in 0..rank {
                for kk in 0..in_f {
                    h[rk] += lx_b[r * in_f + kk].to_f32() * la_b[rk * in_f + kk].to_f32();
                }
                h[rk] = bf16::from_f32(h[rk]).to_f32();
            }
            for o in 0..out_f {
                let mut d = 0.0_f32;
                for rk in 0..rank {
                    d += h[rk] * lb_b[o * rank + rk].to_f32();
                }
                let exp = base_y[r * out_f + o].to_f32() + 2.0 * d;
                assert!((got_ly[r * out_f + o].to_f32() - exp).abs() < 0.03);
            }
        }
    }

    #[test]
    fn test_should_handle_extreme_inputs_in_fsq_silu_and_swiglu_without_nan() {
        let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
        let ops = MetalOps::new(ctx.clone()).expect("metal ops");

        // Inputs exceeding |x| > 44.36 (where fast-math tanh overflows to inf/inf = NaN) and
        // x < -88 (where exp(-x) overflows to +inf).
        let vals = vec![
            -1000.0_f32,
            -100.0,
            -50.0,
            -20.0,
            -1.0,
            0.0,
            1.0,
            20.0,
            50.0,
            100.0,
            1000.0,
        ];
        let n = vals.len();
        let x_b = to_bf16(&vals);
        let up_b = to_bf16(&vec![1.0_f32; n]);
        let x_buf = ctx.buffer_from_slice(&x_b).expect("x");
        let up_buf = ctx.buffer_from_slice(&up_b).expect("up");
        let fsq_out = ctx.alloc_buffer(n * 2).expect("fsq");
        let silu_out = ctx.alloc_buffer(n * 2).expect("silu");
        let swiglu_out = ctx.alloc_buffer(n * 2).expect("swiglu");

        let batch = ctx.begin_batch().expect("batch");
        ops.fsq_tanh_round_bf16(&batch, x_buf.as_slice(), fsq_out.as_slice(), 9.0, n)
            .expect("fsq");
        ops.silu_bf16(&batch, x_buf.as_slice(), silu_out.as_slice(), n)
            .expect("silu");
        ops.swiglu_bf16(
            &batch,
            x_buf.as_slice(),
            up_buf.as_slice(),
            swiglu_out.as_slice(),
            n,
        )
        .expect("swiglu");
        batch.commit_and_wait().expect("commit");

        let got_fsq = fsq_out.read_vec::<bf16>(0, n).expect("read fsq");
        let got_silu = silu_out.read_vec::<bf16>(0, n).expect("read silu");
        let got_swiglu = swiglu_out.read_vec::<bf16>(0, n).expect("read swiglu");

        for i in 0..n {
            let f = got_fsq[i].to_f32();
            let s = got_silu[i].to_f32();
            let sw = got_swiglu[i].to_f32();
            assert!(f.is_finite() && (-1.0..=1.0).contains(&f), "fsq[{i}]={f}");
            assert!(s.is_finite(), "silu[{i}]={s}");
            assert!(sw.is_finite(), "swiglu[{i}]={sw}");
        }
        assert_eq!(got_fsq[0].to_f32(), -1.0);
        assert_eq!(got_fsq[n - 1].to_f32(), 1.0);
        assert_eq!(got_silu[0].to_f32(), 0.0);
        assert!((got_silu[n - 1].to_f32() - 1000.0).abs() <= 8.0);
    }

    #[test]
    fn test_should_match_cpu_reference_for_split_qkv_rope_bf16() {
        let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
        let ops = MetalOps::new(ctx.clone()).expect("metal ops");

        // Case A: batched bidirectional with RoPE and offset=3, kv_pos_offset=0
        // Case B: single-batch KV-cache append at kv_pos_offset=7 with RoPE offset=7
        // Case C: batched without RoPE (rope=None)
        let cases = [
            (
                2_usize,
                5_usize,
                6_usize,
                2_usize,
                64_usize,
                Some(3_usize),
                0_usize,
            ),
            (1, 3, 4, 2, 64, Some(7), 7),
            (2, 4, 4, 2, 32, None, 0),
        ];

        for (idx, &(b, l, nh, nkv, hd, rope_off, kv_off)) in cases.iter().enumerate() {
            let bl = b * l;
            let total_h = nh + 2 * nkv;
            let qkv_b = to_bf16(&det_vec(bl * total_h * hd, 1.0, 500 + idx as u64));
            let max_pos = rope_off.unwrap_or(0) + l + 2;
            let mut cos_f = vec![0.0_f32; max_pos * hd];
            let mut sin_f = vec![0.0_f32; max_pos * hd];
            for p in 0..max_pos {
                for d in 0..hd {
                    let ang = (p as f32) * 0.17 + (d as f32) * 0.03;
                    cos_f[p * hd + d] = ang.cos();
                    sin_f[p * hd + d] = ang.sin();
                }
            }

            let qkv_buf = ctx.buffer_from_slice(&qkv_b).expect("qkv");
            let cos_buf = ctx.buffer_from_slice(&cos_f).expect("cos");
            let sin_buf = ctx.buffer_from_slice(&sin_f).expect("sin");
            let q_buf = ctx.alloc_buffer(bl * nh * hd * 2).expect("q");
            let k_buf = ctx.alloc_buffer((kv_off + bl) * nkv * hd * 2).expect("k");
            let v_buf = ctx.alloc_buffer((kv_off + bl) * nkv * hd * 2).expect("v");

            let batch = ctx.begin_batch().expect("batch");
            ops.split_qkv_rope_bf16(
                &batch,
                qkv_buf.as_slice(),
                q_buf.as_slice(),
                k_buf.as_slice(),
                v_buf.as_slice(),
                rope_off.map(|off| (&cos_buf, &sin_buf, off)),
                b,
                l,
                nh,
                nkv,
                hd,
                kv_off,
            )
            .expect("split_qkv_rope");
            batch.commit_and_wait().expect("commit");

            let got_q = q_buf.read_vec::<bf16>(0, bl * nh * hd).expect("read q");
            let got_k = k_buf
                .read_vec::<bf16>(0, (kv_off + bl) * nkv * hd)
                .expect("read k");
            let got_v = v_buf
                .read_vec::<bf16>(0, (kv_off + bl) * nkv * hd)
                .expect("read v");

            let half = hd / 2;
            for bi in 0..b {
                for li in 0..l {
                    let row = bi * l + li;
                    let src_row = row * total_h * hd;
                    // Check Q
                    for h in 0..nh {
                        for d in 0..half {
                            let x0 = qkv_b[src_row + h * hd + d].to_f32();
                            let x1 = qkv_b[src_row + h * hd + d + half].to_f32();
                            let (e0, e1) = if let Some(off) = rope_off {
                                let p = off + li;
                                (
                                    x0 * cos_f[p * hd + d] - x1 * sin_f[p * hd + d],
                                    x1 * cos_f[p * hd + d + half] + x0 * sin_f[p * hd + d + half],
                                )
                            } else {
                                (x0, x1)
                            };
                            let dst_idx = (row * nh + h) * hd;
                            assert!((got_q[dst_idx + d].to_f32() - e0).abs() < 0.02);
                            assert!((got_q[dst_idx + d + half].to_f32() - e1).abs() < 0.02);
                        }
                    }
                    // Check K & V at kv_off + row
                    for kh in 0..nkv {
                        let dst_kv = ((kv_off + row) * nkv + kh) * hd;
                        let src_k = src_row + (nh + kh) * hd;
                        let src_v = src_row + (nh + nkv + kh) * hd;
                        for d in 0..half {
                            let x0 = qkv_b[src_k + d].to_f32();
                            let x1 = qkv_b[src_k + d + half].to_f32();
                            let (e0, e1) = if let Some(off) = rope_off {
                                let p = off + li;
                                (
                                    x0 * cos_f[p * hd + d] - x1 * sin_f[p * hd + d],
                                    x1 * cos_f[p * hd + d + half] + x0 * sin_f[p * hd + d + half],
                                )
                            } else {
                                (x0, x1)
                            };
                            assert!((got_k[dst_kv + d].to_f32() - e0).abs() < 0.02);
                            assert!((got_k[dst_kv + d + half].to_f32() - e1).abs() < 0.02);
                            assert_eq!(got_v[dst_kv + d], qkv_b[src_v + d]);
                            assert_eq!(got_v[dst_kv + d + half], qkv_b[src_v + d + half]);
                        }
                    }
                }
            }
        }
    }
}

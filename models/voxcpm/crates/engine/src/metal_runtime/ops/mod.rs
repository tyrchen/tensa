//! High-level safe Metal/CUDA compute kernel dispatchers for VoxCPM2 (`clade:DES-418`).

mod attention;
mod tensor_ops;
#[cfg(all(test, target_os = "macos", not(feature = "cuda")))]
mod tests;

use std::sync::Arc;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_ops::SharedBf16Ops;
#[cfg(feature = "cuda")]
use tensa_ops::cuda::SharedBf16Ops;

use crate::metal_runtime::{
    MetalError,
    context::{
        BufferSlice, CommandBatch, ComputePipeline, MetalBuffer, MetalContext, ScratchArena,
    },
    loader::{EmbeddingWeight, LinearWeight, LoraWeights},
};

type Pso = ComputePipeline;

pub(super) const SPLITKV_NUM_SPLITS: usize = 8;
pub(super) const SPLITKV_MAX_HEADS: usize = 64;
pub(super) const SPLITKV_MAX_HEAD_DIM: usize = 256;

/// Declarative GPU kernel binder and dispatcher with automatic sequential slot indexing.
macro_rules! dispatch_kernel {
    (@bind $batch:expr, $idx:expr $(,)?) => {};
    (@bind $batch:expr, $idx:expr, slice($v:expr) $(, $($rest:tt)*)?) => {
        $batch.set_slice($idx, $v);
        dispatch_kernel!(@bind $batch, $idx + 1 $(, $($rest)*)?);
    };
    (@bind $batch:expr, $idx:expr, buf($v:expr) $(, $($rest:tt)*)?) => {
        $batch.set_buffer($idx, $v, 0);
        dispatch_kernel!(@bind $batch, $idx + 1 $(, $($rest)*)?);
    };
    (@bind $batch:expr, $idx:expr, val($v:expr) $(, $($rest:tt)*)?) => {
        $batch.set_bytes($idx, &$v);
        dispatch_kernel!(@bind $batch, $idx + 1 $(, $($rest)*)?);
    };
    (threads $batch:expr, $pso:expr, $grid:expr, $tg:expr => $($args:tt)*) => {{
        $batch.set_pipeline($pso);
        dispatch_kernel!(@bind $batch, 0usize, $($args)*);
        $batch.dispatch_threads($grid, $tg);
    }};
    (groups $batch:expr, $pso:expr, $grid:expr, $tg:expr => $($args:tt)*) => {{
        $batch.set_pipeline($pso);
        dispatch_kernel!(@bind $batch, 0usize, $($args)*);
        $batch.dispatch_threadgroups($grid, $tg);
    }};
}
pub(super) use dispatch_kernel;

/// Generates thin pass-through dispatchers forwarding directly to [`SharedBf16Ops`].
macro_rules! delegate_shared_bf16 {
    ($(
        $(#[$meta:meta])*
        pub fn $name:ident(&self, $($arg:ident : $ty:ty),* $(,)?) -> Result<(), MetalError>;
    )*) => {
        $(
            $(#[$meta])*
            pub fn $name(&self, $($arg : $ty),*) -> Result<(), MetalError> {
                self.shared.$name($($arg),*)?;
                Ok(())
            }
        )*
    };
}

/// Pre-compiled compute pipelines and safe dispatchers for VoxCPM2 inference.
pub struct MetalOps {
    ctx: Arc<MetalContext>,
    shared: SharedBf16Ops,
    pub(super) fsq_tanh_round_bf16: Pso,
    pub(super) masked_blend_bf16: Pso,
    pub(super) mask_rows_bf16: Pso,
    pub(super) concat_channels_bf16: Pso,
    pub(super) prepend_cls_token_bf16: Pso,
    pub(super) gather_seq_pos_bf16: Pso,
    pub(super) add_scaled_f32: Pso,
    pub(super) cfm_cfg_euler_step: Pso,
    pub(super) assemble_dit_tokens_bf16: Pso,
    pub(super) slice_seq_tail_bf16: Pso,
    pub(super) copy_bf16: Pso,
    pub(super) apply_rope_bf16: Pso,
    pub(super) kv_append_bf16: Pso,
    pub(super) split_qkv_rope_bf16: Pso,
    pub(super) split_qkv_rope_devpos_bf16: Pso,
    pub(super) dummy_f32_buf: MetalBuffer,
    pub(super) infer_causal_gqa_attn_bf16: Pso,
    pub(super) nope_gqa_attn_bf16: Pso,
    pub(super) nope_splitkv_devlen_pass1_bf16: Pso,
    pub(super) nope_splitkv_pass2_bf16: Pso,
    pub(super) splitkv_partial_o: MetalBuffer,
    pub(super) splitkv_partial_lse: MetalBuffer,
    pub(super) sdpa_full_bf16: Pso,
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
        let (k, n) = (w.in_features(), w.out_features());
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
                let bits_u8 = affine_bits_u8("affine", *bits)?;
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
        let h_slice = arena.alloc_slice(checked_bf16_bytes("lora.h", m, lora.rank)?)?;
        let d_slice = arena.alloc_slice(checked_bf16_bytes("lora.delta", m, lora.out_features)?)?;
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
        let count = checked_mul("lora element count", m, lora.out_features)?;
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
                let bits_u8 = affine_bits_u8("embedding affine", *bits)?;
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

    delegate_shared_bf16! {
        /// Encodes per-row RMSNorm `y[rows, d] = weight * rmsnorm(x, eps)`.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        #[allow(clippy::too_many_arguments)]
        pub fn rmsnorm_bf16(&self, batch: &CommandBatch, x: BufferSlice<'_>, weight: &MetalBuffer, y: BufferSlice<'_>, rows: usize, d_dim: usize, eps: f32) -> Result<(), MetalError>;

        /// Encodes fused scaled residual add + RMSNorm.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        #[allow(clippy::too_many_arguments)]
        pub fn add_rmsnorm_bf16(&self, batch: &CommandBatch, a: BufferSlice<'_>, b: BufferSlice<'_>, weight: &MetalBuffer, res_out: BufferSlice<'_>, norm_out: BufferSlice<'_>, scale: f32, rows: usize, d_dim: usize, eps: f32) -> Result<(), MetalError>;

        /// Encodes fused split SwiGLU from `[rows, 2 * inter]` Gate+Up buffer.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        pub fn swiglu_split_bf16(&self, batch: &CommandBatch, gate_up: BufferSlice<'_>, out: BufferSlice<'_>, rows: usize, inter: usize) -> Result<(), MetalError>;

        /// Encodes SwiGLU `out[i] = silu(gate[i]) * up[i]`.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        pub fn swiglu_bf16(&self, batch: &CommandBatch, gate: BufferSlice<'_>, up: BufferSlice<'_>, out: BufferSlice<'_>, count: usize) -> Result<(), MetalError>;

        /// Encodes `out[i] = silu(x[i])`.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        pub fn silu_bf16(&self, batch: &CommandBatch, x: BufferSlice<'_>, out: BufferSlice<'_>, count: usize) -> Result<(), MetalError>;

        /// Encodes `dst[i] = a[i] + scale * b[i]`.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        pub fn add_scaled_bf16(&self, batch: &CommandBatch, a: BufferSlice<'_>, b: BufferSlice<'_>, dst: BufferSlice<'_>, scale: f32, count: usize) -> Result<(), MetalError>;

        /// Casts F32 buffer to BF16.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        pub fn f32_to_bf16(&self, batch: &CommandBatch, src: BufferSlice<'_>, dst: BufferSlice<'_>, count: usize) -> Result<(), MetalError>;

        /// Casts BF16 buffer to F32.
        ///
        /// # Errors
        /// Returns [`MetalError`] on bounds mismatch.
        pub fn bf16_to_f32(&self, batch: &CommandBatch, src: BufferSlice<'_>, dst: BufferSlice<'_>, count: usize) -> Result<(), MetalError>;
    }
}

fn affine_bits_u8(label: &str, bits: usize) -> Result<u8, MetalError> {
    u8::try_from(bits).map_err(|_| MetalError::Shape(format!("unsupported {label} bits {bits}")))
}

pub(super) fn to_u32(label: &str, v: usize) -> Result<u32, MetalError> {
    u32::try_from(v).map_err(|_| MetalError::Shape(format!("{label} ({v}) exceeds u32::MAX")))
}

pub(super) fn to_u32s<const N: usize>(
    label: &str,
    vals: [usize; N],
) -> Result<[u32; N], MetalError> {
    let mut out = [0u32; N];
    for (dst, v) in out.iter_mut().zip(vals) {
        *dst = to_u32(label, v)?;
    }
    Ok(out)
}

pub(super) fn checked_mul(label: &str, a: usize, b: usize) -> Result<usize, MetalError> {
    a.checked_mul(b)
        .ok_or_else(|| MetalError::Shape(format!("{label} overflow ({a} * {b})")))
}

pub(super) fn checked_add(label: &str, a: usize, b: usize) -> Result<usize, MetalError> {
    a.checked_add(b)
        .ok_or_else(|| MetalError::Shape(format!("{label} overflow ({a} + {b})")))
}

pub(super) fn checked_bf16_bytes(
    label: &str,
    rows: usize,
    cols: usize,
) -> Result<usize, MetalError> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| MetalError::Shape(format!("{label} byte size overflow ({rows}x{cols})")))
}

fn check_typed_bounds(
    label: &str,
    slice: BufferSlice<'_>,
    need_bytes: usize,
    align: usize,
    dtype: &str,
) -> Result<(), MetalError> {
    if !slice.offset().is_multiple_of(align) {
        return Err(MetalError::Shape(format!(
            "{label}: {dtype} slice offset {} is not {align}-byte aligned",
            slice.offset()
        )));
    }
    if slice.len() < need_bytes {
        return Err(MetalError::Shape(format!(
            "{label}: buffer too small ({} < {need_bytes} bytes for {dtype})",
            slice.len()
        )));
    }
    Ok(())
}

pub(super) fn check_bf16_bounds(
    label: &str,
    slice: BufferSlice<'_>,
    rows: usize,
    cols: usize,
) -> Result<(), MetalError> {
    check_typed_bounds(
        label,
        slice,
        checked_bf16_bytes(label, rows, cols)?,
        2,
        "bf16",
    )
}

pub(super) fn check_f32_bounds(
    label: &str,
    slice: BufferSlice<'_>,
    count: usize,
) -> Result<(), MetalError> {
    check_typed_bounds(label, slice, checked_mul(label, count, 4)?, 4, "f32")
}

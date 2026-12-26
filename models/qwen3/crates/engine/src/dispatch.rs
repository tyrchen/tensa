//! Shared quantized matmul, LoRA projection, scratch budget, and host readback helpers for
//! `tensa-qwen3` (`clade:DES-509`).

use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::{InferLoraDownParams, InferLoraUpAddParams, InferQuantParams, SharedInferOps};

use crate::{
    error::Result,
    lora::LoraPair,
    weights::{QuantLinear, Qwen3Config},
};

/// Number of threadgroups per row in Stage 1 of the two-stage GPU `argmax`.
pub(crate) const ARGMAX_BLOCKS: usize = 256;

/// Copies the first `count` elements of a [`tensa_core::Placement::Host`] buffer into a `Vec<T>`.
pub(crate) fn read_host_vec<B: Backend, T: Copy + Default>(
    buf: &B::Buffer,
    count: usize,
) -> Result<Vec<T>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![T::default(); count];
    buf.read_into(&mut out)?;
    Ok(out)
}

/// Encodes an MLX-affine quantized linear projection (or fused interleaved gate+up SwiGLU).
#[allow(clippy::too_many_arguments)]
pub fn encode_quant_matmul<B: Backend>(
    ops: &SharedInferOps<B>,
    batch: &mut B::Batch,
    x: B::View<'_>,
    wa: &B::Buffer,
    proj: &QuantLinear,
    y: B::View<'_>,
    m: usize,
    add_residual: bool,
    fused_gate_up: bool,
) -> Result<()> {
    let qp = InferQuantParams {
        m: u32::try_from(m).unwrap_or(1),
        n: proj.out_dim,
        k: proj.in_dim,
        g: proj.group_size,
        add_residual: u32::from(add_residual),
    };
    let wq = proj.w_q.view::<B>(wa)?;
    let sc = proj.scales.view::<B>(wa)?;
    let bi = proj.biases.view::<B>(wa)?;
    if fused_gate_up {
        ops.gate_up_swiglu_affine(batch, x, wq, sc, bi, y, proj.bits, qp)?;
    } else if m == 1 {
        if proj.bits == 4 && proj.out_dim <= 1024 {
            ops.qmv_narrow_4b(batch, x, wq, sc, bi, y, qp)?;
        } else {
            ops.qmv_affine(batch, x, wq, sc, bi, y, proj.bits, qp)?;
        }
    } else if m > 8 && proj.in_dim.is_multiple_of(64) {
        ops.qmm_tiled(batch, x, wq, sc, bi, y, proj.bits, qp)?;
    } else {
        ops.qmm_fixed_m(batch, x, wq, sc, bi, y, proj.bits, qp)?;
    }
    Ok(())
}

/// Encodes one low-rank `LoRA` down + strided up-add residual pair (`y += scale * (x @ A^T) @
/// B^T`).
#[allow(clippy::too_many_arguments)]
pub fn encode_lora_pair<B: Backend>(
    ops: &SharedInferOps<B>,
    batch: &mut B::Batch,
    x: B::View<'_>,
    lora_arena: &B::Buffer,
    pair: LoraPair,
    low_buf: B::View<'_>,
    y: B::View<'_>,
    m: usize,
    scale: f32,
    out_row_stride: u32,
    col_offset: u32,
    col_stride: u32,
) -> Result<()> {
    let m_u32 = u32::try_from(m).unwrap_or(1);
    ops.lora_down(
        batch,
        x,
        pair.a_mat.view::<B>(lora_arena)?,
        low_buf,
        InferLoraDownParams {
            m: m_u32,
            r: pair.rank,
            k: pair.in_dim,
            scale,
        },
    )?;
    ops.lora_up_add(
        batch,
        low_buf,
        pair.b_mat.view::<B>(lora_arena)?,
        y,
        InferLoraUpAddParams {
            m: m_u32,
            n: pair.out_dim,
            r: pair.rank,
            out_row_stride,
            col_offset,
            col_stride,
        },
    )?;
    Ok(())
}

/// Computes the byte budget for a `ScratchArena` supporting `max_rows` Transformer rows plus
/// optional `logits` and `LoRA` scratch.
#[must_use]
pub const fn compute_scratch_bytes(
    cfg: &Qwen3Config,
    max_rows: usize,
    max_logits_rows: usize,
    max_lora_rank: usize,
) -> usize {
    let head_dim = cfg.effective_head_dim();
    let q_dim = cfg.num_attention_heads * head_dim;
    let kv_dim = cfg.num_key_value_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let base =
        max_rows * (cfg.hidden_size * 2 + qkv_dim + q_dim * 2 + cfg.intermediate_size * 3) * 2;
    let lora = max_rows * max_lora_rank * 4 + 4096;
    let logits = max_logits_rows * cfg.vocab_size * 2 + max_logits_rows * ARGMAX_BLOCKS * 8;
    let total = base + lora + logits + 2 * 1024 * 1024;
    if total < 16 * 1024 * 1024 {
        16 * 1024 * 1024
    } else {
        total
    }
}

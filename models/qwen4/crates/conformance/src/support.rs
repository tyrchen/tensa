//! Helpers bridging the `qwen4-rs-reference` CPU oracle to backend buffers.

use anyhow::Result;
use qwen4_rs_reference::AffineQuant;
use tensa_qwen4_backend::{Backend, DeviceBuffer, QuantWeight};

/// Uploads bf16-representable f32 values as a bf16 buffer.
///
/// # Errors
///
/// Propagates allocation errors.
pub fn bf16_buffer<B: Backend>(dev: &B, values: &[f32]) -> Result<B::Buffer> {
    Ok(dev.buffer_from_slice(&qwen4_rs_reference::bf16::to_bits(values))?)
}

/// Reads a bf16 buffer back as f32.
///
/// # Errors
///
/// Fails for device-only buffers.
pub fn read_bf16<B: Backend>(buf: &B::Buffer) -> Result<Vec<f32>> {
    Ok(qwen4_rs_reference::bf16::from_bits(&buf.to_vec::<u16>()?))
}

/// Uploads an MLX-packed affine quantized matrix as a [`QuantWeight`].
///
/// # Errors
///
/// Propagates allocation errors and dimension overflow.
pub fn upload_quant<B: Backend>(dev: &B, q: &AffineQuant) -> Result<QuantWeight<B>> {
    Ok(QuantWeight {
        w_q: dev.buffer_from_slice(q.packed())?,
        scales: dev.buffer_from_slice(q.scales_bits())?,
        biases: dev.buffer_from_slice(q.biases_bits())?,
        out_dim: u32::try_from(q.rows())?,
        in_dim: u32::try_from(q.cols())?,
        bits: q.bits(),
        group_size: q.group_size(),
    })
}

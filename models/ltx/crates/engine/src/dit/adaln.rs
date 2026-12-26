//! FP32 Sinusoidal Timestep Embeddings and `AdaLayerNormSingle` MLP (`clade:DES-419`).
//!
//! Because timestep conditioning runs on a single scalar timestep per denoising step, executing
//! the 256 -> D -> k*D MLP in FP32 on CPU takes < 0.2 ms with zero BF16 drift and produces
//! exact per-block modulation vectors ready to upload into GPU buffers.

use half::bf16;

use crate::{
    dit::DitError,
    metal_runtime::{MetalBuffer, MetalContext, SafetensorsReader},
};

/// Exact Diffusers/LTX-2 sinusoidal timestep projection (`flip_sin_to_cos = true`,
/// `downscale_freq_shift = 0`).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn sinusoidal_timestep_embedding(timestep: f64, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let max_period = 10_000.0_f64;
    let log_max = max_period.ln();
    let mut out = vec![0.0_f32; dim];
    for i in 0..half {
        let freq = (-log_max * (i as f64) / (half as f64)).exp();
        let angle = timestep * freq;
        // flip_sin_to_cos = true -> cos in first half, sin in second half.
        out[i] = angle.cos() as f32;
        out[i + half] = angle.sin() as f32;
    }
    out
}

#[derive(Debug)]
struct CpuLinear {
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_dim: usize,
}

impl CpuLinear {
    fn load(reader: &SafetensorsReader, prefix: &str) -> Result<Self, DitError> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let info = reader
            .tensor_info(&w_key)
            .ok_or_else(|| DitError::Config(format!("missing AdaLN weight '{w_key}'")))?;
        if info.shape.len() != 2 {
            return Err(DitError::Config(format!(
                "expected 2D weight for '{w_key}', got {:?}",
                info.shape
            )));
        }
        let out_dim = info.shape[0];
        let in_dim = info.shape[1];
        let weight = reader.read_f32_vec(&w_key)?;
        let bias = if reader.contains(&b_key) {
            reader.read_f32_vec(&b_key)?
        } else {
            vec![0.0_f32; out_dim]
        };
        Ok(Self {
            weight,
            bias,
            in_dim,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.bias.clone();
        for (row, out) in y.iter_mut().enumerate() {
            let w_row = &self.weight[row * self.in_dim..(row + 1) * self.in_dim];
            let mut acc = 0.0_f32;
            for (a, b) in x.iter().zip(w_row.iter()) {
                acc = a.mul_add(*b, acc);
            }
            *out += acc;
        }
        y
    }
}

fn silu_vec(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

/// Loaded `AdaLayerNormSingle` module (`emb.timestep_embedder.linear_{1,2}` + `linear`).
#[derive(Debug)]
pub struct AdaLayerNormSingle {
    linear_1: CpuLinear,
    linear_2: CpuLinear,
    out_linear: CpuLinear,
}

impl AdaLayerNormSingle {
    /// Loads `AdaLayerNormSingle` from safetensors at `prefix`.
    ///
    /// # Errors
    /// Returns [`DitError`] if any tensor is missing or malformed.
    pub fn load(reader: &SafetensorsReader, prefix: &str) -> Result<Self, DitError> {
        Ok(Self {
            linear_1: CpuLinear::load(reader, &format!("{prefix}.emb.timestep_embedder.linear_1"))?,
            linear_2: CpuLinear::load(reader, &format!("{prefix}.emb.timestep_embedder.linear_2"))?,
            out_linear: CpuLinear::load(reader, &format!("{prefix}.linear"))?,
        })
    }

    /// Evaluates `(projected [k * dim], embedded_timestep [dim])` in FP32 for scalar `timestep`.
    #[must_use]
    pub fn forward(&self, timestep: f64) -> (Vec<f32>, Vec<f32>) {
        let sin_emb = sinusoidal_timestep_embedding(timestep, self.linear_1.in_dim);
        let h1 = silu_vec(&self.linear_1.forward(&sin_emb));
        let embedded = self.linear_2.forward(&h1);
        let projected = self.out_linear.forward(&silu_vec(&embedded));
        (projected, embedded)
    }
}

/// Appends a slice-summed per-block modulation vector `(table[row] + ada_proj[row])` into a
/// contiguous host BF16 pack and returns its byte offset within the pack buffer.
#[inline]
pub fn pack_mod_vec(
    pack: &mut Vec<bf16>,
    table: &[f32],
    ada_proj: &[f32],
    row_idx: usize,
    dim: usize,
) -> usize {
    let byte_offset = pack.len() * 2;
    let off = row_idx * dim;
    pack.reserve(dim);
    for d in 0..dim {
        pack.push(bf16::from_f32(table[off + d] + ada_proj[off + d]));
    }
    byte_offset
}

/// Uploads a slice-summed per-block modulation vector `(table[row] + ada_proj[row])` as a
/// `[dim]` BF16 GPU buffer.
///
/// # Errors
/// Returns [`DitError`] if Metal allocation fails.
pub fn upload_mod_vec(
    ctx: &MetalContext,
    table: &[f32],
    ada_proj: &[f32],
    row_idx: usize,
    dim: usize,
) -> Result<MetalBuffer, DitError> {
    let off = row_idx * dim;
    let vals: Vec<bf16> = (0..dim)
        .map(|d| bf16::from_f32(table[off + d] + ada_proj[off + d]))
        .collect();
    Ok(ctx.buffer_from_slice(&vals)?)
}

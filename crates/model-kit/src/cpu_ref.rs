//! Shared pure-Rust safe CPU reference math & BF16 device-buffer helpers used by
//! `blueprint::cpu_exec`, `encoder::cpu_exec`, and `vision::cpu_exec`.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::Backend;
use tensa_ops::SharedLinearWeight;

use crate::error::{ModelKitError, Result};

#[inline]
pub(crate) fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn gelu_tanh(g: f32) -> f32 {
    const C: f32 = 0.797_884_6;
    let inner = (0.044_715_f32.mul_add(g * g * g, g) * C).clamp(-15.0, 15.0);
    0.5 * g * (1.0 + inner.tanh())
}

pub(crate) fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

pub(crate) fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

pub(crate) fn read_bf16<B: Backend>(dev: &B, buf: &B::Buffer, elems: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0_u8; elems.saturating_mul(2)];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(bf16_bytes_to_f32(&raw))
}

/// Computes `Y = X @ W^T + bias` where `X: [rows, in_dim]` and `W: [out_dim, in_dim]`.
pub(crate) fn matmul_nt_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    round_bf16_out: bool,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for (c, out) in y[r * out_dim..(r + 1) * out_dim].iter_mut().enumerate() {
            let wr = &w[c * in_dim..(c + 1) * in_dim];
            let init = bias.and_then(|b| b.get(c).copied()).unwrap_or(0.0);
            let sum = xr.iter().zip(wr).fold(init, |acc, (&a, &b)| acc + a * b);
            *out = if round_bf16_out { round_bf16(sum) } else { sum };
        }
    }
    y
}

/// Computes 1-row `y = x @ W^T` (`x: [in_dim]`, `W: [out_dim, in_dim]`) without BF16 rounding.
pub(crate) fn matvec_nt_f32(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    matmul_nt_f32(x, w, None, 1, in_dim, out_dim, false)
}

pub(crate) fn linear_bf16_cpu<B: Backend>(
    dev: &B,
    weight: &SharedLinearWeight<B>,
    bias: Option<&B::Buffer>,
    x: &[f32],
    rows: usize,
    ctx: &str,
) -> Result<Vec<f32>> {
    let (out_dim, in_dim) = weight.dims();
    let SharedLinearWeight::Bf16 { buf, .. } = weight else {
        return Err(ModelKitError::InvalidInput(format!(
            "CPU {ctx} path expects BF16 weights (LoadTimeQuantBits::None)"
        )));
    };
    let w = read_bf16(dev, buf, out_dim * in_dim)?;
    let b = bias.map(|buf| read_bf16(dev, buf, out_dim)).transpose()?;
    Ok(matmul_nt_f32(
        x,
        &w,
        b.as_deref(),
        rows,
        in_dim,
        out_dim,
        true,
    ))
}

pub(crate) fn norm_row_inplace(
    row: &mut [f32],
    w: &[f32],
    b: Option<&[f32]>,
    is_rms: bool,
    eps: f32,
) {
    #[allow(clippy::cast_precision_loss)]
    let n = row.len() as f32;
    let mean = if is_rms {
        0.0
    } else {
        row.iter().sum::<f32>() / n
    };
    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (i, v) in row.iter_mut().enumerate() {
        *v = (*v - mean) * inv * w[i] + b.map_or(0.0, |bv| bv[i]);
    }
}

pub(crate) fn norm_rows_bf16_inplace(
    state: &mut [f32],
    w: &[f32],
    b: Option<&[f32]>,
    rows: usize,
    dim: usize,
    is_rms: bool,
    eps: f32,
) {
    for row in state[..rows * dim].chunks_exact_mut(dim) {
        norm_row_inplace(row, w, b, is_rms, eps);
        for v in row.iter_mut() {
            *v = round_bf16(*v);
        }
    }
}

pub(crate) fn rmsnorm_device_bf16<B: Backend>(
    dev: &B,
    x: &[f32],
    weight: &B::Buffer,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    let mut out = x[..rows * dim].to_vec();
    apply_device_norm_bf16(dev, &mut out, rows, dim, weight, None, true, eps)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_device_norm_bf16<B: Backend>(
    dev: &B,
    state: &mut [f32],
    rows: usize,
    dim: usize,
    weight: &B::Buffer,
    bias: Option<&B::Buffer>,
    is_rms: bool,
    eps: f32,
) -> Result<()> {
    let w = read_bf16(dev, weight, dim)?;
    let b = bias.map(|buf| read_bf16(dev, buf, dim)).transpose()?;
    norm_rows_bf16_inplace(state, &w, b.as_deref(), rows, dim, is_rms, eps);
    Ok(())
}

pub(crate) fn gelu_bf16_inplace(vals: &mut [f32]) {
    for v in vals {
        *v = round_bf16(gelu_tanh(*v));
    }
}

pub(crate) fn add_residual_bf16_inplace(dst: &mut [f32], delta: &[f32]) {
    for (d, &v) in dst.iter_mut().zip(delta) {
        *d = round_bf16(*d + v);
    }
}

pub(crate) fn apply_gated_act_bf16_inplace(gate: &mut [f32], up: &[f32], is_geglu: bool) {
    let act = if is_geglu { gelu_tanh } else { silu };
    for (gv, &uv) in gate.iter_mut().zip(up) {
        *gv = round_bf16(act(*gv) * uv);
    }
}

pub(crate) fn softmax_inplace(scores: &mut [f32]) {
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut denom = 0.0_f32;
    for s in scores.iter_mut() {
        *s = (*s - max_s).exp();
        denom += *s;
    }
    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rope_1d_bf16(
    x: &mut [f32],
    m: usize,
    start_pos: usize,
    n_heads: usize,
    head_dim: usize,
    rot_pairs: usize,
    theta: f32,
    interleaved: bool,
) {
    let rot_dim = rot_pairs * 2;
    for t in 0..m {
        #[allow(clippy::cast_precision_loss)]
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for p in 0..rot_pairs {
                #[allow(clippy::cast_precision_loss)]
                let freq = theta.powf(-((2 * p) as f32) / (rot_dim as f32));
                let (s, c) = (pos * freq).sin_cos();
                let (i0, i1) = if interleaved {
                    (base + 2 * p, base + 2 * p + 1)
                } else {
                    (base + p, base + rot_pairs + p)
                };
                let (x0, x1) = (x[i0], x[i1]);
                x[i0] = round_bf16(x0 * c - x1 * s);
                x[i1] = round_bf16(x0 * s + x1 * c);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sdpa_head_bf16(
    q_row: &[f32],
    k: &[f32],
    v: &[f32],
    kv_stride: usize,
    kvh_off: usize,
    slots: &[usize],
    scale: f32,
    out_row: &mut [f32],
) {
    let hd = q_row.len();
    let mut scores: Vec<f32> = slots
        .iter()
        .map(|&slot| {
            let kb = slot * kv_stride + kvh_off;
            q_row
                .iter()
                .zip(&k[kb..kb + hd])
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                * scale
        })
        .collect();
    softmax_inplace(&mut scores);
    out_row.fill(0.0);
    for (&slot, &p) in slots.iter().zip(&scores) {
        let vb = slot * kv_stride + kvh_off;
        for (o, &vv) in out_row.iter_mut().zip(&v[vb..vb + hd]) {
            *o += p * vv;
        }
    }
    for o in out_row.iter_mut() {
        *o = round_bf16(*o);
    }
}

//! Pure-Rust CPU reference implementations and state container for Mamba-2 Conv1d and selective
//! SSM recurrence.
#![forbid(unsafe_code)]

use half::{bf16, f16};
use tensa_core::{BackendError, Result};

use super::{Mamba2ConvParams, Mamba2SsmParams, SsmStatePrecision, validate_ssm_common};

/// CPU-resident Mamba-2 SSM state buffer supporting FP32, FP16, and symmetric per-row INT8.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CpuMamba2SsmState {
    /// Lossless FP32 state `[num_heads * d_head * n_state]`.
    Fp32(Vec<f32>),
    /// FP16 state `[num_heads * d_head * n_state]`.
    Fp16(Vec<f16>),
    /// Symmetric per-row INT8 state `[num_heads * d_head * n_state]` + FP32 scales `[num_heads *
    /// d_head]`.
    Int8PerRow {
        /// Quantized state elements.
        data: Vec<i8>,
        /// Per-row scales (`amax / 127.0`).
        scales: Vec<f32>,
    },
}

impl CpuMamba2SsmState {
    /// Allocates a zero-initialized CPU SSM state for `precision`.
    #[must_use]
    pub fn zeros(
        precision: SsmStatePrecision,
        num_heads: usize,
        d_head: usize,
        n_state: usize,
    ) -> Self {
        let rows = num_heads.saturating_mul(d_head);
        let elems = rows.saturating_mul(n_state);
        match precision {
            SsmStatePrecision::Fp32 => Self::Fp32(vec![0.0; elems]),
            SsmStatePrecision::Fp16 => Self::Fp16(vec![f16::ZERO; elems]),
            SsmStatePrecision::Int8PerRow => Self::Int8PerRow {
                data: vec![0; elems],
                scales: vec![0.0; rows],
            },
        }
    }

    /// Returns the active [`SsmStatePrecision`].
    #[must_use]
    pub const fn precision(&self) -> SsmStatePrecision {
        match self {
            Self::Fp32(_) => SsmStatePrecision::Fp32,
            Self::Fp16(_) => SsmStatePrecision::Fp16,
            Self::Int8PerRow { .. } => SsmStatePrecision::Int8PerRow,
        }
    }
}

#[inline]
fn cpu_softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

#[inline]
fn cpu_silu(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

/// Pure-Rust CPU reference for single-token in-place Conv1d + SiLU + rolling window shift.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on mismatched slice lengths.
pub fn mamba2_conv1d_silu_step_inplace_cpu(
    proj_in: &[bf16],
    conv_state: &mut [bf16],
    conv_w: &[bf16],
    conv_b: Option<&[bf16]>,
    x_bc_out: &mut [bf16],
    p: Mamba2ConvParams,
) -> Result<()> {
    const K: &str = "mamba2_conv1d_silu_step_inplace_cpu";
    let cd = p.conv_dim as usize;
    let ck = p.conv_k as usize;
    let keep = ck.saturating_sub(1);
    let off = p.conv_off as usize;
    if p.num_tokens != 1
        || cd == 0
        || ck == 0
        || off + cd > proj_in.len()
        || conv_state.len() < keep * cd
        || conv_w.len() < cd * ck
        || x_bc_out.len() < cd
        || conv_b.is_some_and(|b| b.len() < cd)
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "invalid CPU in-place conv1d shapes".to_owned(),
        });
    }
    for ch in 0..cd {
        let mut acc = conv_b.map_or(0.0, |b| b[ch].to_f32());
        let cur_in = proj_in[off + ch];
        for tap in 0..keep {
            let prev = conv_state[tap * cd + ch];
            acc = prev.to_f32().mul_add(conv_w[ch * ck + tap].to_f32(), acc);
            if tap > 0 {
                conv_state[(tap - 1) * cd + ch] = prev;
            }
        }
        acc = cur_in
            .to_f32()
            .mul_add(conv_w[ch * ck + keep].to_f32(), acc);
        x_bc_out[ch] = bf16::from_f32(cpu_silu(acc));
        if keep > 0 {
            conv_state[(keep - 1) * cd + ch] = cur_in;
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference for single-token Mamba-2 selective SSM recurrence across
/// [`SsmStatePrecision`] (`Fp32`, `Fp16`, `Int8PerRow`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized slices.
#[allow(clippy::too_many_arguments)]
pub fn mamba2_ssm_step_cpu(
    x_bc: &[bf16],
    proj_in: &[bf16],
    a_log: &[f32],
    dt_bias: &[f32],
    d_skip: &[f32],
    state: &mut CpuMamba2SsmState,
    y_out: &mut [f32],
    p: Mamba2SsmParams,
) -> Result<()> {
    const K: &str = "mamba2_ssm_step_cpu";
    if p.num_tokens != 1 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("expected num_tokens == 1, got {}", p.num_tokens),
        });
    }
    validate_ssm_common(K, &p)?;
    let nh = p.num_heads as usize;
    let dh = p.d_head as usize;
    let ns = p.n_state as usize;
    let ng = p.n_groups as usize;
    let d_inner = nh * dh;
    let rows = d_inner;
    let elems = rows * ns;
    if x_bc.len() < p.conv_dim as usize
        || proj_in.len() < p.in_stride as usize
        || a_log.len() < nh
        || dt_bias.len() < nh
        || d_skip.len() < nh
        || y_out.len() < d_inner
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "undersized input/output slices for mamba2_ssm_step_cpu".to_owned(),
        });
    }

    let h_per_g = nh / ng;
    let mut row_tmp = vec![0.0f32; ns];
    for h in 0..nh {
        let g = h / h_per_g;
        let dt_raw = proj_in[p.dt_off as usize + h].to_f32();
        let dt = cpu_softplus(dt_raw + dt_bias[h]).clamp(p.dt_min, p.dt_max);
        let da = (dt * (-a_log[h].exp())).exp();
        let d_val = d_skip[h];
        let b_base = d_inner + g * ns;
        let c_base = d_inner + (ng + g) * ns;

        for p_idx in 0..dh {
            let row = h * dh + p_idx;
            let x_val = x_bc[row].to_f32();
            let dtx = dt * x_val;
            let base = row * ns;
            let mut acc = 0.0f32;
            match state {
                CpuMamba2SsmState::Fp32(buf) => {
                    if buf.len() < elems {
                        return Err(BackendError::InvalidArgs {
                            kernel: K,
                            reason: "Fp32 state buffer too small".to_owned(),
                        });
                    }
                    for n in 0..ns {
                        let bv = x_bc[b_base + n].to_f32();
                        let cv = x_bc[c_base + n].to_f32();
                        let v = buf[base + n].mul_add(da, dtx * bv);
                        buf[base + n] = v;
                        acc = v.mul_add(cv, acc);
                    }
                }
                CpuMamba2SsmState::Fp16(buf) => {
                    if buf.len() < elems {
                        return Err(BackendError::InvalidArgs {
                            kernel: K,
                            reason: "Fp16 state buffer too small".to_owned(),
                        });
                    }
                    for n in 0..ns {
                        let bv = x_bc[b_base + n].to_f32();
                        let cv = x_bc[c_base + n].to_f32();
                        let v = buf[base + n].to_f32().mul_add(da, dtx * bv);
                        buf[base + n] = f16::from_f32(v);
                        acc = v.mul_add(cv, acc);
                    }
                }
                CpuMamba2SsmState::Int8PerRow { data, scales } => {
                    if data.len() < elems || scales.len() < rows {
                        return Err(BackendError::InvalidArgs {
                            kernel: K,
                            reason: "Int8PerRow state/scale buffer too small".to_owned(),
                        });
                    }
                    let sc_old = scales[row];
                    let mut amax = 0.0f32;
                    for n in 0..ns {
                        let bv = x_bc[b_base + n].to_f32();
                        let cv = x_bc[c_base + n].to_f32();
                        let s_old = f32::from(data[base + n]) * sc_old;
                        let v = s_old.mul_add(da, dtx * bv);
                        row_tmp[n] = v;
                        acc = v.mul_add(cv, acc);
                        amax = amax.max(v.abs());
                    }
                    let new_scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv_scale = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    scales[row] = new_scale;
                    for n in 0..ns {
                        let q = (row_tmp[n] * inv_scale)
                            .round_ties_even()
                            .clamp(-127.0, 127.0);
                        data[base + n] = q as i8;
                    }
                }
            }
            y_out[row] = d_val.mul_add(x_val, acc);
        }
    }
    Ok(())
}

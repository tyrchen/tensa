//! Backend-generic DiT / Diffusion compute primitives over [`tensa_core::Backend`]
//! (`clade:RFC-176`, `clade:DES-603`).
//!
//! [`SharedDiffusionOps<B>`] binds 4 fused kernels across Apple Metal 2/3/4, NVIDIA CUDA
//! (SM80+), and host CPU:
//! - [`SharedDiffusionOps::adaln_modulate_bf16`]: fused affine-free LayerNorm or RMSNorm + AdaLN
//!   modulation `y[t, d] = norm(x[t])[d] * (1 + scale[cond_idx, d]) + shift[cond_idx, d]`.
//! - [`SharedDiffusionOps::gated_residual_add_bf16`]: fused AdaLN-Zero residual gate `out[t, d] =
//!   residual[t, d] + gate[cond_idx, d] * x[t, d]`.
//! - [`SharedDiffusionOps::rope_nd_bf16`]: generalized 2D/3D Axial RoPE over `[T, H, D]` BF16
//!   tensors with `[T, 3]` `i32` `(t, h, w)` coordinates (covering `FLUX.2`, `Z-Image-Turbo`,
//!   `Qwen-Image`, `SD3.5`, `Wan`, and `LTX`).
//! - [`SharedDiffusionOps::timestep_sinusoidal_embed_f32`]: `[B, dim]` FP32 sinusoidal timestep
//!   embeddings (`cos`/`sin` half-split matching diffusers / FLUX / DiT `get_timestep_embedding`).
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of};

use half::bf16;
use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Uniform parameters for `adaln_modulate_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaLnModulateParams {
    /// Number of token rows `T`.
    pub num_tokens: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// `1` to broadcast `[1, D]` conditioning across all tokens, `0` for per-token `[T, D]`.
    pub broadcast_cond: u32,
    /// `1` for RMSNorm, `0` for affine-free LayerNorm.
    pub use_rmsnorm: u32,
    /// Numerical stability epsilon (`> 0`).
    pub eps: f32,
    /// Explicit padding for 8-byte struct size alignment.
    pub pad0: u32,
}
const _: () = assert!(size_of::<AdaLnModulateParams>() == 24);

/// Uniform parameters for `gated_residual_add_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedResidualAddParams {
    /// Number of token rows `T`.
    pub num_tokens: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// `1` to broadcast `[1, D]` gate across all tokens, `0` for per-token `[T, D]`.
    pub broadcast_gate: u32,
    /// Explicit padding for 16-byte struct size alignment.
    pub pad0: u32,
}
const _: () = assert!(size_of::<GatedResidualAddParams>() == 16);

/// Uniform parameters for `rope_nd_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeNdParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Number of attention heads `H`.
    pub num_heads: u32,
    /// Per-head dimension `D` (even).
    pub head_dim: u32,
    /// Per-axis rotary pair counts `[d0, d1, d2]` (`2 * (d0 + d1 + d2) <= head_dim`).
    pub axis_dims: [u32; 3],
    /// `1` for interleaved `(2*i, 2*i+1)` pairs within each axis slice, `0` for half-split
    /// `(i, d_a + i)` pairs.
    pub interleaved: u32,
    /// RoPE base frequency (`theta > 0`, e.g. `10_000.0` for FLUX / Wan / LTX).
    pub theta: f32,
}
const _: () = assert!(size_of::<RopeNdParams>() == 32);

/// Uniform parameters for `timestep_sinusoidal_embed_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimestepSinusoidalParams {
    /// Batch size `B`.
    pub batch_size: u32,
    /// Embedding dimension `dim` (`>= 2`).
    pub dim: u32,
    /// Maximum sinusoidal period (`> 0`, typically `10_000.0`).
    pub max_period: f32,
    /// Multiplicative scale applied to input timesteps (e.g. `1000.0` for `[0, 1]` flow sigmas
    /// or `1.0` for already-scaled `[0, 1000]` timesteps).
    pub time_scale: f32,
}
const _: () = assert!(size_of::<TimestepSinusoidalParams>() == 16);

fn check_len(kernel: &'static str, name: &'static str, actual: usize, min: usize) -> Result<()> {
    if actual < min {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, dims: &[usize], elem_bytes: usize) -> Result<usize> {
    let mut acc = elem_bytes;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

fn to_u32(kernel: &'static str, name: &'static str, value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("dimension `{name}` ({value}) exceeds u32::MAX"),
    })
}

/// Pre-compiled backend-generic DiT / Diffusion compute pipelines.
pub struct SharedDiffusionOps<B: Backend> {
    adaln_modulate_bf16: B::Kernel,
    gated_residual_add_bf16: B::Kernel,
    rope_nd_bf16: B::Kernel,
    timestep_sinusoidal_embed_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedDiffusionOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedDiffusionOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedDiffusionOps<B> {
    /// Resolves all 4 DiT / Diffusion kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or pipeline compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            adaln_modulate_bf16: lib.kernel("adaln_modulate_bf16")?,
            gated_residual_add_bf16: lib.kernel("gated_residual_add_bf16")?,
            rope_nd_bf16: lib.kernel("rope_nd_bf16")?,
            timestep_sinusoidal_embed_f32: lib.kernel("timestep_sinusoidal_embed_f32")?,
        })
    }

    /// Dispatches fused LayerNorm/RMSNorm + AdaLN modulation:
    /// `y[t, d] = norm(x[t])[d] * (1.0 + scale[cond_idx, d]) + shift[cond_idx, d]`.
    ///
    /// When `broadcast_cond` is `true`, `shift` and `scale` have shape `[1, hidden_dim]`;
    /// otherwise they have shape `[num_tokens, hidden_dim]`. `y` may safely alias `x`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions, non-positive/non-finite `eps`,
    /// or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn adaln_modulate_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        shift: B::View<'_>,
        scale: B::View<'_>,
        y: B::View<'_>,
        num_tokens: usize,
        hidden_dim: usize,
        broadcast_cond: bool,
        use_rmsnorm: bool,
        eps: f32,
    ) -> Result<()> {
        const K: &str = "SharedDiffusionOps::adaln_modulate_bf16";
        if num_tokens == 0 || hidden_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens and hidden_dim must be non-zero".to_owned(),
            });
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("eps must be finite and > 0, got {eps}"),
            });
        }
        let x_bytes = checked_bytes(K, &[num_tokens, hidden_dim], 2)?;
        let cond_rows = if broadcast_cond { 1 } else { num_tokens };
        let cond_bytes = checked_bytes(K, &[cond_rows, hidden_dim], 2)?;
        check_len(K, "x", x.len_bytes(), x_bytes)?;
        check_len(K, "shift", shift.len_bytes(), cond_bytes)?;
        check_len(K, "scale", scale.len_bytes(), cond_bytes)?;
        check_len(K, "y", y.len_bytes(), x_bytes)?;

        let params = AdaLnModulateParams {
            num_tokens: to_u32(K, "num_tokens", num_tokens)?,
            hidden_dim: to_u32(K, "hidden_dim", hidden_dim)?,
            broadcast_cond: u32::from(broadcast_cond),
            use_rmsnorm: u32::from(use_rmsnorm),
            eps,
            pad0: 0,
        };
        enc.set_kernel(&self.adaln_modulate_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, shift)?;
        enc.set_buffer(2, scale)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((num_tokens, 1, 1), (256, 1, 1))
    }

    /// Dispatches fused AdaLN-Zero residual gate:
    /// `out[t, d] = residual[t, d] + gate[cond_idx, d] * x[t, d]`.
    ///
    /// When `broadcast_gate` is `true`, `gate` has shape `[1, hidden_dim]`; otherwise
    /// `[num_tokens, hidden_dim]`. `out` may safely alias `residual` or `x`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_residual_add_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        residual: B::View<'_>,
        x: B::View<'_>,
        gate: B::View<'_>,
        out: B::View<'_>,
        num_tokens: usize,
        hidden_dim: usize,
        broadcast_gate: bool,
    ) -> Result<()> {
        const K: &str = "SharedDiffusionOps::gated_residual_add_bf16";
        if num_tokens == 0 || hidden_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens and hidden_dim must be non-zero".to_owned(),
            });
        }
        let tensor_bytes = checked_bytes(K, &[num_tokens, hidden_dim], 2)?;
        let gate_rows = if broadcast_gate { 1 } else { num_tokens };
        let gate_bytes = checked_bytes(K, &[gate_rows, hidden_dim], 2)?;
        check_len(K, "residual", residual.len_bytes(), tensor_bytes)?;
        check_len(K, "x", x.len_bytes(), tensor_bytes)?;
        check_len(K, "gate", gate.len_bytes(), gate_bytes)?;
        check_len(K, "out", out.len_bytes(), tensor_bytes)?;

        let params = GatedResidualAddParams {
            num_tokens: to_u32(K, "num_tokens", num_tokens)?,
            hidden_dim: to_u32(K, "hidden_dim", hidden_dim)?,
            broadcast_gate: u32::from(broadcast_gate),
            pad0: 0,
        };
        enc.set_kernel(&self.gated_residual_add_bf16)?;
        enc.set_buffer(0, residual)?;
        enc.set_buffer(1, x)?;
        enc.set_buffer(2, gate)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((num_tokens, 1, 1), (256, 1, 1))
    }

    /// Dispatches generalized 2D/3D Axial RoPE over `[num_tokens, num_heads, head_dim]` BF16
    /// tensors given per-token `pos_ids[num_tokens, 3]` (`i32` `(t, h, w)` coordinates).
    ///
    /// `axis_dims` specifies per-axis rotary pair counts `[d0, d1, d2]` with
    /// `2 * (d0 + d1 + d2) <= head_dim`. Channels past `2 * (d0 + d1 + d2)` pass through
    /// unmodified. `y` may safely alias `x` for in-place rotation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry, non-positive `theta`,
    /// axis pair overflow, or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_nd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        y: B::View<'_>,
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        axis_dims: [u32; 3],
        interleaved: bool,
        theta: f32,
    ) -> Result<()> {
        const K: &str = "SharedDiffusionOps::rope_nd_bf16";
        if num_tokens == 0 || num_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, num_heads must be non-zero and head_dim must be non-zero even"
                    .to_owned(),
            });
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("theta must be finite and > 0, got {theta}"),
            });
        }
        let pair_sum = u64::from(axis_dims[0])
            .checked_add(u64::from(axis_dims[1]))
            .and_then(|s| s.checked_add(u64::from(axis_dims[2])))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "axis_dims sum overflow".to_owned(),
            })?;
        let rot_channels = pair_sum
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "axis_dims channel count overflow".to_owned(),
            })?;
        if rot_channels > head_dim as u64 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "2 * sum(axis_dims) ({rot_channels}) exceeds head_dim ({head_dim})"
                ),
            });
        }

        let x_bytes = checked_bytes(K, &[num_tokens, num_heads, head_dim], 2)?;
        let pos_bytes = checked_bytes(K, &[num_tokens, 3], 4)?;
        check_len(K, "x", x.len_bytes(), x_bytes)?;
        check_len(K, "pos_ids", pos_ids.len_bytes(), pos_bytes)?;
        check_len(K, "y", y.len_bytes(), x_bytes)?;

        let params = RopeNdParams {
            num_tokens: to_u32(K, "num_tokens", num_tokens)?,
            num_heads: to_u32(K, "num_heads", num_heads)?,
            head_dim: to_u32(K, "head_dim", head_dim)?,
            axis_dims,
            interleaved: u32::from(interleaved),
            theta,
        };
        let total_pairs =
            num_heads
                .checked_mul(head_dim / 2)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "total_pairs overflow".to_owned(),
                })?;

        enc.set_kernel(&self.rope_nd_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, pos_ids)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((total_pairs.div_ceil(64), num_tokens, 1), (64, 1, 1))
    }

    /// Dispatches `[batch_size, dim]` FP32 sinusoidal timestep embeddings (`cos`/`sin` half-split
    /// matching diffusers / FLUX / DiT `get_timestep_embedding`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on `batch_size == 0`, `dim < 2`, invalid
    /// `max_period` / `time_scale`, or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn timestep_sinusoidal_embed_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        timesteps: B::View<'_>,
        out: B::View<'_>,
        batch_size: usize,
        dim: usize,
        max_period: f32,
        time_scale: f32,
    ) -> Result<()> {
        const K: &str = "SharedDiffusionOps::timestep_sinusoidal_embed_f32";
        if batch_size == 0 || dim < 2 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("batch_size must be > 0 and dim >= 2 (got {batch_size}, {dim})"),
            });
        }
        if !max_period.is_finite() || max_period <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("max_period must be finite and > 0, got {max_period}"),
            });
        }
        if !time_scale.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("time_scale must be finite, got {time_scale}"),
            });
        }
        let ts_bytes = checked_bytes(K, &[batch_size], 4)?;
        let out_bytes = checked_bytes(K, &[batch_size, dim], 4)?;
        check_len(K, "timesteps", timesteps.len_bytes(), ts_bytes)?;
        check_len(K, "out", out.len_bytes(), out_bytes)?;

        let params = TimestepSinusoidalParams {
            batch_size: to_u32(K, "batch_size", batch_size)?,
            dim: to_u32(K, "dim", dim)?,
            max_period,
            time_scale,
        };
        let half_d = dim / 2;
        enc.set_kernel(&self.timestep_sinusoidal_embed_f32)?;
        enc.set_buffer(0, timesteps)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((half_d.div_ceil(64), batch_size, 1), (64, 1, 1))
    }
}

/// Pure-Rust CPU reference execution of `adaln_modulate_bf16`, shared by `cpu_diffusion` and
/// host-side parity tests.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if slice lengths do not match `params`.
pub fn adaln_modulate_bf16_cpu(
    x: &[bf16],
    shift: &[bf16],
    scale: &[bf16],
    y: &mut [bf16],
    params: &AdaLnModulateParams,
) -> Result<()> {
    const K: &str = "adaln_modulate_bf16_cpu";
    let t = params.num_tokens as usize;
    let d = params.hidden_dim as usize;
    let total = t.checked_mul(d).ok_or_else(|| BackendError::InvalidArgs {
        kernel: K,
        reason: "num_tokens * hidden_dim overflow".to_owned(),
    })?;
    let cond_len = if params.broadcast_cond != 0 { d } else { total };
    if x.len() < total || y.len() < total || shift.len() < cond_len || scale.len() < cond_len {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "input or output slice shorter than params geometry".to_owned(),
        });
    }
    if d == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "hidden_dim must be non-zero".to_owned(),
        });
    }

    let d_f = d as f32;
    for row in 0..t {
        let base = row * d;
        let cond_base = if params.broadcast_cond != 0 { 0 } else { base };
        let (mean, inv_std) = if params.use_rmsnorm != 0 {
            let mut sum_sq = 0.0_f32;
            for j in 0..d {
                let v = x[base + j].to_f32();
                sum_sq = v.mul_add(v, sum_sq);
            }
            (0.0_f32, 1.0_f32 / (sum_sq / d_f + params.eps).sqrt())
        } else {
            let mut sum = 0.0_f32;
            for j in 0..d {
                sum += x[base + j].to_f32();
            }
            let mean = sum / d_f;
            let mut var_sum = 0.0_f32;
            for j in 0..d {
                let diff = x[base + j].to_f32() - mean;
                var_sum = diff.mul_add(diff, var_sum);
            }
            (mean, 1.0_f32 / (var_sum / d_f + params.eps).sqrt())
        };
        for j in 0..d {
            let norm_x = (x[base + j].to_f32() - mean) * inv_std;
            let out_v = norm_x.mul_add(
                1.0_f32 + scale[cond_base + j].to_f32(),
                shift[cond_base + j].to_f32(),
            );
            y[base + j] = bf16::from_f32(out_v);
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference execution of `gated_residual_add_bf16`, shared by `cpu_diffusion` and
/// host-side parity tests.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if slice lengths do not match `params`.
pub fn gated_residual_add_bf16_cpu(
    residual: &[bf16],
    x: &[bf16],
    gate: &[bf16],
    out: &mut [bf16],
    params: &GatedResidualAddParams,
) -> Result<()> {
    const K: &str = "gated_residual_add_bf16_cpu";
    let t = params.num_tokens as usize;
    let d = params.hidden_dim as usize;
    let total = t.checked_mul(d).ok_or_else(|| BackendError::InvalidArgs {
        kernel: K,
        reason: "num_tokens * hidden_dim overflow".to_owned(),
    })?;
    let gate_len = if params.broadcast_gate != 0 { d } else { total };
    if residual.len() < total || x.len() < total || out.len() < total || gate.len() < gate_len {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "input or output slice shorter than params geometry".to_owned(),
        });
    }
    for row in 0..t {
        let base = row * d;
        let gate_base = if params.broadcast_gate != 0 { 0 } else { base };
        for j in 0..d {
            let v = gate[gate_base + j]
                .to_f32()
                .mul_add(x[base + j].to_f32(), residual[base + j].to_f32());
            out[base + j] = bf16::from_f32(v);
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference execution of `rope_nd_bf16`, shared by `cpu_diffusion` and host-side
/// parity tests.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if slice lengths or axis counts are invalid.
pub fn rope_nd_bf16_cpu(
    x: &[bf16],
    pos_ids: &[i32],
    y: &mut [bf16],
    params: &RopeNdParams,
) -> Result<()> {
    const K: &str = "rope_nd_bf16_cpu";
    let t = params.num_tokens as usize;
    let h = params.num_heads as usize;
    let d = params.head_dim as usize;
    let total = t
        .checked_mul(h)
        .and_then(|v| v.checked_mul(d))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "tensor element count overflow".to_owned(),
        })?;
    let pos_len = t.checked_mul(3).ok_or_else(|| BackendError::InvalidArgs {
        kernel: K,
        reason: "pos_ids length overflow".to_owned(),
    })?;
    if x.len() < total || y.len() < total || pos_ids.len() < pos_len || !d.is_multiple_of(2) {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "invalid buffer length or odd head_dim".to_owned(),
        });
    }
    let d0 = params.axis_dims[0] as usize;
    let d1 = params.axis_dims[1] as usize;
    let d2 = params.axis_dims[2] as usize;
    let d01 = d0
        .checked_add(d1)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "axis_dims overflow".to_owned(),
        })?;
    let d012 = d01
        .checked_add(d2)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "axis_dims overflow".to_owned(),
        })?;
    let half_d = d / 2;
    if d012 > half_d {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "2 * sum(axis_dims) exceeds head_dim".to_owned(),
        });
    }

    for tok in 0..t {
        let p_t = pos_ids[tok * 3];
        let p_h = pos_ids[tok * 3 + 1];
        let p_w = pos_ids[tok * 3 + 2];
        let coords = [p_t, p_h, p_w];
        for head in 0..h {
            let base = (tok * h + head) * d;
            for pair in 0..half_d {
                if pair >= d012 {
                    let c0 = base + 2 * pair;
                    let c1 = c0 + 1;
                    y[c0] = x[c0];
                    y[c1] = x[c1];
                    continue;
                }
                let (axis, local_i, axis_d, axis_base) = if pair < d0 {
                    (0usize, pair, d0, 0usize)
                } else if pair < d01 {
                    (1usize, pair - d0, d1, 2 * d0)
                } else {
                    (2usize, pair - d01, d2, 2 * d01)
                };
                let inv_freq = params.theta.powf(-(local_i as f32) / (axis_d as f32));
                let ang = (coords[axis] as f32) * inv_freq;
                let (s, c) = ang.sin_cos();
                let (p0, p1) = if params.interleaved != 0 {
                    let idx = base + axis_base + 2 * local_i;
                    (idx, idx + 1)
                } else {
                    (
                        base + axis_base + local_i,
                        base + axis_base + axis_d + local_i,
                    )
                };
                let x0 = x[p0].to_f32();
                let x1 = x[p1].to_f32();
                y[p0] = bf16::from_f32(x0 * c - x1 * s);
                y[p1] = bf16::from_f32(x0 * s + x1 * c);
            }
        }
    }
    Ok(())
}

/// Pure-Rust CPU reference execution of `timestep_sinusoidal_embed_f32`, shared by `cpu_diffusion`
/// and host-side parity tests.
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if slice lengths or `dim < 2` are invalid.
pub fn timestep_sinusoidal_embed_f32_cpu(
    timesteps: &[f32],
    out: &mut [f32],
    params: &TimestepSinusoidalParams,
) -> Result<()> {
    const K: &str = "timestep_sinusoidal_embed_f32_cpu";
    let b_sz = params.batch_size as usize;
    let dim = params.dim as usize;
    let total = b_sz
        .checked_mul(dim)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "batch_size * dim overflow".to_owned(),
        })?;
    if dim < 2 || timesteps.len() < b_sz || out.len() < total {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "invalid dim or undersized slice".to_owned(),
        });
    }
    let half_d = dim / 2;
    let log_mp = params.max_period.ln();
    for (b, &t) in timesteps.iter().take(b_sz).enumerate() {
        let scaled_t = t * params.time_scale;
        let base = b * dim;
        for i in 0..half_d {
            let freq = (-log_mp * (i as f32) / (half_d as f32)).exp();
            let (s, c) = (scaled_t * freq).sin_cos();
            out[base + i] = c;
            out[base + half_d + i] = s;
        }
        if !dim.is_multiple_of(2) {
            out[base + dim - 1] = 0.0;
        }
    }
    Ok(())
}

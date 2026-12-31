//! Hyper-Connection normalization and fused inject-norm-down launchers on [`Qwen4Kernels`].

use tensa_core::{Backend, BackendError, KernelEncoder, QuantView, Result};

use super::{MarlinView, Qwen4Kernels};
use crate::params::{HcMixParams, HcNormParams};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes grouped RMSNorm `[S, HC*D] -> [S, HC*D]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_norm(
        &self,
        batch: &mut B::Batch,
        h: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_norm)?;
        batch.set_buffer(0, h)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
    }

    /// Encodes fused in-place residual inject + next grouped RMSNorm.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_inject_and_norm(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w: B::View<'_>,
        normed_out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_inject_norm)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, prev_x)?;
        batch.set_buffer(2, inject)?;
        batch.set_buffer(3, w)?;
        batch.set_buffer(4, normed_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
    }

    /// Encodes fused deferred residual inject (reading an L2-hot FP32 `[S, D]` MoE accumulator)
    /// + next grouped RMSNorm.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn hc_inject_and_norm_f32(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        prev_x_f32: B::View<'_>,
        inject: B::View<'_>,
        w: B::View<'_>,
        normed_out: B::View<'_>,
        params: HcNormParams,
    ) -> Result<()> {
        let Some(k) = &self.hc_inject_norm_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_and_norm_f32",
                reason: "FP32 MoE accumulator inject kernel unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, prev_x_f32)?;
        batch.set_buffer(2, inject)?;
        batch.set_buffer(3, w)?;
        batch.set_buffer(4, normed_out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((1, params.hc as usize, params.s as usize), (256, 1, 1))
    }

    /// Returns `true` when Apple Silicon Split-K=4 2-launch fused HC is loaded and supports the
    /// shape (`S = 1..=4`, `HC = 4`, `lowrank == 256`, `D <= 2048`, `D % 256 == 0`, `bits in
    /// {4, 6, 8}`, `G >= 32`).
    #[must_use]
    pub const fn can_fuse_hc_splitk4(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_bits: u32,
        up_bits: u32,
        down_g: u32,
        up_g: u32,
    ) -> bool {
        self.hc_splitk4_down.is_some()
            && self.hc_splitk4_f32_down.is_some()
            && self.hc_splitk4_up_mix.is_some()
            && matches!(s, 1..=4)
            && hc == 4
            && lowrank == 256
            && d > 0
            && d <= 2048
            && d.is_multiple_of(256)
            && matches!(down_bits, 8 | 6 | 4)
            && matches!(up_bits, 8 | 6 | 4)
            && down_g >= 32
            && up_g >= 32
            && down_g.is_power_of_two()
            && up_g.is_power_of_two()
            && d.is_multiple_of(down_g)
            && lowrank.is_multiple_of(up_g)
    }

    /// Launch 1 of Apple Silicon Split-K=4 2-launch fused HC (`hc_norm_down_splitk4[_f32]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unsupported or unavailable.
    pub fn hc_norm_down_splitk4<'h>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down: QuantView<'_, B>,
        hc_parts: B::View<'_>,
        params: HcNormParams,
        lowrank: u32,
        has_inject: bool,
        prev_is_f32: bool,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcSplitK4Params {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let ks = if prev_is_f32 {
            self.hc_splitk4_f32_down.as_ref()
        } else {
            self.hc_splitk4_down.as_ref()
        };
        let Some(kernels) = ks else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_norm_down_splitk4",
                reason: "Split-K=4 fused HC kernel not loaded".to_owned(),
            });
        };
        let slot = match down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_norm_down_splitk4",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        let ndg = lowrank.div_ceil(32).max(params.d / 256);
        let groups_y = (ndg + u32::from(emit_inject)) * params.hc;
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down.w_q)?;
        batch.set_buffer(7, down.scales)?;
        batch.set_buffer(8, down.biases)?;
        batch.set_buffer(9, hc_parts)?;
        batch.set_bytes(
            10,
            &HcSplitK4Params {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down.out_dim,
                lowrank,
                g: down.group_size,
                has_inject: u32::from(has_inject),
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups((1, groups_y as usize, params.s as usize), (256, 1, 1))
    }

    /// Launch 2 of Apple Silicon Split-K=4 2-launch fused HC (`hc_up_mix_splitk4_m{1..4}`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unsupported or unavailable.
    pub fn hc_up_mix_splitk4(
        &self,
        batch: &mut B::Batch,
        hc_parts: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        params: HcNormParams,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcSplitK4Params {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let Some(kernels) = &self.hc_splitk4_up_mix else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_mix_splitk4",
                reason: "Split-K=4 fused HC up_mix kernel not loaded".to_owned(),
            });
        };
        if !(1..=4).contains(&params.s) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_mix_splitk4",
                reason: format!("unsupported s={}", params.s),
            });
        }
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_mix_splitk4",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[(params.s - 1) as usize][slot])?;
        batch.set_buffer(0, hc_parts)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_buffer(6, inject_out)?;
        batch.set_bytes(
            7,
            &HcSplitK4Params {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down_dim,
                lowrank,
                g: up.group_size,
                has_inject: 0,
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups(((params.d as usize).div_ceil(8), 1, 1), (64, 1, 1))
    }

    /// Encodes standalone in-place Hyper-Connections inject add reading an L2-hot FP32 `[S, D]`
    /// MoE accumulator (`h[s, c, d] += bf16(x_f32[s, d]) * inject[s, c]`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn hc_inject_add_f32(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        x_f32: B::View<'_>,
        inject: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        let Some(k) = &self.hc_inject_add_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_add_f32",
                reason: "FP32 MoE accumulator inject_add kernel unavailable on this backend"
                    .to_owned(),
            });
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, x_f32)?;
        batch.set_buffer(2, inject)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads(
            (params.d as usize, params.hc as usize, params.s as usize),
            (tg_x, 1, 1),
        )
    }

    /// Whether the fused HC `inject + norm + down_proj + pre-SiLU` kernel supports this shape and
    /// bit-width.
    #[must_use]
    pub const fn can_fuse_hc_inject_norm_down(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        bits: u32,
        group_size: u32,
    ) -> bool {
        self.hc_inject_norm_down.is_some()
            && self.hc_up_post_mix_presilu.is_some()
            && matches!(s, 1..=4)
            && hc == 4
            && d > 0
            && d <= 2048
            && d.is_multiple_of(256)
            && matches!(bits, 8 | 6 | 4)
            && group_size > 0
            && (hc * d).is_multiple_of(8 * group_size)
    }

    /// Encodes fused HC `[optional inject into h_out] + grouped RMSNorm -> normed_out + down_proj`,
    /// pre-SiLU `w_silu_out` (f32 `[S, lowrank]`), and optional `inject_out` (`[S, HC]`) in ONE
    /// dispatch (`S = 1..=4`, 8 warps/block, NR=3 rows/block, ping-pong `h_in -> h_out`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// the shape/bit-width is unsupported.
    pub fn hc_inject_norm_down<'h, 'i>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x: B::View<'_>,
        inject: B::View<'i>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down: QuantView<'_, B>,
        w_silu_out: B::View<'_>,
        inject_out: B::View<'i>,
        params: HcNormParams,
        lowrank: u32,
        has_inject: bool,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcInjectNormDownParams {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let Some(kernels) = &self.hc_inject_norm_down else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: "fused HC inject+norm+down kernel not loaded on this backend".to_owned(),
            });
        };
        if !self.can_fuse_hc_inject_norm_down(
            params.s,
            params.hc,
            params.d,
            down.bits,
            down.group_size,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: format!(
                    "unsupported shape s={} hc={} d={} bits={} g={}",
                    params.s, params.hc, params.d, down.bits, down.group_size
                ),
            });
        }
        if has_inject && h_in == h_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: "h_in and h_out must not alias when has_inject is true".to_owned(),
            });
        }
        if has_inject && emit_inject && inject == inject_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down",
                reason: "inject and inject_out must not alias when both are active".to_owned(),
            });
        }
        let slot = match down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down.w_q)?;
        batch.set_buffer(7, down.scales)?;
        batch.set_buffer(8, down.biases)?;
        batch.set_buffer(9, w_silu_out)?;
        batch.set_buffer(10, inject_out)?;
        batch.set_bytes(
            11,
            &HcInjectNormDownParams {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down.out_dim,
                lowrank,
                g: down.group_size,
                has_inject: u32::from(has_inject),
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups(
            ((down.out_dim as usize).div_ceil(3), params.s as usize, 1),
            (32, 8, 1),
        )
    }

    /// Encodes fused HC FP32-inject (`prev_x` is `[S, D]` FP32 from MoE accumulator) + grouped
    /// RMSNorm -> `normed_out` + `down_proj` + pre-SiLU (`clade:RFC-129` M1 Fusion A).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// the shape/bit-width is unsupported.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_inject_norm_f32_down<'h, 'i>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x_f32: B::View<'_>,
        inject: B::View<'i>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down: QuantView<'_, B>,
        w_silu_out: B::View<'_>,
        inject_out: B::View<'i>,
        params: HcNormParams,
        lowrank: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcInjectNormDownParams {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            lowrank: u32,
            g: u32,
            has_inject: u32,
            emit_inject: u32,
            eps: f32,
        }
        let Some(kernels) = &self.hc_inject_norm_f32_down else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: "fused HC FP32 inject+norm+down kernel not loaded on this backend"
                    .to_owned(),
            });
        };
        if !self.can_fuse_hc_inject_norm_down(
            params.s,
            params.hc,
            params.d,
            down.bits,
            down.group_size,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: format!(
                    "unsupported shape s={} hc={} d={} bits={} g={}",
                    params.s, params.hc, params.d, down.bits, down.group_size
                ),
            });
        }
        if h_in == h_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: "h_in and h_out must not alias".to_owned(),
            });
        }
        if emit_inject && inject == inject_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_f32_down",
                reason: "inject and inject_out must not alias when both are active".to_owned(),
            });
        }
        let slot = match down.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_f32_down",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x_f32)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down.w_q)?;
        batch.set_buffer(7, down.scales)?;
        batch.set_buffer(8, down.biases)?;
        batch.set_buffer(9, w_silu_out)?;
        batch.set_buffer(10, inject_out)?;
        batch.set_bytes(
            11,
            &HcInjectNormDownParams {
                s: params.s,
                hc: params.hc,
                d: params.d,
                n: down.out_dim,
                lowrank,
                g: down.group_size,
                has_inject: 1,
                emit_inject: u32::from(emit_inject),
                eps: params.eps,
            },
        )?;
        batch.dispatch_threadgroups(
            ((down.out_dim as usize).div_ceil(3), params.s as usize, 1),
            (32, 8, 1),
        )
    }

    /// Whether the fused SM80+ Marlin HC `[none | bf16 | f32 inject] + norm + down_proj` kernel
    /// supports this shape and bit-width (`clade:RFC-129` M1 Fusion A).
    #[must_use]
    pub const fn can_fuse_hc_inject_norm_down_marlin(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        bits: u32,
    ) -> bool {
        self.marlin.is_some()
            && matches!(s, 1..=4)
            && hc == 4
            && d > 0
            && d <= 2048
            && d.is_multiple_of(128)
            && matches!(bits, 4 | 8)
    }

    /// Encodes fused SM80+ Marlin HC `[none | bf16 | f32 inject] + grouped RMSNorm -> normed_out
    /// + Marlin down_proj` (`inject_mode`: `0=none`, `1=bf16`, `2=f32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if Marlin is unavailable or buffers alias illegally.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_inject_norm_down_marlin<'h>(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'h>,
        h_out: B::View<'h>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        down_out: B::View<'_>,
        params: HcNormParams,
        inject_mode: u32,
    ) -> Result<()> {
        let Some(mk) = &self.marlin else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down_marlin",
                reason: "Marlin SM80+ kernels unavailable on this backend".to_owned(),
            });
        };
        if !self.can_fuse_hc_inject_norm_down_marlin(
            params.s,
            params.hc,
            params.d,
            down_marlin.bits,
        ) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down_marlin",
                reason: format!(
                    "unsupported shape s={} hc={} d={} bits={}",
                    params.s, params.hc, params.d, down_marlin.bits
                ),
            });
        }
        if inject_mode != 0 && h_in == h_out {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_inject_norm_down_marlin",
                reason: "h_in and h_out must not alias when inject_mode != 0".to_owned(),
            });
        }
        mk.hc_inject_norm_down_marlin(
            batch,
            h_in,
            h_out,
            prev_x,
            inject,
            w_norm,
            normed_out,
            down_marlin,
            down_out,
            params.s,
            params.hc,
            params.d,
            inject_mode,
            params.eps,
        )
    }
}

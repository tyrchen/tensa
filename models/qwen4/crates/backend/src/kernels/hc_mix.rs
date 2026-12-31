//! Hyper-Connection post-mix, fused up-post-mix, SwiGLU, and full RMSNorm launchers.

use tensa_core::{Backend, BackendError, KernelEncoder, QuantView, Result};

use super::Qwen4Kernels;
use crate::params::HcMixParams;

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes `w_out[S, lowrank] = silu(down[..lowrank] / HC)`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_scale_silu(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        w_out: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_scale_silu)?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, w_out)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (params.lowrank as usize).min(256);
        batch.dispatch_threads(
            (params.lowrank as usize, params.s as usize, 1),
            (tg_x, 1, 1),
        )
    }

    /// Encodes Hyper-Connections post-mix (`mixed[S, D]` + optional `inject[S, HC]`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_post_mix(
        &self,
        batch: &mut B::Batch,
        up: B::View<'_>,
        normed: B::View<'_>,
        down: B::View<'_>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_post_mix)?;
        batch.set_buffer(0, up)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, down)?;
        batch.set_buffer(3, mixed_out)?;
        batch.set_buffer(4, inject_out)?;
        batch.set_bytes(5, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads((params.d as usize, params.s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes standalone in-place `h += inject * x`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn hc_inject_add(
        &self,
        batch: &mut B::Batch,
        h_inout: B::View<'_>,
        x: B::View<'_>,
        inject: B::View<'_>,
        params: HcMixParams,
    ) -> Result<()> {
        batch.set_kernel(&self.hc_inject_add)?;
        batch.set_buffer(0, h_inout)?;
        batch.set_buffer(1, x)?;
        batch.set_buffer(2, inject)?;
        batch.set_bytes(3, &params)?;
        let tg_x = (params.d as usize).min(256);
        batch.dispatch_threads(
            (params.d as usize, params.hc as usize, params.s as usize),
            (tg_x, 1, 1),
        )
    }

    /// Encodes fused SwiGLU over concatenated `gate_up[S, 2*I] -> out[S, I]`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn swiglu_split_last(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        inter_dim: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SwigluParams {
            s: u32,
            i: u32,
        }
        batch.set_kernel(&self.swiglu_split)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &SwigluParams { s, i: inter_dim })?;
        let tg_x = (inter_dim as usize).min(256);
        batch.dispatch_threads((inter_dim as usize, s as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes mega-fused `S = 1` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
    /// in ONE single dispatch (eliminating 162 dispatches/token + `[S, 8192]` DRAM traffic!).
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `up.bits` is not in `{8, 6, 4}`.
    pub fn hc_up_post_mix_fused(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        self.hc_up_post_mix_fused_m(
            batch,
            down,
            normed,
            up,
            mixed_out,
            inject_out,
            1,
            hc,
            d,
            lowrank,
            down_dim,
            emit_inject,
        )
    }

    /// Whether [`Self::hc_up_post_mix_fused_m`] supports this sequence length and bit-width.
    #[must_use]
    pub const fn can_fuse_hc_up_post_mix_m(&self, s: u32, bits: u32) -> bool {
        matches!(bits, 8 | 6 | 4) && matches!(s, 1..=4)
    }

    /// Encodes mega-fused `S = 1..4` Hyper-Connections `scale_silu + up_proj + post_mix + inject`
    /// in ONE single dispatch (`clade:RFC-69`), eliminating 162 dispatches/cycle and `[S, 8192]`
    /// DRAM writes.
    ///
    /// # Errors
    ///
    /// Returns [`crate::BackendError::InvalidArgs`] if `s` is not in `1..=4` or `up.bits` is not in
    /// `{8, 6, 4}`.
    pub fn hc_up_post_mix_fused_m(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcUpFusedParams {
            hc: u32,
            d: u32,
            lowrank: u32,
            down_dim: u32,
            g: u32,
            emit_inject: u32,
        }
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_fused",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        if !(1..=4).contains(&s) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_fused",
                reason: format!("unsupported s={s} (expected 1..=4)"),
            });
        }
        batch.set_kernel(&self.hc_up_post_mix_fused[(s - 1) as usize][slot])?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_buffer(6, inject_out)?;
        batch.set_bytes(
            7,
            &HcUpFusedParams {
                hc,
                d,
                lowrank,
                down_dim,
                g: up.group_size,
                emit_inject: u32::from(emit_inject),
            },
        )?;
        let nr = self.quant.tuning().rows.hc_up[(s - 1) as usize].max(1) as usize;
        let num_sgs = (d as usize).div_ceil(nr);
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
    }

    /// Encodes pre-SiLU `S = 1..4` HC `up_proj + post_mix`, reading `w_silu` (`f32 [S, lowrank]`)
    /// emitted by [`Self::hc_inject_norm_down`] with zero shared memory and zero prologue barriers.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the backend did not enable the fused kernel or
    /// `s`/`up.bits` is unsupported.
    pub fn hc_up_post_mix_presilu_m(
        &self,
        batch: &mut B::Batch,
        w_silu: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcUpFusedParams {
            hc: u32,
            d: u32,
            lowrank: u32,
            down_dim: u32,
            g: u32,
            emit_inject: u32,
        }
        let Some(kernels) = &self.hc_up_post_mix_presilu else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_presilu",
                reason: "pre-SiLU HC up+post_mix kernel not loaded on this backend".to_owned(),
            });
        };
        if !(1..=4).contains(&s) {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_presilu",
                reason: format!("unsupported s={s} (expected 1..=4)"),
            });
        }
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_presilu",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[(s - 1) as usize][slot])?;
        batch.set_buffer(0, w_silu)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_bytes(
            6,
            &HcUpFusedParams {
                hc,
                d,
                lowrank,
                down_dim,
                g: up.group_size,
                emit_inject: 0,
            },
        )?;
        let nr = self.quant.tuning().rows.hc_up[(s - 1) as usize].max(1) as usize;
        let num_sgs = (d as usize).div_ceil(nr);
        let grid_y = num_sgs.div_ceil(4) * 4;
        batch.dispatch_threads((32, grid_y, 1), (32, 4, 1))
    }

    /// Returns `true` when the SM80+ Tensor Core fused `scale_silu + hc.up + post_mix + inject`
    /// kernel is loaded and supports the given shape (`s >= 5`, `hc == 4`, `lowrank <= 256`,
    /// `lowrank % 32 == 0`, `d % 16 == 0`, `bits in {8, 6, 4}`, `group_size >= 16`).
    #[must_use]
    pub const fn can_fuse_hc_up_post_mix_tc(
        &self,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        bits: u32,
        group_size: u32,
    ) -> bool {
        self.hc_up_post_mix_tc.is_some()
            && s >= 5
            && hc == 4
            && lowrank > 0
            && lowrank <= 256
            && lowrank.is_multiple_of(32)
            && d > 0
            && d.is_multiple_of(16)
            && matches!(bits, 8 | 6 | 4)
            && group_size >= 16
    }

    /// Encodes SM80+ BF16 Tensor Core fused `hc_scale_silu + hc.up + hc_post_mix + inject` for
    /// `s >= 5`, eliminating 2 kernel launches, 2 barriers, and the `hc_up[S, HC*D]` DRAM
    /// round-trip on every HC block.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable or `up.bits` is invalid.
    pub fn hc_up_post_mix_tc(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: QuantView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcUpTcParams {
            s: u32,
            hc: u32,
            d: u32,
            lowrank: u32,
            down_dim: u32,
            g: u32,
            emit_inject: u32,
        }
        let Some(kernels) = &self.hc_up_post_mix_tc else {
            return Err(BackendError::InvalidArgs {
                kernel: "hc_up_post_mix_tc",
                reason: "Tensor Core HC up+post_mix kernel not loaded on this backend".to_owned(),
            });
        };
        let slot = match up.bits {
            8 => 0,
            6 => 1,
            4 => 2,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_tc",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        batch.set_kernel(&kernels[slot])?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_q)?;
        batch.set_buffer(3, up.scales)?;
        batch.set_buffer(4, up.biases)?;
        batch.set_buffer(5, mixed_out)?;
        batch.set_buffer(6, inject_out)?;
        batch.set_bytes(
            7,
            &HcUpTcParams {
                s,
                hc,
                d,
                lowrank,
                down_dim,
                g: up.group_size,
                emit_inject: u32::from(emit_inject),
            },
        )?;
        let tg_x = (d as usize).div_ceil(16);
        let tg_y = (s as usize).div_ceil(16);
        batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))
    }

    /// Encodes full-vector BF16 RMSNorm `[S, D]` (used by MTP `pre_fc_norm_embedding` &
    /// `pre_fc_norm_hidden`).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn rms_norm_full(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        s: u32,
        d: u32,
        eps: f32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FullRmsParams {
            s: u32,
            d: u32,
            eps: f32,
        }
        batch.set_kernel(&self.rms_norm_full)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &FullRmsParams { s, d, eps })?;
        batch.dispatch_threadgroups((1, s as usize, 1), (256, 1, 1))
    }
}

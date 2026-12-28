//! Mamba-2 Selective State Space (SSD) Training Forward & Backward Operators
//! (`clade:DES-545` §2.3 #7, §4.4; `clade:PLAN-125` PR-5.2).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

fn check_bytes(
    kernel: &'static str,
    name: &'static str,
    actual: usize,
    dims: &[usize],
    elem_bytes: usize,
) -> Result<()> {
    let mut req = elem_bytes;
    for &d in dims {
        req = req
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!("buffer `{name}` byte size overflow"),
            })?;
    }
    if actual < req {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < {req} bytes"),
        });
    }
    Ok(())
}

/// Maximum SSD backward checkpoint chunk size (`32`).
pub const MAMBA2_BWD_CHUNK_MAX: usize = 32;

/// `#[repr(C)]` parameters for `mamba2_conv1d_silu_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2ConvTrainParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T`.
    pub seq_len: u32,
    /// Channel width `C`.
    pub channels: u32,
    /// Causal kernel width `K`.
    pub kernel_size: u32,
    /// Non-zero when bias is applied.
    pub has_bias: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for `mamba2_chunked_ssd_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2SsdTrainParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T`.
    pub seq_len: u32,
    /// Number of Mamba-2 heads `H` (or channels `D` for Mamba-1 `selective_scan_ssm`).
    pub num_heads: u32,
    /// Per-head dimension `P` (`1` for Mamba-1 `selective_scan_ssm`).
    pub head_dim: u32,
    /// Number of B/C groups `G` (`H % G == 0`).
    pub n_groups: u32,
    /// State dimension `N`.
    pub n_state: u32,
    /// Checkpoint chunk size (`1..=32`).
    pub chunk_size: u32,
    /// Number of chunks (`ceil(T / chunk_size)`).
    pub num_chunks: u32,
}

/// `#[repr(C)]` parameters for `mamba2_grouped_rmsnorm_gated_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mamba2GatedNormTrainParams {
    /// Flattened token rows (`B * T`).
    pub rows: u32,
    /// Expanded channel dimension `d_inner`.
    pub d_inner: u32,
    /// Number of independent RMSNorm groups (`d_inner % n_groups == 0`).
    pub n_groups: u32,
    /// RMSNorm epsilon (`1e-5`).
    pub eps: f32,
}

/// Pre-compiled Mamba-2 training forward & backward pipelines bound to a [`Backend`].
pub struct SharedMamba2BwdOps<B: Backend> {
    is_cuda: bool,
    conv1d_silu_fwd: B::Kernel,
    conv1d_silu_bwd_dx: B::Kernel,
    conv1d_silu_bwd_scatter: B::Kernel,
    chunked_ssd_fwd: B::Kernel,
    chunked_ssd_bwd: B::Kernel,
    grouped_rmsnorm_gated_fwd: B::Kernel,
    grouped_rmsnorm_gated_bwd: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedMamba2BwdOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMamba2BwdOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedMamba2BwdOps<B> {
    /// Looks up all Mamba-2 training kernels from `library`.
    ///
    /// # Errors
    /// Propagates missing kernel errors.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Self::from_library_for_device(library, false)
    }

    /// Looks up all Mamba-2 training kernels with backend-specific CTA geometry (`is_cuda`).
    ///
    /// # Errors
    /// Propagates missing kernel errors.
    pub fn from_library_for_device(library: &B::Library, is_cuda: bool) -> Result<Self> {
        Ok(Self {
            is_cuda,
            conv1d_silu_fwd: library.kernel("mamba2_conv1d_silu_fwd_f32")?,
            conv1d_silu_bwd_dx: library.kernel("mamba2_conv1d_silu_bwd_dx_f32")?,
            conv1d_silu_bwd_scatter: library.kernel("mamba2_conv1d_silu_bwd_scatter_f32")?,
            chunked_ssd_fwd: library.kernel("mamba2_chunked_ssd_fwd_f32")?,
            chunked_ssd_bwd: library.kernel("mamba2_chunked_ssd_bwd_f32")?,
            grouped_rmsnorm_gated_fwd: library.kernel("mamba2_grouped_rmsnorm_gated_fwd_f32")?,
            grouped_rmsnorm_gated_bwd: library.kernel("mamba2_grouped_rmsnorm_gated_bwd_f32")?,
        })
    }

    /// Encodes causal depthwise Conv1d + optional bias + SiLU forward.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: B::View<'_>,
        pre_silu: B::View<'_>,
        out: B::View<'_>,
        p: Mamba2ConvTrainParams,
    ) -> Result<()> {
        let (bs, t, ch, k) = (
            p.batch as usize,
            p.seq_len as usize,
            p.channels as usize,
            p.kernel_size as usize,
        );
        check_bytes(
            "mamba2_conv1d_silu_fwd",
            "x",
            x.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        check_bytes("mamba2_conv1d_silu_fwd", "w", w.len_bytes(), &[ch, k], 4)?;
        if p.has_bias != 0 {
            check_bytes("mamba2_conv1d_silu_fwd", "bias", bias.len_bytes(), &[ch], 4)?;
        }
        check_bytes(
            "mamba2_conv1d_silu_fwd",
            "pre_silu",
            pre_silu.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        check_bytes(
            "mamba2_conv1d_silu_fwd",
            "out",
            out.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        let total = bs * t * ch;
        if total == 0 || k == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.conv1d_silu_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, pre_silu)?;
        enc.set_buffer(4, out)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
    }

    /// Stage 1 of causal depthwise Conv1d + SiLU backward: computes `d_pre_out = dy * dsilu(pre)`.
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn conv1d_silu_bwd_pre<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        pre_silu: B::View<'_>,
        dy: B::View<'_>,
        d_pre_out: B::View<'_>,
        p: Mamba2ConvTrainParams,
    ) -> Result<()> {
        let (bs, t, ch) = (p.batch as usize, p.seq_len as usize, p.channels as usize);
        check_bytes(
            "mamba2_conv1d_silu_bwd_pre",
            "pre_silu",
            pre_silu.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        check_bytes(
            "mamba2_conv1d_silu_bwd_pre",
            "dy",
            dy.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        check_bytes(
            "mamba2_conv1d_silu_bwd_pre",
            "d_pre_out",
            d_pre_out.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        let total = bs * t * ch;
        if total == 0 || p.kernel_size == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.conv1d_silu_bwd_dx)?;
        enc.set_buffer(0, pre_silu)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, d_pre_out)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
    }

    /// Stage 2 of causal depthwise Conv1d + SiLU backward: computes exact `dx`, `dw`, `db`.
    /// Callers MUST zero `dw` and `db` before dispatch.
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_silu_bwd_scatter<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_pre: B::View<'_>,
        x: B::View<'_>,
        w: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        p: Mamba2ConvTrainParams,
    ) -> Result<()> {
        let (bs, t, ch, k) = (
            p.batch as usize,
            p.seq_len as usize,
            p.channels as usize,
            p.kernel_size as usize,
        );
        check_bytes(
            "mamba2_conv1d_silu_bwd_scatter",
            "d_pre",
            d_pre.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        check_bytes(
            "mamba2_conv1d_silu_bwd_scatter",
            "x",
            x.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        check_bytes(
            "mamba2_conv1d_silu_bwd_scatter",
            "w",
            w.len_bytes(),
            &[ch, k],
            4,
        )?;
        check_bytes(
            "mamba2_conv1d_silu_bwd_scatter",
            "dx",
            dx.len_bytes(),
            &[bs, t, ch],
            4,
        )?;
        check_bytes(
            "mamba2_conv1d_silu_bwd_scatter",
            "dw",
            dw.len_bytes(),
            &[ch, k],
            4,
        )?;
        if p.has_bias != 0 {
            check_bytes(
                "mamba2_conv1d_silu_bwd_scatter",
                "db",
                db.len_bytes(),
                &[ch],
                4,
            )?;
        }
        let total = bs * t * ch;
        if total == 0 || k == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.conv1d_silu_bwd_scatter)?;
        enc.set_buffer(0, d_pre)?;
        enc.set_buffer(1, x)?;
        enc.set_buffer(2, w)?;
        enc.set_buffer(3, dx)?;
        enc.set_buffer(4, dw)?;
        enc.set_buffer(5, db)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
    }

    fn validate_ssd(p: &Mamba2SsdTrainParams) -> Result<()> {
        if p.n_groups == 0 || !p.num_heads.is_multiple_of(p.n_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "mamba2_chunked_ssd",
                reason: format!(
                    "num_heads={} must be divisible by n_groups={}",
                    p.num_heads, p.n_groups
                ),
            });
        }
        if p.chunk_size == 0 || (p.chunk_size as usize) > MAMBA2_BWD_CHUNK_MAX {
            return Err(BackendError::InvalidArgs {
                kernel: "mamba2_chunked_ssd",
                reason: format!(
                    "chunk_size={} out of range 1..={MAMBA2_BWD_CHUNK_MAX}",
                    p.chunk_size
                ),
            });
        }
        if p.seq_len > 0 {
            let expected = p.seq_len.div_ceil(p.chunk_size);
            if p.num_chunks != expected {
                return Err(BackendError::InvalidArgs {
                    kernel: "mamba2_chunked_ssd",
                    reason: format!(
                        "num_chunks={} != ceil(seq_len={} / chunk_size={})={expected}",
                        p.num_chunks, p.seq_len, p.chunk_size
                    ),
                });
            }
        }
        Ok(())
    }

    /// Encodes chunked checkpointed SSD forward pass. Callers MUST zero `y_out`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ssd_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        u: B::View<'_>,
        dt: B::View<'_>,
        a_neg: B::View<'_>,
        b_mat: B::View<'_>,
        c_mat: B::View<'_>,
        d_skip: B::View<'_>,
        chunk_states: B::View<'_>,
        y_out: B::View<'_>,
        p: Mamba2SsdTrainParams,
    ) -> Result<()> {
        Self::validate_ssd(&p)?;
        let (bs, t, nh, hd, ng, ns, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.num_heads as usize,
            p.head_dim as usize,
            p.n_groups as usize,
            p.n_state as usize,
            p.num_chunks as usize,
        );
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "u",
            u.len_bytes(),
            &[bs, t, nh, hd],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "dt",
            dt.len_bytes(),
            &[bs, t, nh],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "a_neg",
            a_neg.len_bytes(),
            &[nh, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "b_mat",
            b_mat.len_bytes(),
            &[bs, t, ng, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "c_mat",
            c_mat.len_bytes(),
            &[bs, t, ng, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "d_skip",
            d_skip.len_bytes(),
            &[nh],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "chunk_states",
            chunk_states.len_bytes(),
            &[bs, nc, nh, hd, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_fwd",
            "y_out",
            y_out.len_bytes(),
            &[bs, t, nh, hd],
            4,
        )?;
        let total = bs * nh * hd * ns;
        if total == 0 || t == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.chunked_ssd_fwd)?;
        enc.set_buffer(0, u)?;
        enc.set_buffer(1, dt)?;
        enc.set_buffer(2, a_neg)?;
        enc.set_buffer(3, b_mat)?;
        enc.set_buffer(4, c_mat)?;
        enc.set_buffer(5, d_skip)?;
        enc.set_buffer(6, chunk_states)?;
        enc.set_buffer(7, y_out)?;
        enc.set_bytes(8, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((bs * nh, hd.div_ceil(4), 1), (128, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    /// Encodes chunked checkpointed SSD backward pass. Callers MUST zero all output gradient
    /// buffers.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ssd_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        u: B::View<'_>,
        dt: B::View<'_>,
        a_neg: B::View<'_>,
        b_mat: B::View<'_>,
        c_mat: B::View<'_>,
        d_skip: B::View<'_>,
        chunk_states: B::View<'_>,
        dy: B::View<'_>,
        d_u: B::View<'_>,
        d_dt: B::View<'_>,
        d_a: B::View<'_>,
        d_b: B::View<'_>,
        d_c: B::View<'_>,
        d_d: B::View<'_>,
        p: Mamba2SsdTrainParams,
    ) -> Result<()> {
        Self::validate_ssd(&p)?;
        let (bs, t, nh, hd, ng, ns, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.num_heads as usize,
            p.head_dim as usize,
            p.n_groups as usize,
            p.n_state as usize,
            p.num_chunks as usize,
        );
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "u",
            u.len_bytes(),
            &[bs, t, nh, hd],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "dt",
            dt.len_bytes(),
            &[bs, t, nh],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "a_neg",
            a_neg.len_bytes(),
            &[nh, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "b_mat",
            b_mat.len_bytes(),
            &[bs, t, ng, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "c_mat",
            c_mat.len_bytes(),
            &[bs, t, ng, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "d_skip",
            d_skip.len_bytes(),
            &[nh],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "chunk_states",
            chunk_states.len_bytes(),
            &[bs, nc, nh, hd, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "dy",
            dy.len_bytes(),
            &[bs, t, nh, hd],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "d_u",
            d_u.len_bytes(),
            &[bs, t, nh, hd],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "d_dt",
            d_dt.len_bytes(),
            &[bs, t, nh],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "d_a",
            d_a.len_bytes(),
            &[nh, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "d_b",
            d_b.len_bytes(),
            &[bs, t, ng, ns],
            4,
        )?;
        check_bytes(
            "mamba2_chunked_ssd_bwd",
            "d_c",
            d_c.len_bytes(),
            &[bs, t, ng, ns],
            4,
        )?;
        check_bytes("mamba2_chunked_ssd_bwd", "d_d", d_d.len_bytes(), &[nh], 4)?;
        let total = bs * nh * hd * ns;
        if total == 0 || t == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.chunked_ssd_bwd)?;
        enc.set_buffer(0, u)?;
        enc.set_buffer(1, dt)?;
        enc.set_buffer(2, a_neg)?;
        enc.set_buffer(3, b_mat)?;
        enc.set_buffer(4, c_mat)?;
        enc.set_buffer(5, d_skip)?;
        enc.set_buffer(6, chunk_states)?;
        enc.set_buffer(7, dy)?;
        enc.set_buffer(8, d_u)?;
        enc.set_buffer(9, d_dt)?;
        enc.set_buffer(10, d_a)?;
        enc.set_buffer(11, d_b)?;
        enc.set_buffer(12, d_c)?;
        enc.set_buffer(13, d_d)?;
        enc.set_bytes(14, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((bs * nh, hd.div_ceil(4), 1), (128, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    /// Encodes `MambaRMSNormGated` forward (`RMSNorm_grouped(x * silu(z)) * w`).
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_rmsnorm_gated_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        z: B::View<'_>,
        w: B::View<'_>,
        inv_rms_out: B::View<'_>,
        y_out: B::View<'_>,
        p: Mamba2GatedNormTrainParams,
    ) -> Result<()> {
        if p.d_inner == 0 || p.n_groups == 0 || !p.d_inner.is_multiple_of(p.n_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "mamba2_grouped_rmsnorm_gated_fwd",
                reason: format!("d_inner={} invalid for n_groups={}", p.d_inner, p.n_groups),
            });
        }
        let (rows, d, ng) = (p.rows as usize, p.d_inner as usize, p.n_groups as usize);
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_fwd",
            "x",
            x.len_bytes(),
            &[rows, d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_fwd",
            "z",
            z.len_bytes(),
            &[rows, d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_fwd",
            "w",
            w.len_bytes(),
            &[d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_fwd",
            "inv_rms_out",
            inv_rms_out.len_bytes(),
            &[rows, ng],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_fwd",
            "y_out",
            y_out.len_bytes(),
            &[rows, d],
            4,
        )?;
        let total = rows * ng;
        if total == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.grouped_rmsnorm_gated_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, z)?;
        enc.set_buffer(2, w)?;
        enc.set_buffer(3, inv_rms_out)?;
        enc.set_buffer(4, y_out)?;
        enc.set_bytes(5, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((total.div_ceil(8), 1, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    /// Encodes `MambaRMSNormGated` backward (`dx`, `dz`, `dw`). Callers MUST zero `dw`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_rmsnorm_gated_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        z: B::View<'_>,
        w: B::View<'_>,
        inv_rms_in: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dz: B::View<'_>,
        dw: B::View<'_>,
        p: Mamba2GatedNormTrainParams,
    ) -> Result<()> {
        if p.d_inner == 0 || p.n_groups == 0 || !p.d_inner.is_multiple_of(p.n_groups) {
            return Err(BackendError::InvalidArgs {
                kernel: "mamba2_grouped_rmsnorm_gated_bwd",
                reason: format!("d_inner={} invalid for n_groups={}", p.d_inner, p.n_groups),
            });
        }
        let (rows, d, ng) = (p.rows as usize, p.d_inner as usize, p.n_groups as usize);
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "x",
            x.len_bytes(),
            &[rows, d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "z",
            z.len_bytes(),
            &[rows, d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "w",
            w.len_bytes(),
            &[d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "inv_rms_in",
            inv_rms_in.len_bytes(),
            &[rows, ng],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "dy",
            dy.len_bytes(),
            &[rows, d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "dx",
            dx.len_bytes(),
            &[rows, d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "dz",
            dz.len_bytes(),
            &[rows, d],
            4,
        )?;
        check_bytes(
            "mamba2_grouped_rmsnorm_gated_bwd",
            "dw",
            dw.len_bytes(),
            &[d],
            4,
        )?;
        let total = rows * ng;
        if total == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.grouped_rmsnorm_gated_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, z)?;
        enc.set_buffer(2, w)?;
        enc.set_buffer(3, inv_rms_in)?;
        enc.set_buffer(4, dy)?;
        enc.set_buffer(5, dx)?;
        enc.set_buffer(6, dz)?;
        enc.set_buffer(7, dw)?;
        enc.set_bytes(8, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((total.div_ceil(8), 1, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }
}

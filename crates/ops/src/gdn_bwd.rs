//! Qwen4 Training Forward & Backward Operators (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2).
//!
//! Provides backend-generic CUDA/Metal/CPU kernels for:
//! - Gated DeltaNet chunked checkpointed recurrence forward & backward
//! - Hyper-Connections multi-stream residual mixing forward & backward
//! - QSA block-sparse causal attention forward & backward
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

/// Maximum key head dimension supported by [`SharedGdnBwdOps`].
pub const GDN_MAX_DK: usize = 128;

/// `#[repr(C)]` parameters for `gdn_chunked_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnTrainParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T`.
    pub seq_len: u32,
    /// Key/query head count `Hk`.
    pub hk: u32,
    /// Value head count `Hv` (`Hv % Hk == 0`).
    pub hv: u32,
    /// Key head dimension `Dk` (`<= 128`).
    pub dk: u32,
    /// Value head dimension `Dv`.
    pub dv: u32,
    /// Checkpoint chunk size.
    pub chunk_size: u32,
    /// Number of chunks (`ceil(T / chunk_size)`).
    pub num_chunks: u32,
}

/// `#[repr(C)]` parameters for `hc_mix_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HcMixTrainParams {
    /// Token rows `N`.
    pub num_tokens: u32,
    /// Hyper-Connections stream count `HC`.
    pub hc: u32,
    /// Per-stream hidden dimension `D`.
    pub hidden_dim: u32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for `qsa_sparse_attn_{fwd,bwd}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsaSparseAttnParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Query heads `Hq`.
    pub hq: u32,
    /// KV heads `Hkv` (`Hq % Hkv == 0`).
    pub hkv: u32,
    /// Sequence length `S`.
    pub seq_len: u32,
    /// Head dimension `D`.
    pub head_dim: u32,
    /// Sparse KV block size.
    pub block_size: u32,
    /// Selected top blocks per query position.
    pub top_b: u32,
    /// Attention scale `1 / sqrt(D)`.
    pub scale: f32,
}

/// Pre-compiled Qwen4 training forward & backward pipelines bound to a [`Backend`].
pub struct SharedGdnBwdOps<B: Backend> {
    is_cuda: bool,
    gdn_chunked_fwd: B::Kernel,
    gdn_chunked_bwd: B::Kernel,
    hc_mix_fwd: B::Kernel,
    hc_mix_bwd: B::Kernel,
    qsa_sparse_attn_fwd: B::Kernel,
    qsa_sparse_attn_bwd: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedGdnBwdOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedGdnBwdOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedGdnBwdOps<B> {
    /// Looks up all Qwen4 training kernels from `library`.
    ///
    /// # Errors
    /// Propagates missing kernel errors.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Self::from_library_for_device(library, false)
    }

    /// Looks up all Qwen4 training kernels with backend-specific CTA geometry (`is_cuda`).
    ///
    /// # Errors
    /// Propagates missing kernel errors.
    pub fn from_library_for_device(library: &B::Library, is_cuda: bool) -> Result<Self> {
        Ok(Self {
            is_cuda,
            gdn_chunked_fwd: library.kernel("gdn_chunked_fwd_f32")?,
            gdn_chunked_bwd: library.kernel("gdn_chunked_bwd_f32")?,
            hc_mix_fwd: library.kernel("hc_mix_fwd_f32")?,
            hc_mix_bwd: library.kernel("hc_mix_bwd_f32")?,
            qsa_sparse_attn_fwd: library.kernel("qsa_sparse_attn_fwd_f32")?,
            qsa_sparse_attn_bwd: library.kernel("qsa_sparse_attn_bwd_f32")?,
        })
    }

    fn validate_gdn(p: &GdnTrainParams) -> Result<()> {
        if p.hk == 0 || !p.hv.is_multiple_of(p.hk) {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_chunked",
                reason: format!("hv={} must be divisible by hk={}", p.hv, p.hk),
            });
        }
        if p.dk == 0 || (p.dk as usize) > GDN_MAX_DK {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_chunked",
                reason: format!("dk={} out of range 1..={GDN_MAX_DK}", p.dk),
            });
        }
        if p.chunk_size == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_chunked",
                reason: "chunk_size must be > 0".to_owned(),
            });
        }
        if p.seq_len > 0 {
            let expected_chunks = p.seq_len.div_ceil(p.chunk_size);
            if p.num_chunks != expected_chunks {
                return Err(BackendError::InvalidArgs {
                    kernel: "gdn_chunked",
                    reason: format!(
                        "num_chunks={} != ceil(seq_len={} / chunk_size={})={expected_chunks}",
                        p.num_chunks, p.seq_len, p.chunk_size
                    ),
                });
            }
        }
        Ok(())
    }

    /// Encodes Gated DeltaNet chunked forward pass.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunked_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        g: B::View<'_>,
        beta: B::View<'_>,
        chunk_states: B::View<'_>,
        out: B::View<'_>,
        p: GdnTrainParams,
    ) -> Result<()> {
        Self::validate_gdn(&p)?;
        let (bs, t, hk, hv, dk, dv, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.hk as usize,
            p.hv as usize,
            p.dk as usize,
            p.dv as usize,
            p.num_chunks as usize,
        );
        check_bytes("gdn_chunked_fwd", "q", q.len_bytes(), &[bs, t, hk, dk], 4)?;
        check_bytes("gdn_chunked_fwd", "k", k.len_bytes(), &[bs, t, hk, dk], 4)?;
        check_bytes("gdn_chunked_fwd", "v", v.len_bytes(), &[bs, t, hv, dv], 4)?;
        check_bytes("gdn_chunked_fwd", "g", g.len_bytes(), &[bs, t, hv], 4)?;
        check_bytes("gdn_chunked_fwd", "beta", beta.len_bytes(), &[bs, t, hv], 4)?;
        check_bytes(
            "gdn_chunked_fwd",
            "chunk_states",
            chunk_states.len_bytes(),
            &[bs, nc, hv, dv, dk],
            4,
        )?;
        check_bytes(
            "gdn_chunked_fwd",
            "out",
            out.len_bytes(),
            &[bs, t, hv, dv],
            4,
        )?;
        let total = bs * hv * dv;
        if total == 0 || t == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.gdn_chunked_fwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, g)?;
        enc.set_buffer(4, beta)?;
        enc.set_buffer(5, chunk_states)?;
        enc.set_buffer(6, out)?;
        enc.set_bytes(7, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((total.div_ceil(8), 1, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    /// Encodes Gated DeltaNet chunked backward pass. Callers MUST zero `dq`, `dk`, `dg`, `dbeta`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_chunked_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        g: B::View<'_>,
        beta: B::View<'_>,
        chunk_states: B::View<'_>,
        dout: B::View<'_>,
        chunk_scratch: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        dg: B::View<'_>,
        dbeta: B::View<'_>,
        p: GdnTrainParams,
    ) -> Result<()> {
        Self::validate_gdn(&p)?;
        let (bs, t, hk, hv, dk_n, dv_n, csz, nc) = (
            p.batch as usize,
            p.seq_len as usize,
            p.hk as usize,
            p.hv as usize,
            p.dk as usize,
            p.dv as usize,
            p.chunk_size as usize,
            p.num_chunks as usize,
        );
        check_bytes("gdn_chunked_bwd", "q", q.len_bytes(), &[bs, t, hk, dk_n], 4)?;
        check_bytes("gdn_chunked_bwd", "k", k.len_bytes(), &[bs, t, hk, dk_n], 4)?;
        check_bytes("gdn_chunked_bwd", "v", v.len_bytes(), &[bs, t, hv, dv_n], 4)?;
        check_bytes("gdn_chunked_bwd", "g", g.len_bytes(), &[bs, t, hv], 4)?;
        check_bytes("gdn_chunked_bwd", "beta", beta.len_bytes(), &[bs, t, hv], 4)?;
        check_bytes(
            "gdn_chunked_bwd",
            "chunk_states",
            chunk_states.len_bytes(),
            &[bs, nc, hv, dv_n, dk_n],
            4,
        )?;
        check_bytes(
            "gdn_chunked_bwd",
            "dout",
            dout.len_bytes(),
            &[bs, t, hv, dv_n],
            4,
        )?;
        check_bytes(
            "gdn_chunked_bwd",
            "chunk_scratch",
            chunk_scratch.len_bytes(),
            &[bs, hv, dv_n, csz, dk_n],
            4,
        )?;
        check_bytes(
            "gdn_chunked_bwd",
            "dq",
            dq.len_bytes(),
            &[bs, t, hk, dk_n],
            4,
        )?;
        check_bytes(
            "gdn_chunked_bwd",
            "dk",
            dk.len_bytes(),
            &[bs, t, hk, dk_n],
            4,
        )?;
        check_bytes(
            "gdn_chunked_bwd",
            "dv",
            dv.len_bytes(),
            &[bs, t, hv, dv_n],
            4,
        )?;
        check_bytes("gdn_chunked_bwd", "dg", dg.len_bytes(), &[bs, t, hv], 4)?;
        check_bytes(
            "gdn_chunked_bwd",
            "dbeta",
            dbeta.len_bytes(),
            &[bs, t, hv],
            4,
        )?;
        let total = bs * hv * dv_n;
        if total == 0 || t == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.gdn_chunked_bwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, g)?;
        enc.set_buffer(4, beta)?;
        enc.set_buffer(5, chunk_states)?;
        enc.set_buffer(6, dout)?;
        enc.set_buffer(7, chunk_scratch)?;
        enc.set_buffer(8, dq)?;
        enc.set_buffer(9, dk)?;
        enc.set_buffer(10, dv)?;
        enc.set_buffer(11, dg)?;
        enc.set_buffer(12, dbeta)?;
        enc.set_bytes(13, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((bs * hv, dv_n.div_ceil(8), 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    /// Encodes Hyper-Connections multi-stream residual mixing forward.
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        branch: B::View<'_>,
        alpha: B::View<'_>,
        beta: B::View<'_>,
        out: B::View<'_>,
        p: HcMixTrainParams,
    ) -> Result<()> {
        let (nt, hc, hd) = (p.num_tokens as usize, p.hc as usize, p.hidden_dim as usize);
        check_bytes("hc_mix_fwd", "x", x.len_bytes(), &[nt, hc, hd], 4)?;
        check_bytes("hc_mix_fwd", "branch", branch.len_bytes(), &[nt, hd], 4)?;
        check_bytes("hc_mix_fwd", "alpha", alpha.len_bytes(), &[nt, hc, hc], 4)?;
        check_bytes("hc_mix_fwd", "beta", beta.len_bytes(), &[nt, hc], 4)?;
        check_bytes("hc_mix_fwd", "out", out.len_bytes(), &[nt, hc, hd], 4)?;
        let total = nt * hc * hd;
        if total == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.hc_mix_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, branch)?;
        enc.set_buffer(2, alpha)?;
        enc.set_buffer(3, beta)?;
        enc.set_buffer(4, out)?;
        enc.set_bytes(5, &p)?;
        if self.is_cuda {
            let work = nt * hd.div_ceil(4);
            enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    /// Encodes Hyper-Connections multi-stream residual mixing backward. Callers MUST zero
    /// `dalpha` and `dbeta`.
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        branch: B::View<'_>,
        alpha: B::View<'_>,
        beta: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dbranch: B::View<'_>,
        dalpha: B::View<'_>,
        dbeta: B::View<'_>,
        p: HcMixTrainParams,
    ) -> Result<()> {
        let (nt, hc, hd) = (p.num_tokens as usize, p.hc as usize, p.hidden_dim as usize);
        check_bytes("hc_mix_bwd", "x", x.len_bytes(), &[nt, hc, hd], 4)?;
        check_bytes("hc_mix_bwd", "branch", branch.len_bytes(), &[nt, hd], 4)?;
        check_bytes("hc_mix_bwd", "alpha", alpha.len_bytes(), &[nt, hc, hc], 4)?;
        check_bytes("hc_mix_bwd", "beta", beta.len_bytes(), &[nt, hc], 4)?;
        check_bytes("hc_mix_bwd", "dy", dy.len_bytes(), &[nt, hc, hd], 4)?;
        check_bytes("hc_mix_bwd", "dx", dx.len_bytes(), &[nt, hc, hd], 4)?;
        check_bytes("hc_mix_bwd", "dbranch", dbranch.len_bytes(), &[nt, hd], 4)?;
        check_bytes("hc_mix_bwd", "dalpha", dalpha.len_bytes(), &[nt, hc, hc], 4)?;
        check_bytes("hc_mix_bwd", "dbeta", dbeta.len_bytes(), &[nt, hc], 4)?;
        let total = nt * hd;
        if total == 0 || hc == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.hc_mix_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, branch)?;
        enc.set_buffer(2, alpha)?;
        enc.set_buffer(3, beta)?;
        enc.set_buffer(4, dy)?;
        enc.set_buffer(5, dx)?;
        enc.set_buffer(6, dbranch)?;
        enc.set_buffer(7, dalpha)?;
        enc.set_buffer(8, dbeta)?;
        enc.set_bytes(9, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((nt, 1, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    fn validate_qsa(kernel: &'static str, p: &QsaSparseAttnParams) -> Result<()> {
        if p.hkv == 0 || !p.hq.is_multiple_of(p.hkv) {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!("hq={} must be divisible by hkv={}", p.hq, p.hkv),
            });
        }
        if p.block_size == 0 {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: "block_size must be > 0".to_owned(),
            });
        }
        Ok(())
    }

    /// Encodes QSA block-sparse causal attention forward.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_attn_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        block_indices: B::View<'_>,
        out: B::View<'_>,
        lse_out: B::View<'_>,
        p: QsaSparseAttnParams,
    ) -> Result<()> {
        Self::validate_qsa("qsa_sparse_attn_fwd", &p)?;
        let (bs, hq, hkv, s, d, tb) = (
            p.batch as usize,
            p.hq as usize,
            p.hkv as usize,
            p.seq_len as usize,
            p.head_dim as usize,
            p.top_b as usize,
        );
        check_bytes(
            "qsa_sparse_attn_fwd",
            "q",
            q.len_bytes(),
            &[bs, hq, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_fwd",
            "k",
            k.len_bytes(),
            &[bs, hkv, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_fwd",
            "v",
            v.len_bytes(),
            &[bs, hkv, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_fwd",
            "block_indices",
            block_indices.len_bytes(),
            &[bs, s, tb],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_fwd",
            "out",
            out.len_bytes(),
            &[bs, hq, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_fwd",
            "lse_out",
            lse_out.len_bytes(),
            &[bs, hq, s],
            4,
        )?;
        let total = bs * hq * s;
        if total == 0 || d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.qsa_sparse_attn_fwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, block_indices)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse_out)?;
        enc.set_bytes(6, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((s.div_ceil(8), bs * hq, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }

    /// Encodes QSA block-sparse causal attention backward. Callers MUST zero `dk` and `dv`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_attn_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        block_indices: B::View<'_>,
        out: B::View<'_>,
        lse_in: B::View<'_>,
        dout: B::View<'_>,
        dq: B::View<'_>,
        dk: B::View<'_>,
        dv: B::View<'_>,
        p: QsaSparseAttnParams,
    ) -> Result<()> {
        Self::validate_qsa("qsa_sparse_attn_bwd", &p)?;
        let (bs, hq, hkv, s, d, tb) = (
            p.batch as usize,
            p.hq as usize,
            p.hkv as usize,
            p.seq_len as usize,
            p.head_dim as usize,
            p.top_b as usize,
        );
        check_bytes(
            "qsa_sparse_attn_bwd",
            "q",
            q.len_bytes(),
            &[bs, hq, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "k",
            k.len_bytes(),
            &[bs, hkv, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "v",
            v.len_bytes(),
            &[bs, hkv, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "block_indices",
            block_indices.len_bytes(),
            &[bs, s, tb],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "out",
            out.len_bytes(),
            &[bs, hq, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "lse_in",
            lse_in.len_bytes(),
            &[bs, hq, s],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "dout",
            dout.len_bytes(),
            &[bs, hq, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "dq",
            dq.len_bytes(),
            &[bs, hq, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "dk",
            dk.len_bytes(),
            &[bs, hkv, s, d],
            4,
        )?;
        check_bytes(
            "qsa_sparse_attn_bwd",
            "dv",
            dv.len_bytes(),
            &[bs, hkv, s, d],
            4,
        )?;
        let total = bs * hq * s;
        if total == 0 || d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.qsa_sparse_attn_bwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, block_indices)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse_in)?;
        enc.set_buffer(6, dout)?;
        enc.set_buffer(7, dq)?;
        enc.set_buffer(8, dk)?;
        enc.set_buffer(9, dv)?;
        enc.set_bytes(10, &p)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((s.div_ceil(8), bs * hkv, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((total, 1, 1), (total.min(256), 1, 1))
        }
    }
}

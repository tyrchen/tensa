//! Backend-generic dense BF16 linear, normalization, embedding, activation, and elementwise
//! compute dispatchers over [`tensa_core::Backend`] (`clade:RFC-109`).
//!
//! Works uniformly across Apple Metal (Metal 2.4 / 3.1 / 4.0 / 4.1 NAX) and NVIDIA CUDA
//! (SM80+ Tensor Cores) directly on [`Backend::Batch`] and [`Backend::View`], allowing model
//! crates to share `tensa-ops`'s `dense_bf16.{cu,metal}` kernels with zero duplicated shader
//! sources and zero per-backend `#[cfg]` dispatch branches.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, DeviceBuffer, DeviceKind, DeviceView, KernelEncoder, KernelLibrary,
    Placement, Result,
};

fn to_u32(field: &'static str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel: field,
        reason: format!("dimension {v} exceeds u32::MAX"),
    })
}

fn checked_bytes(
    field: &'static str,
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> Result<usize> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: field,
            reason: format!("byte size overflow for {rows}x{cols} (elem={elem_bytes}B)"),
        })
}

fn check_view_bytes<V: DeviceView>(field: &'static str, view: V, need: usize) -> Result<()> {
    if view.len_bytes() < need {
        return Err(BackendError::InvalidArgs {
            kernel: field,
            reason: format!(
                "buffer view too small ({} < {need} bytes)",
                view.len_bytes()
            ),
        });
    }
    Ok(())
}

/// Pre-compiled backend-generic dense BF16 compute pipelines from `tensa-ops`
/// (`dense_bf16.{cu,metal}`).
///
/// All pipelines are resolved once in [`Self::from_library`] and cached directly in struct fields
/// so hot-path dispatches incur zero allocations, zero locks, and zero string lookups.
pub struct SharedDenseBf16Ops<B: Backend> {
    is_cuda: bool,
    dummy_buf: B::Buffer,
    bf16_gemv: B::Kernel,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemm: B::Kernel,
    bf16_gemm_bm32_bn64: Option<B::Kernel>,
    bf16_gemm_bm64: Option<B::Kernel>,
    bf16_gemm_nax: Option<B::Kernel>,
    bf16_gemm_nax_bm64: Option<B::Kernel>,
    bf16_gemm_nax_bm32_bn32: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm32: Option<B::Kernel>,
    bf16_gemm_nax_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm16: Option<B::Kernel>,
    bf16_gemm_nax_splitk_bm8: Option<B::Kernel>,
    embed_lookup_bf16: B::Kernel,
    rmsnorm_bf16: B::Kernel,
    add_rmsnorm_bf16: B::Kernel,
    swiglu_bf16: B::Kernel,
    swiglu_split_bf16: B::Kernel,
    silu_bf16: B::Kernel,
    add_scaled_bf16: B::Kernel,
    f32_to_bf16: B::Kernel,
    bf16_to_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedDenseBf16Ops<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedDenseBf16Ops")
            .field("is_cuda", &self.is_cuda)
            .field("has_nax", &self.bf16_gemm_nax.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedDenseBf16Ops<B> {
    /// Resolves and caches all shared dense BF16 compute pipelines from an already-loaded
    /// `tensa-ops` kernel library bound to `dev`.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy-buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let caps = dev.caps();
        let is_cuda = caps.kind == DeviceKind::Cuda;
        let has_matrix_units = caps.has_matrix_units;
        Ok(Self {
            is_cuda,
            dummy_buf: dev.alloc_buffer(64, Placement::Device)?,
            bf16_gemv: lib.kernel("bf16_gemv")?,
            bf16_gemv_smallm: lib.kernel("bf16_gemv_smallm")?,
            bf16_gemm: lib.kernel("bf16_gemm")?,
            bf16_gemm_bm32_bn64: (!is_cuda)
                .then(|| lib.kernel("bf16_gemm_bm32_bn64").ok())
                .flatten(),
            bf16_gemm_bm64: (!is_cuda)
                .then(|| lib.kernel("bf16_gemm_bm64").ok())
                .flatten(),
            bf16_gemm_nax: has_matrix_units
                .then(|| lib.kernel("bf16_gemm_nax").ok())
                .flatten(),
            bf16_gemm_nax_bm64: (!is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_nax_bm64").ok())
                .flatten(),
            bf16_gemm_nax_bm32_bn32: (!is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_nax_bm32_bn32").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm32: (!is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_nax_splitk_bm32").ok())
                .flatten(),
            bf16_gemm_nax_bm16: (!is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_nax_bm16").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm16: (!is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_nax_splitk_bm16").ok())
                .flatten(),
            bf16_gemm_nax_splitk_bm8: (!is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_nax_splitk_bm8").ok())
                .flatten(),
            embed_lookup_bf16: lib.kernel("embed_lookup_bf16")?,
            rmsnorm_bf16: lib.kernel("rmsnorm_bf16")?,
            add_rmsnorm_bf16: lib.kernel("add_rmsnorm_bf16")?,
            swiglu_bf16: lib.kernel("swiglu_bf16")?,
            swiglu_split_bf16: lib.kernel("swiglu_split_bf16")?,
            silu_bf16: lib.kernel("silu_bf16")?,
            add_scaled_bf16: lib.kernel("add_scaled_bf16")?,
            f32_to_bf16: lib.kernel("f32_to_bf16")?,
            bf16_to_f32: lib.kernel("bf16_to_f32")?,
        })
    }

    /// Whether hardware matrix units (Metal 4 NAX or CUDA SM80+ Tensor Cores) are active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.bf16_gemm_nax.is_some()
    }

    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])`.
    ///
    /// Automatically dispatches `bf16_gemv` (`m == 1`), `bf16_gemv_smallm` (`2..=4`), Metal 4 NAX
    /// / CUDA SM80+ Tensor Core `bf16_gemm_nax*`, or tiled `bf16_gemm`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or out-of-bounds views.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        y: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        allow_nax: bool,
    ) -> Result<()> {
        check_view_bytes("linear_bf16.x", x, checked_bytes("linear_bf16.x", m, k, 2)?)?;
        check_view_bytes(
            "linear_bf16.weight",
            weight,
            checked_bytes("linear_bf16.weight", n, k, 2)?,
        )?;
        check_view_bytes("linear_bf16.y", y, checked_bytes("linear_bf16.y", m, n, 2)?)?;
        if let Some(b) = bias {
            check_view_bytes(
                "linear_bf16.bias",
                b,
                checked_bytes("linear_bf16.bias", 1, n, 2)?,
            )?;
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }

        let m_u = to_u32("linear_bf16.m", m)?;
        let k_u = to_u32("linear_bf16.k", k)?;
        let n_u = to_u32("linear_bf16.n", n)?;
        let has_bias = u32::from(bias.is_some());
        let bind_bias = |enc: &mut B::Batch| match bias {
            Some(b) => enc.set_buffer(2, b),
            None => enc.set_buffer(2, self.dummy_buf.view()),
        };

        if m == 1 {
            batch.set_kernel(&self.bf16_gemv)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, weight)?;
            bind_bias(batch)?;
            batch.set_buffer(3, y)?;
            batch.set_bytes(4, &k_u)?;
            batch.set_bytes(5, &n_u)?;
            batch.set_bytes(6, &has_bias)?;
            return batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }

        if (2..=4).contains(&m) {
            batch.set_kernel(&self.bf16_gemv_smallm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, weight)?;
            bind_bias(batch)?;
            batch.set_buffer(3, y)?;
            batch.set_bytes(4, &m_u)?;
            batch.set_bytes(5, &k_u)?;
            batch.set_bytes(6, &n_u)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
        }

        if self.is_cuda {
            if allow_nax
                && m >= 64
                && n >= 64
                && let Some(ref nax) = self.bf16_gemm_nax
            {
                batch.set_kernel(nax)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, weight)?;
                bind_bias(batch)?;
                batch.set_buffer(3, y)?;
                batch.set_bytes(4, &m_u)?;
                batch.set_bytes(5, &k_u)?;
                batch.set_bytes(6, &n_u)?;
                batch.set_bytes(7, &has_bias)?;
                return batch
                    .dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
            }
            batch.set_kernel(&self.bf16_gemm)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, weight)?;
            bind_bias(batch)?;
            batch.set_buffer(3, y)?;
            batch.set_bytes(4, &m_u)?;
            batch.set_bytes(5, &k_u)?;
            batch.set_bytes(6, &n_u)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }

        if allow_nax && let Some(ref nax_32) = self.bf16_gemm_nax {
            let (kern, grid) = if m <= 8
                && k >= 256
                && let Some(ref p) = self.bf16_gemm_nax_splitk_bm8
            {
                (p, (n.div_ceil(16), m.div_ceil(8), 1))
            } else if m <= 16
                && n <= 1024
                && k >= 512
                && let Some(ref p) = self.bf16_gemm_nax_splitk_bm16
            {
                (p, (n.div_ceil(16), m.div_ceil(16), 1))
            } else if m <= 16
                && let Some(ref p) = self.bf16_gemm_nax_bm16
            {
                (p, (n.div_ceil(64), m.div_ceil(16), 1))
            } else if m <= 32
                && n <= 1024
                && k >= 512
                && let Some(ref p) = self.bf16_gemm_nax_splitk_bm32
            {
                (p, (n.div_ceil(16), m.div_ceil(32), 1))
            } else if m <= 32
                && n <= 4096
                && let Some(ref p) = self.bf16_gemm_nax_bm32_bn32
            {
                (p, (n.div_ceil(32), m.div_ceil(32), 1))
            } else if m >= 64
                && n >= 64
                && let Some(ref p) = self.bf16_gemm_nax_bm64
            {
                (p, (n.div_ceil(64), m.div_ceil(64), 1))
            } else {
                (nax_32, (n.div_ceil(64), m.div_ceil(32), 1))
            };
            batch.set_kernel(kern)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, weight)?;
            bind_bias(batch)?;
            batch.set_buffer(3, y)?;
            batch.set_bytes(4, &m_u)?;
            batch.set_bytes(5, &k_u)?;
            batch.set_bytes(6, &n_u)?;
            batch.set_bytes(7, &has_bias)?;
            return batch.dispatch_threadgroups(grid, (128, 1, 1));
        }

        let (kern, grid) = if m >= 64
            && n >= 64
            && (m.is_multiple_of(64) || m % 64 > 32)
            && let Some(ref p) = self.bf16_gemm_bm64
        {
            (p, (n.div_ceil(64), m.div_ceil(64), 1))
        } else if m >= 17
            && n >= 64
            && let Some(ref p) = self.bf16_gemm_bm32_bn64
        {
            (p, (n.div_ceil(64), m.div_ceil(32), 1))
        } else {
            (&self.bf16_gemm, (n.div_ceil(32), m.div_ceil(32), 1))
        };
        batch.set_kernel(kern)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, weight)?;
        bind_bias(batch)?;
        batch.set_buffer(3, y)?;
        batch.set_bytes(4, &m_u)?;
        batch.set_bytes(5, &k_u)?;
        batch.set_bytes(6, &n_u)?;
        batch.set_bytes(7, &has_bias)?;
        batch.dispatch_threadgroups(grid, (128, 1, 1))
    }

    /// Encodes BF16 embedding lookup `out[seq_len, embed_dim] = table[ids] * scale`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or out-of-bounds views.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_bf16(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        table: B::View<'_>,
        out: B::View<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        check_view_bytes("embed.ids", ids, checked_bytes("embed.ids", 1, seq_len, 4)?)?;
        check_view_bytes(
            "embed.table",
            table,
            checked_bytes("embed.table", vocab_size, embed_dim, 2)?,
        )?;
        check_view_bytes(
            "embed.out",
            out,
            checked_bytes("embed.out", seq_len, embed_dim, 2)?,
        )?;
        if seq_len == 0 || embed_dim == 0 {
            return Ok(());
        }
        let s_u = to_u32("embed.seq_len", seq_len)?;
        let d_u = to_u32("embed.embed_dim", embed_dim)?;
        let v_u = to_u32("embed.vocab_size", vocab_size)?;
        batch.set_kernel(&self.embed_lookup_bf16)?;
        batch.set_buffer(0, ids)?;
        batch.set_buffer(1, table)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &s_u)?;
        batch.set_bytes(4, &d_u)?;
        batch.set_bytes(5, &v_u)?;
        batch.set_bytes(6, &scale)?;
        batch.dispatch_threads((embed_dim, seq_len, 1), (64, 4, 1))
    }

    /// Encodes per-row BF16 RMSNorm `y[rows, d_dim] = weight * rmsnorm(x, eps)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero `d_dim` or out-of-bounds views.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        weight: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if d_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "rmsnorm_bf16",
                reason: "d_dim must be non-zero".to_owned(),
            });
        }
        check_view_bytes("rmsnorm.x", x, checked_bytes("rmsnorm.x", rows, d_dim, 2)?)?;
        check_view_bytes(
            "rmsnorm.w",
            weight,
            checked_bytes("rmsnorm.w", 1, d_dim, 2)?,
        )?;
        check_view_bytes("rmsnorm.y", y, checked_bytes("rmsnorm.y", rows, d_dim, 2)?)?;
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("rmsnorm.d", d_dim)?;
        batch.set_kernel(&self.rmsnorm_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, weight)?;
        batch.set_buffer(2, y)?;
        batch.set_bytes(3, &d_u)?;
        batch.set_bytes(4, &eps)?;
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes fused scaled residual add + RMSNorm:
    /// `res_out = a + scale * b` and `norm_out = weight * rmsnorm(res_out, eps)`.
    /// `res_out` may safely alias `a`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero `d_dim` or out-of-bounds views.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16(
        &self,
        batch: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        weight: B::View<'_>,
        res_out: B::View<'_>,
        norm_out: B::View<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if d_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "add_rmsnorm_bf16",
                reason: "d_dim must be non-zero".to_owned(),
            });
        }
        let io_need = checked_bytes("add_rmsnorm.io", rows, d_dim, 2)?;
        check_view_bytes("add_rmsnorm.a", a, io_need)?;
        check_view_bytes("add_rmsnorm.b", b, io_need)?;
        check_view_bytes(
            "add_rmsnorm.w",
            weight,
            checked_bytes("add_rmsnorm.w", 1, d_dim, 2)?,
        )?;
        check_view_bytes("add_rmsnorm.res_out", res_out, io_need)?;
        check_view_bytes("add_rmsnorm.norm_out", norm_out, io_need)?;
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("add_rmsnorm.d", d_dim)?;
        batch.set_kernel(&self.add_rmsnorm_bf16)?;
        batch.set_buffer(0, a)?;
        batch.set_buffer(1, b)?;
        batch.set_buffer(2, weight)?;
        batch.set_buffer(3, res_out)?;
        batch.set_buffer(4, norm_out)?;
        batch.set_bytes(5, &scale)?;
        batch.set_bytes(6, &d_u)?;
        batch.set_bytes(7, &eps)?;
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes elementwise SwiGLU `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds views.
    pub fn swiglu_bf16(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let need = checked_bytes("swiglu.count", 1, count, 2)?;
        check_view_bytes("swiglu.gate", gate, need)?;
        check_view_bytes("swiglu.up", up, need)?;
        check_view_bytes("swiglu.out", out, need)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("swiglu.count", count)?;
        batch.set_kernel(&self.swiglu_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Encodes fused split SwiGLU from concatenated `[rows, 2 * inter]` Gate+Up output:
    /// `out[r, c] = silu(gate_up[r, c]) * gate_up[r, inter + c]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or out-of-bounds views.
    pub fn swiglu_split_bf16(
        &self,
        batch: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        let two_inter = inter
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "swiglu_split_bf16",
                reason: "inter * 2 overflow".to_owned(),
            })?;
        check_view_bytes(
            "swiglu_split.gate_up",
            gate_up,
            checked_bytes("swiglu_split.gate_up", rows, two_inter, 2)?,
        )?;
        check_view_bytes(
            "swiglu_split.out",
            out,
            checked_bytes("swiglu_split.out", rows, inter, 2)?,
        )?;
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let r_u = to_u32("swiglu_split.rows", rows)?;
        let i_u = to_u32("swiglu_split.inter", inter)?;
        batch.set_kernel(&self.swiglu_split_bf16)?;
        batch.set_buffer(0, gate_up)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &r_u)?;
        batch.set_bytes(3, &i_u)?;
        batch.dispatch_threads((inter, rows, 1), (64, 4, 1))
    }

    /// Encodes elementwise `out[i] = silu(x[i])`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds views.
    pub fn silu_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let need = checked_bytes("silu.count", 1, count, 2)?;
        check_view_bytes("silu.x", x, need)?;
        check_view_bytes("silu.out", out, need)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("silu.count", count)?;
        batch.set_kernel(&self.silu_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Encodes scaled residual add `dst[i] = a[i] + scale * b[i]` (`dst` may safely alias `a`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds views.
    pub fn add_scaled_bf16(
        &self,
        batch: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        dst: B::View<'_>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        let need = checked_bytes("add_scaled.count", 1, count, 2)?;
        check_view_bytes("add_scaled.a", a, need)?;
        check_view_bytes("add_scaled.b", b, need)?;
        check_view_bytes("add_scaled.dst", dst, need)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("add_scaled.count", count)?;
        batch.set_kernel(&self.add_scaled_bf16)?;
        batch.set_buffer(0, a)?;
        batch.set_buffer(1, b)?;
        batch.set_buffer(2, dst)?;
        batch.set_bytes(3, &scale)?;
        batch.set_bytes(4, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Converts FP32 view `src[count]` to BF16 view `dst[count]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds views.
    pub fn f32_to_bf16(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        check_view_bytes(
            "f32_to_bf16.src",
            src,
            checked_bytes("f32_to_bf16.src", 1, count, 4)?,
        )?;
        check_view_bytes(
            "f32_to_bf16.dst",
            dst,
            checked_bytes("f32_to_bf16.dst", 1, count, 2)?,
        )?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("f32_to_bf16.count", count)?;
        batch.set_kernel(&self.f32_to_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Converts BF16 view `src[count]` to FP32 view `dst[count]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds views.
    pub fn bf16_to_f32(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        check_view_bytes(
            "bf16_to_f32.src",
            src,
            checked_bytes("bf16_to_f32.src", 1, count, 2)?,
        )?;
        check_view_bytes(
            "bf16_to_f32.dst",
            dst,
            checked_bytes("bf16_to_f32.dst", 1, count, 4)?,
        )?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("bf16_to_f32.count", count)?;
        batch.set_kernel(&self.bf16_to_f32)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }
}

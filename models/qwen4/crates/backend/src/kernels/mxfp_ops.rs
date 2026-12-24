//! Metal 4.1 hardware multi-plane MXFP4 / MXFP8 / W4A8 NAX + portable SIMT `q512` kernel
//! launchers (`clade:RES-236` P0-3).

use tensa_core::{
    Backend, BackendError, DeviceBuffer, KernelEncoder, KernelLibrary, Placement, QuantWeight,
    Result,
};

use crate::mxfp::{MxfpFormat, MxfpMatParams, MxfpWeight, MxfpWeightView, RequantMxParams};

/// Optional MXFP4 / MXFP8 / Int4Row (W4A8) kernels loaded from Qwen4's shader library.
///
/// Portable SIMT `q512` + on-GPU requantizers load on all Metal tiers (M1–M5+); hardware
/// multi-plane NAX kernels load automatically on Metal 4.1 (`macOS 27+` / M5+) and stay `None`
/// on M1–M4 / CUDA without error.
#[derive(Debug)]
pub(crate) struct MxfpKernels<B: Backend> {
    requant_mxfp4: B::Kernel,
    requant_mxfp8: B::Kernel,
    requant_int4_row: B::Kernel,
    mxfp4_simt: B::Kernel,
    mxfp4_simt_m8: B::Kernel,
    mxfp8_simt: B::Kernel,
    int4_row_simt: B::Kernel,
    mxfp4_simt_swiglu: B::Kernel,
    mxfp4_nax_16x64: Option<B::Kernel>,
    mxfp4_nax_64x64: Option<B::Kernel>,
    mxfp8_nax_16x64: Option<B::Kernel>,
    mxfp8_nax_64x64: Option<B::Kernel>,
    int4_row_nax_w4a8_64x64: Option<B::Kernel>,
    mxfp4_nax_swiglu_16x64: Option<B::Kernel>,
    mxfp4_nax_swiglu_64x64: Option<B::Kernel>,
}

impl<B: Backend> MxfpKernels<B> {
    /// Loads portable MXFP/Int4Row kernels (returning `None` on backends without them, e.g. CUDA)
    /// and optionally attaches Metal 4.1 hardware multi-plane NAX kernels when present in `lib`.
    pub(crate) fn load(lib: &B::Library) -> Option<Self> {
        let requant_mxfp4 = lib.kernel("requantize_affine_to_mxfp4").ok()?;
        let requant_mxfp8 = lib.kernel("requantize_affine_to_mxfp8").ok()?;
        let requant_int4_row = lib.kernel("requantize_affine_to_int4_row").ok()?;
        let mxfp4_simt = lib.kernel("mxfp4_simt_q512_bf16").ok()?;
        let mxfp4_simt_m8 = lib.kernel("mxfp4_simt_m8_bf16").ok()?;
        let mxfp8_simt = lib.kernel("mxfp8_simt_q512_bf16").ok()?;
        let int4_row_simt = lib.kernel("int4_row_simt_q512_bf16").ok()?;
        let mxfp4_simt_swiglu = lib.kernel("mxfp4_simt_swiglu_bf16").ok()?;
        Some(Self {
            requant_mxfp4,
            requant_mxfp8,
            requant_int4_row,
            mxfp4_simt,
            mxfp4_simt_m8,
            mxfp8_simt,
            int4_row_simt,
            mxfp4_simt_swiglu,
            mxfp4_nax_16x64: lib.kernel("mxfp4_nax_16x64_bf16").ok(),
            mxfp4_nax_64x64: lib.kernel("mxfp4_nax_64x64_bf16").ok(),
            mxfp8_nax_16x64: lib.kernel("mxfp8_nax_16x64_bf16").ok(),
            mxfp8_nax_64x64: lib.kernel("mxfp8_nax_64x64_bf16").ok(),
            int4_row_nax_w4a8_64x64: lib.kernel("int4_row_nax_w4a8_64x64_bf16").ok(),
            mxfp4_nax_swiglu_16x64: lib.kernel("mxfp4_nax_swiglu_16x64_bf16").ok(),
            mxfp4_nax_swiglu_64x64: lib.kernel("mxfp4_nax_swiglu_64x64_bf16").ok(),
        })
    }

    #[must_use]
    pub(crate) const fn has_metal41_nax(&self) -> bool {
        self.mxfp4_nax_64x64.is_some()
            && self.mxfp8_nax_64x64.is_some()
            && self.int4_row_nax_w4a8_64x64.is_some()
    }

    /// Allocates destination buffers and encodes on-GPU requantization from an affine
    /// [`QuantWeight`] into [`MxfpWeight`] (`Mxfp4`, `Mxfp8`, or `Int4Row`).
    pub(crate) fn requantize_from_affine(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        src: &QuantWeight<B>,
        format: MxfpFormat,
    ) -> Result<MxfpWeight<B>> {
        if format == MxfpFormat::Native {
            return Err(BackendError::InvalidArgs {
                kernel: "requantize_from_affine",
                reason: "target format must be Mxfp4, Mxfp8, or Int4Row".to_owned(),
            });
        }
        let n = src.out_dim;
        let k = src.in_dim;
        if n == 0 || k == 0 || !k.is_multiple_of(32) || !matches!(src.group_size, 64 | 128) {
            return Err(BackendError::InvalidArgs {
                kernel: "requantize_from_affine",
                reason: format!(
                    "unsupported shape/group n={n}, k={k}, bits={}, g={}",
                    src.bits, src.group_size
                ),
            });
        }
        let params = RequantMxParams {
            n,
            k,
            bits: src.bits,
            g: src.group_size,
        };
        let (w_bytes, s_bytes) = match format {
            MxfpFormat::Mxfp4 => (
                (n as usize) * ((k as usize) / 2),
                (n as usize) * ((k as usize) / 32),
            ),
            MxfpFormat::Mxfp8 => (
                (n as usize) * (k as usize),
                (n as usize) * ((k as usize) / 32),
            ),
            MxfpFormat::Int4Row => ((n as usize) * ((k as usize) / 2), (n as usize) * 4),
            MxfpFormat::Native => unreachable!(),
        };
        let dst_w = dev.alloc_buffer(w_bytes, Placement::Device)?;
        let dst_s = dev.alloc_buffer(s_bytes, Placement::Device)?;

        let kernel = match format {
            MxfpFormat::Mxfp4 => &self.requant_mxfp4,
            MxfpFormat::Mxfp8 => &self.requant_mxfp8,
            MxfpFormat::Int4Row => &self.requant_int4_row,
            MxfpFormat::Native => unreachable!(),
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, src.w_q.view())?;
        batch.set_buffer(1, src.scales.view())?;
        batch.set_buffer(2, src.biases.view())?;
        batch.set_buffer(3, dst_w.view())?;
        batch.set_buffer(4, dst_s.view())?;
        batch.set_bytes(5, &params)?;

        match format {
            MxfpFormat::Mxfp4 | MxfpFormat::Mxfp8 => {
                batch.dispatch_threadgroups(((k / 32) as usize, n as usize, 1), (32, 1, 1))?;
            }
            MxfpFormat::Int4Row => {
                batch.dispatch_threadgroups((n as usize, 1, 1), (32, 1, 1))?;
            }
            MxfpFormat::Native => unreachable!(),
        }
        Ok(MxfpWeight {
            w_q: dst_w,
            scales: dst_s,
            out_dim: n,
            in_dim: k,
            format,
        })
    }

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` (BF16 I/O), automatically selecting Metal 4.1
    /// hardware multi-plane NAX (`BM=16` / `BM=64` / `W4A8`) for prefill/batching and portable
    /// 4-row/SIMD `q512` for low-M decode or M1–M4 tiers.
    pub(crate) fn matmul(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MxfpWeightView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        if m == 0 || w.out_dim == 0 || w.in_dim == 0 || !w.in_dim.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: "mxfp_matmul",
                reason: format!("invalid shape m={m}, n={}, k={}", w.out_dim, w.in_dim),
            });
        }
        let params = MxfpMatParams {
            m,
            n: w.out_dim,
            k: w.in_dim,
            pad: 0,
        };
        let n_usize = w.out_dim as usize;
        let m_usize = m as usize;

        match w.format {
            MxfpFormat::Mxfp4 => {
                if m >= 64
                    && let Some(k64) = &self.mxfp4_nax_64x64
                {
                    batch.set_kernel(k64)?;
                    batch.set_buffer(0, x)?;
                    batch.set_buffer(1, w.w_q)?;
                    batch.set_buffer(2, w.scales)?;
                    batch.set_buffer(3, y)?;
                    batch.set_bytes(4, &params)?;
                    return batch.dispatch_threadgroups(
                        (n_usize.div_ceil(64), m_usize.div_ceil(64), 1),
                        (128, 1, 1),
                    );
                }
                if m >= 2
                    && let Some(k16) = &self.mxfp4_nax_16x64
                {
                    batch.set_kernel(k16)?;
                    batch.set_buffer(0, x)?;
                    batch.set_buffer(1, w.w_q)?;
                    batch.set_buffer(2, w.scales)?;
                    batch.set_buffer(3, y)?;
                    batch.set_bytes(4, &params)?;
                    return batch.dispatch_threadgroups(
                        (n_usize.div_ceil(64), m_usize.div_ceil(16), 1),
                        (128, 1, 1),
                    );
                }
                if (2..=8).contains(&m) {
                    batch.set_kernel(&self.mxfp4_simt_m8)?;
                    batch.set_buffer(0, x)?;
                    batch.set_buffer(1, w.w_q)?;
                    batch.set_buffer(2, w.scales)?;
                    batch.set_buffer(3, y)?;
                    batch.set_bytes(4, &params)?;
                    return batch.dispatch_threadgroups((n_usize.div_ceil(8), 1, 1), (128, 1, 1));
                }
                batch.set_kernel(&self.mxfp4_simt)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_q)?;
                batch.set_buffer(2, w.scales)?;
                batch.set_buffer(3, y)?;
                batch.set_bytes(4, &params)?;
                batch.dispatch_threadgroups((n_usize.div_ceil(16), m_usize, 1), (128, 1, 1))
            }
            MxfpFormat::Mxfp8 => {
                if m >= 64
                    && let Some(k64) = &self.mxfp8_nax_64x64
                {
                    batch.set_kernel(k64)?;
                    batch.set_buffer(0, x)?;
                    batch.set_buffer(1, w.w_q)?;
                    batch.set_buffer(2, w.scales)?;
                    batch.set_buffer(3, y)?;
                    batch.set_bytes(4, &params)?;
                    return batch.dispatch_threadgroups(
                        (n_usize.div_ceil(64), m_usize.div_ceil(64), 1),
                        (128, 1, 1),
                    );
                }
                if m >= 2
                    && let Some(k16) = &self.mxfp8_nax_16x64
                {
                    batch.set_kernel(k16)?;
                    batch.set_buffer(0, x)?;
                    batch.set_buffer(1, w.w_q)?;
                    batch.set_buffer(2, w.scales)?;
                    batch.set_buffer(3, y)?;
                    batch.set_bytes(4, &params)?;
                    return batch.dispatch_threadgroups(
                        (n_usize.div_ceil(64), m_usize.div_ceil(16), 1),
                        (128, 1, 1),
                    );
                }
                batch.set_kernel(&self.mxfp8_simt)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_q)?;
                batch.set_buffer(2, w.scales)?;
                batch.set_buffer(3, y)?;
                batch.set_bytes(4, &params)?;
                batch.dispatch_threadgroups((n_usize.div_ceil(16), m_usize, 1), (128, 1, 1))
            }
            MxfpFormat::Int4Row => {
                if m >= 16
                    && let Some(k64) = &self.int4_row_nax_w4a8_64x64
                {
                    batch.set_kernel(k64)?;
                    batch.set_buffer(0, x)?;
                    batch.set_buffer(1, w.w_q)?;
                    batch.set_buffer(2, w.scales)?;
                    batch.set_buffer(3, y)?;
                    batch.set_bytes(4, &params)?;
                    return batch.dispatch_threadgroups(
                        (n_usize.div_ceil(64), m_usize.div_ceil(64), 1),
                        (128, 1, 1),
                    );
                }
                batch.set_kernel(&self.int4_row_simt)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_q)?;
                batch.set_buffer(2, w.scales)?;
                batch.set_buffer(3, y)?;
                batch.set_bytes(4, &params)?;
                batch.dispatch_threadgroups((n_usize.div_ceil(16), m_usize, 1), (128, 1, 1))
            }
            MxfpFormat::Native => Err(BackendError::InvalidArgs {
                kernel: "mxfp_matmul",
                reason: "Native format is handled by affine QuantKernels".to_owned(),
            }),
        }
    }

    /// Encodes fused `y [M, N] = silu(x @ W_gate^T) * (x @ W_up^T)` for dual MXFP4 weights.
    pub(crate) fn mxfp4_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w_gate: MxfpWeightView<'_, B>,
        w_up: MxfpWeightView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        if m == 0
            || w_gate.format != MxfpFormat::Mxfp4
            || w_up.format != MxfpFormat::Mxfp4
            || w_gate.out_dim != w_up.out_dim
            || w_gate.in_dim != w_up.in_dim
            || !w_gate.in_dim.is_multiple_of(64)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "mxfp4_swiglu",
                reason: "mismatched or non-MXFP4 gate/up weights".to_owned(),
            });
        }
        let params = MxfpMatParams {
            m,
            n: w_gate.out_dim,
            k: w_gate.in_dim,
            pad: 0,
        };
        let n_usize = w_gate.out_dim as usize;
        let m_usize = m as usize;
        if m >= 16
            && let Some(k64) = &self.mxfp4_nax_swiglu_64x64
        {
            batch.set_kernel(k64)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w_gate.w_q)?;
            batch.set_buffer(2, w_gate.scales)?;
            batch.set_buffer(3, w_up.w_q)?;
            batch.set_buffer(4, w_up.scales)?;
            batch.set_buffer(5, y)?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups(
                (n_usize.div_ceil(64), m_usize.div_ceil(64), 1),
                (128, 1, 1),
            );
        }
        if m >= 2
            && let Some(k16) = &self.mxfp4_nax_swiglu_16x64
        {
            batch.set_kernel(k16)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w_gate.w_q)?;
            batch.set_buffer(2, w_gate.scales)?;
            batch.set_buffer(3, w_up.w_q)?;
            batch.set_buffer(4, w_up.scales)?;
            batch.set_buffer(5, y)?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups(
                (n_usize.div_ceil(64), m_usize.div_ceil(16), 1),
                (128, 1, 1),
            );
        }
        batch.set_kernel(&self.mxfp4_simt_swiglu)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w_gate.w_q)?;
        batch.set_buffer(2, w_gate.scales)?;
        batch.set_buffer(3, w_up.w_q)?;
        batch.set_buffer(4, w_up.scales)?;
        batch.set_buffer(5, y)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((n_usize.div_ceil(8), m_usize, 1), (128, 1, 1))
    }
}

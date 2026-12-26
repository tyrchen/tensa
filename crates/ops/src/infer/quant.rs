//! MLX-affine quantized embedding, QMV, fixed-M QMM, fused gate+up SwiGLU, and hardware-tiled
//! QMM dispatchers for [`SharedInferOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, KernelEncoder, Result};

use super::{InferEmbedParams, InferQuantParams, SharedInferOps};

impl<B: Backend> SharedInferOps<B> {
    /// Encodes a group-quantized embedding table lookup (`bits` in `{4, 6, 8}`) into `[m, hidden]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `bits` is unsupported or geometry is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_quant<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        token_ids: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        out: B::View<'_>,
        bits: u32,
        params: InferEmbedParams,
    ) -> Result<()> {
        if params.m == 0 || params.hidden == 0 {
            return Ok(());
        }
        let hidden_aligned = match bits {
            4 => params.hidden.is_multiple_of(2),
            6 => params.hidden.is_multiple_of(4),
            8 => true,
            _ => false,
        };
        if params.g == 0
            || !params.hidden.is_multiple_of(params.g)
            || params.vocab_size == 0
            || !hidden_aligned
        {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::embed_lookup_quant",
                reason: format!(
                    "invalid embed geometry: bits={}, hidden={}, g={}, vocab_size={}",
                    bits, params.hidden, params.g, params.vocab_size
                ),
            });
        }
        let kernel = match bits {
            4 => &self.embed_q4,
            6 => &self.embed_q6,
            8 => &self.embed_q8,
            _ => {
                return Err(BackendError::InvalidArgs {
                    kernel: "SharedInferOps::embed_lookup_quant",
                    reason: format!("unsupported embed bit width {bits} (expected 4, 6, or 8)"),
                });
            }
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, token_ids)?;
        enc.set_buffer(1, w_q)?;
        enc.set_buffer(2, scales)?;
        enc.set_buffer(3, biases)?;
        enc.set_buffer(4, out)?;
        enc.set_bytes(5, &params)?;
        let h = params.hidden as usize;
        let m = params.m as usize;
        enc.dispatch_threads((h, m, 1), (h.min(256), 1, 1))
    }

    /// Auto-dispatches MLX-affine quantized linear projection `y = x @ dequant(W)^T [+ y]`
    /// (`bits` in `{3, 4, 6, 8}`):
    /// - `m == 1`: high-bandwidth QMV (`narrow_4b` when `bits == 4 && n <= 256` for low-N
    ///   occupancy)
    /// - `2 <= m <= 8`: zero-spill compile-time specialized `qmm_m{2..8}`
    /// - `m > 8`: hardware-tiled `qmm_tiled` (`BM=32, BN=32`)
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit widths or invalid dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_affine<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        y: B::View<'_>,
        bits: u32,
        params: InferQuantParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        Self::validate_quant_params("SharedInferOps::linear_affine", bits, params, false)?;
        if params.m == 1 {
            if bits == 4 && params.n <= 256 {
                return self.qmv_narrow_4b(enc, x, w_q, scales, biases, y, params);
            }
            return self.qmv_affine(enc, x, w_q, scales, biases, y, bits, params);
        }
        if params.m <= 8 {
            return self.qmm_fixed_m(enc, x, w_q, scales, biases, y, bits, params);
        }
        self.qmm_tiled(enc, x, w_q, scales, biases, y, bits, params)
    }

    /// Encodes `M == 1` affine QMV (`4` output rows per simdgroup, `bits` in `{3, 4, 6, 8}`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or unsupported bit width.
    #[allow(clippy::too_many_arguments)]
    pub fn qmv_affine<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        y: B::View<'_>,
        bits: u32,
        params: InferQuantParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        Self::validate_quant_params("SharedInferOps::qmv_affine", bits, params, false)?;
        let kernel = match bits {
            3 => &self.qmv_3b,
            4 => &self.qmv_4b,
            6 => &self.qmv_6b,
            8 => &self.qmv_8b,
            _ => unreachable!("validated above"),
        };
        let n_sg = (params.n as usize).div_ceil(4);
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w_q)?;
        enc.set_buffer(2, scales)?;
        enc.set_buffer(3, biases)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((32, n_sg, 1), (32, n_sg.min(4), 1))
    }

    /// Encodes `M == 1` narrow 4-bit QMV (`2` output rows per simdgroup for small `N`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn qmv_narrow_4b<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        y: B::View<'_>,
        params: InferQuantParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        Self::validate_quant_params("SharedInferOps::qmv_narrow_4b", 4, params, false)?;
        let n_sg = (params.n as usize).div_ceil(2);
        enc.set_kernel(&self.qmv_narrow_4b)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w_q)?;
        enc.set_buffer(2, scales)?;
        enc.set_buffer(3, biases)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((32, n_sg, 1), (32, n_sg.min(4), 1))
    }

    /// Encodes zero-spill multi-row affine QMM (`m` in `2..=8`, `bits` in `{3, 4, 6, 8}`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `m < 2`, `bits` is unsupported, or geometry is
    /// invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn qmm_fixed_m<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        y: B::View<'_>,
        bits: u32,
        params: InferQuantParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        Self::validate_quant_params("SharedInferOps::qmm_fixed_m", bits, params, false)?;
        if params.m < 2 {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedInferOps::qmm_fixed_m",
                reason: format!("qmm_fixed_m requires m >= 2 (got {})", params.m),
            });
        }
        let m_fixed = (params.m as usize).min(8);
        let idx = m_fixed - 2;
        let kernel = match bits {
            3 => &self.qmm_m_3b[idx],
            4 => &self.qmm_m_4b[idx],
            6 => &self.qmm_m_6b[idx],
            8 => &self.qmm_m_8b[idx],
            _ => unreachable!("validated above"),
        };
        let n_sg = (params.n as usize).div_ceil(2);
        let m_tiles = (params.m as usize).div_ceil(m_fixed);
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w_q)?;
        enc.set_buffer(2, scales)?;
        enc.set_buffer(3, biases)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((32, n_sg, m_tiles), (32, n_sg.min(4), 1))
    }

    /// Encodes hardware-tiled affine QMM (`BM=32, BN=32`, `bits` in `{3, 4, 6, 8}`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or unsupported bit width.
    #[allow(clippy::too_many_arguments)]
    pub fn qmm_tiled<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        y: B::View<'_>,
        bits: u32,
        params: InferQuantParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        Self::validate_quant_params("SharedInferOps::qmm_tiled", bits, params, false)?;
        let kernel = match bits {
            3 => &self.qmm_tiled_3b,
            4 => &self.qmm_tiled_4b,
            6 => &self.qmm_tiled_6b,
            8 => &self.qmm_tiled_8b,
            _ => unreachable!("validated above"),
        };
        let m = params.m as usize;
        let n = params.n as usize;
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w_q)?;
        enc.set_buffer(2, scales)?;
        enc.set_buffer(3, biases)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes fused interleaved Gate+Up SwiGLU affine projection (`bits` in `{3, 4}`, `m >= 1`).
    ///
    /// Expects `w_q` rows interleaved as `[gate_0, up_0, gate_1, up_1, ...]` with `params.n == 2 *
    /// inter` and writes `silu(gate) * up` directly into `y[m, inter]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or unsupported bit width.
    #[allow(clippy::too_many_arguments)]
    pub fn gate_up_swiglu_affine<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        y: B::View<'_>,
        bits: u32,
        params: InferQuantParams,
    ) -> Result<()> {
        if params.m == 0 || params.n == 0 || params.k == 0 {
            return Ok(());
        }
        Self::validate_quant_params("SharedInferOps::gate_up_swiglu_affine", bits, params, true)?;
        if params.m == 1 {
            let kernel = match bits {
                3 => &self.qmv_gate_up_3b,
                4 => &self.qmv_gate_up_4b,
                _ => unreachable!("validated above"),
            };
            let n_sg = (params.n as usize).div_ceil(4);
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w_q)?;
            enc.set_buffer(2, scales)?;
            enc.set_buffer(3, biases)?;
            enc.set_buffer(4, y)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threads((32, n_sg, 1), (32, n_sg.min(4), 1));
        }
        let m_fixed = (params.m as usize).min(8);
        let idx = m_fixed - 2;
        let kernel = match bits {
            3 => &self.qmm_gate_up_m_3b[idx],
            4 => &self.qmm_gate_up_m_4b[idx],
            _ => unreachable!("validated above"),
        };
        let n_sg = (params.n as usize).div_ceil(2);
        let m_tiles = (params.m as usize).div_ceil(m_fixed);
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w_q)?;
        enc.set_buffer(2, scales)?;
        enc.set_buffer(3, biases)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((32, n_sg, m_tiles), (32, n_sg.min(4), 1))
    }

    fn validate_quant_params(
        kernel: &'static str,
        bits: u32,
        params: InferQuantParams,
        fused_gate_up: bool,
    ) -> Result<()> {
        let valid_bits = if fused_gate_up {
            matches!(bits, 3 | 4)
        } else {
            matches!(bits, 3 | 4 | 6 | 8)
        };
        if !valid_bits {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!("unsupported affine bit width {bits}"),
            });
        }
        if params.g == 0
            || !params.g.is_multiple_of(16)
            || !params.k.is_multiple_of(params.g)
            || (fused_gate_up && !params.n.is_multiple_of(2))
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "invalid quant geometry (g must be a non-zero multiple of 16 dividing k): \
                     m={}, n={}, k={}, g={}",
                    params.m, params.n, params.k, params.g
                ),
            });
        }
        Ok(())
    }
}

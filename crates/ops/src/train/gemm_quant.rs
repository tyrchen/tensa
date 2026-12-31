//! Dense BF16 training GEMM (`NN`/`NT`/`TN`) and QLoRA quantized matmul dispatchers.
#![forbid(unsafe_code)]

use tensa_core::{
    Backend, BackendError, CommandList, DType, DeviceView, GemmDescriptor, GemmLayout,
    KernelEncoder, QuantView, Result,
};

use super::{GemmTrainParams, QuantTrainParams, SharedTrainOps};

impl<B: Backend> SharedTrainOps<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bf16_gemm_nn_with_tile<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
        use_bm64: bool,
    ) -> Result<()> {
        let params = GemmTrainParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if use_bm64 && let Some(nax64) = &self.bf16_gemm_nn_nax_bm64 {
            enc.set_kernel(nax64)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))
        } else if let Some(nax) = &self.bf16_gemm_nn_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else {
            self.bf16_gemm_nn(enc, a, b, y, m, k, n, alpha, beta, true)
        }
    }

    /// Encodes `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]` (all BF16, FP32 accumulation).
    ///
    /// Automatically selects Metal 4 NAX when available (pass `force_portable = true` in parity
    /// tests to verify the portable tiled path independently).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_nn<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
        force_portable: bool,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if !force_portable
            && enc.try_encode_gemm(
                B::reborrow(a),
                B::reborrow(b),
                None,
                B::reborrow(y),
                GemmDescriptor {
                    layout: GemmLayout::Nn,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                },
            )?
        {
            return Ok(());
        }
        let params = GemmTrainParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if !force_portable && m == 1 && n >= 4 && n.is_multiple_of(4) {
            if k <= 64
                && let Some(smallk) = &self.bf16_gemv_nn_smallk_vec4
            {
                let n4 = n / 4;
                enc.set_kernel(smallk)?;
                enc.set_buffer(0, a)?;
                enc.set_buffer(1, b)?;
                enc.set_buffer(2, y)?;
                enc.set_bytes(3, &params)?;
                return enc.dispatch_threads((n4, 1, 1), (n4.min(256), 1, 1));
            }
            if k > 64
                && let Some(gemv) = &self.bf16_gemv_nn_vec4
            {
                enc.set_kernel(gemv)?;
                enc.set_buffer(0, a)?;
                enc.set_buffer(1, b)?;
                enc.set_buffer(2, y)?;
                enc.set_bytes(3, &params)?;
                return enc.dispatch_threadgroups((n.div_ceil(32), 1, 1), (8, 32, 1));
            }
        }
        if !force_portable
            && m >= self.bm64_min_m
            && n >= 64
            && let Some(nax64) = &self.bf16_gemm_nn_nax_bm64
        {
            enc.set_kernel(nax64)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        if !force_portable && let Some(nax) = &self.bf16_gemm_nn_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else {
            enc.set_kernel(&self.bf16_gemm_nn)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (16, 16, 1))
        }
    }

    /// Encodes `C_f32[M, N] = beta * C_f32 + alpha * A[K, M]^T @ B[K, N]` (BF16 inputs, FP32
    /// accumulation and FP32 output — used for LoRA `dA` / `dB` weight gradients).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_tn_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c_f32: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
        force_portable: bool,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if !force_portable
            && enc.try_encode_gemm(
                B::reborrow(a),
                B::reborrow(b),
                None,
                B::reborrow(c_f32),
                GemmDescriptor {
                    layout: GemmLayout::Tn,
                    in_dtype: DType::BF16,
                    out_dtype: DType::F32,
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                },
            )?
        {
            return Ok(());
        }
        let params = GemmTrainParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if !force_portable && let Some(nax) = &self.bf16_gemm_tn_f32_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else {
            enc.set_kernel(&self.bf16_gemm_tn_f32)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (16, 16, 1))
        }
    }

    /// Encodes streaming vectorized Q4/Q8 -> BF16 weight dequantization (`clade:DES-574`) into a
    /// reusable device scratch buffer on CUDA SM80+. Returns `Ok(true)` if encoded, or `Ok(false)`
    /// if the backend does not expose the streaming dequant kernel or `dst_bf16` is too small.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid `w` parameters.
    #[allow(clippy::cast_possible_truncation)]
    pub fn qdequant_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        w: QuantView<'_, B>,
        dst_bf16: B::View<'_>,
    ) -> Result<bool> {
        validate_quant_view("qdequant_to_bf16", w)?;
        let n = w.out_dim as usize;
        let k = w.in_dim as usize;
        let need_bytes = n.saturating_mul(k).saturating_mul(2);
        if !k.is_multiple_of(16) || dst_bf16.len_bytes() < need_bytes {
            return Ok(false);
        }
        let Some(kern) = (if w.bits == 4 {
            self.qdequant_4b_to_bf16_vec.as_ref()
        } else {
            self.qdequant_8b_to_bf16_vec.as_ref()
        }) else {
            return Ok(false);
        };
        let total_chunks = n.saturating_mul(k / 16);
        let grid_x = total_chunks.div_ceil(256);
        if grid_x == 0 || grid_x > u32::MAX as usize {
            return Ok(false);
        }
        let params = QuantTrainParams {
            m: 0,
            n: w.out_dim,
            k: w.in_dim,
            group_size: w.group_size,
            alpha: 1.0,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, w.w_q)?;
        enc.set_buffer(1, w.scales)?;
        enc.set_buffer(2, w.biases)?;
        enc.set_buffer(3, dst_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((grid_x, 1, 1), (256, 1, 1))?;
        Ok(true)
    }

    /// Encodes QLoRA forward `Y[M, N] = beta * Y + alpha * X[M, K] @ dequant(W[N, K])^T` (+
    /// optional fused `bias`), streaming into a reusable `dequant_scratch` buffer and invoking
    /// `cuBLASLt` BF16 Tensor Core GEMM when `M >= 128` on SM80+ CUDA (`clade:DES-574`), or
    /// falling back transparently to zero-materialization [`Self::qmm_nt_bf16`] (`TC128` / `qmv`).
    ///
    /// Returns `Ok(true)` if `bias` was already fused into the GEMM epilogue (so the caller need
    /// not launch a separate bias-add kernel), or `Ok(false)` if the caller must still apply
    /// `bias` when `bias.is_some()`.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qmm_nt_bf16_with_scratch<'a, E: CommandList + KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        bias: Option<B::View<'a>>,
        y: B::View<'_>,
        dequant_scratch: Option<B::View<'_>>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<bool> {
        validate_quant_view("qmm_nt_bf16_with_scratch", w)?;
        if m == 0 {
            return Ok(true);
        }
        let n = w.out_dim as usize;
        let k = w.in_dim as usize;
        let need_bytes = n.saturating_mul(k).saturating_mul(2);
        if qlora_dequant_gemm_enabled()
            && m >= 128
            && n >= 8
            && k >= 8
            && n.is_multiple_of(8)
            && k.is_multiple_of(8)
            && let Some(scratch) = dequant_scratch
            && scratch.len_bytes() >= need_bytes
            && let Ok(w_bf16) = scratch.subslice(0, need_bytes)
        {
            let fuse_bias = if beta == 0.0 {
                bias.map(B::reborrow)
            } else {
                None
            };
            let bias_fused = fuse_bias.is_some();
            if self.qdequant_to_bf16(enc, w, B::reborrow(w_bf16))? {
                enc.barrier()?;
                if enc.try_encode_gemm(
                    B::reborrow(x),
                    w_bf16,
                    fuse_bias,
                    B::reborrow(y),
                    GemmDescriptor {
                        layout: GemmLayout::Nt,
                        in_dtype: DType::BF16,
                        out_dtype: DType::BF16,
                        m,
                        n,
                        k,
                        alpha,
                        beta,
                    },
                )? {
                    enc.barrier()?;
                    return Ok(bias_fused);
                }
            }
        }
        self.qmm_nt_bf16(enc, x, w, y, m, alpha, beta)?;
        Ok(false)
    }

    /// Encodes QLoRA backward `dX[M, K] = beta * dX + alpha * dY[M, N] @ dequant(W[N, K])`,
    /// streaming into a reusable `dequant_scratch` buffer and invoking `cuBLASLt` BF16 Tensor
    /// Core GEMM when `M >= 128` on SM80+ CUDA (`clade:DES-574`), or falling back transparently to
    /// zero-materialization [`Self::qmm_nn_bf16`] (`TC128` / `qmv`).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qmm_nn_bf16_with_scratch<E: CommandList + KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        w: QuantView<'_, B>,
        dx: B::View<'_>,
        dequant_scratch: Option<B::View<'_>>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        validate_quant_view("qmm_nn_bf16_with_scratch", w)?;
        if m == 0 {
            return Ok(());
        }
        let n = w.out_dim as usize;
        let k = w.in_dim as usize;
        let need_bytes = n.saturating_mul(k).saturating_mul(2);
        if qlora_dequant_gemm_enabled()
            && m >= 128
            && n >= 8
            && k >= 8
            && n.is_multiple_of(8)
            && k.is_multiple_of(8)
            && let Some(scratch) = dequant_scratch
            && scratch.len_bytes() >= need_bytes
            && let Ok(w_bf16) = scratch.subslice(0, need_bytes)
            && self.qdequant_to_bf16(enc, w, B::reborrow(w_bf16))?
        {
            enc.barrier()?;
            if enc.try_encode_gemm(
                B::reborrow(dy),
                w_bf16,
                None,
                B::reborrow(dx),
                GemmDescriptor {
                    layout: GemmLayout::Nn,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n: k,
                    k: n,
                    alpha,
                    beta,
                },
            )? {
                enc.barrier()?;
                return Ok(());
            }
        }
        self.qmm_nn_bf16(enc, dy, w, dx, m, alpha, beta)
    }

    /// Encodes zero-materialization fused QLoRA forward:
    /// `Y[M, N] = beta * Y + alpha * X[M, K] @ dequant(W[N, K])^T` (`bits` in `{4, 8}`,
    /// `group_size` in `{32, 64, 128}`).
    ///
    /// Automatically dispatches warp-tiled QMV for `1 <= M <= 4` and Metal 4 NAX / CUDA SM80+
    /// Tensor Core tiled QMM for `M > 4` without materializing BF16 weights in HBM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits` / `group_size` or invalid
    /// dimensions.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn qmm_nt_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        validate_quant_view("qmm_nt_bf16", w)?;
        if m == 0 {
            return Ok(());
        }
        let n = w.out_dim as usize;
        let params = QuantTrainParams {
            m: m as u32,
            n: w.out_dim,
            k: w.in_dim,
            group_size: w.group_size,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if m <= 4 {
            let kern = if w.bits == 4 {
                &self.qmv_nt_4b_bf16
            } else {
                &self.qmv_nt_8b_bf16
            };
            enc.set_kernel(kern)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, y)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }
        if qlora_tc128_enabled()
            && m >= 64
            && let Some(tc_kern) = if w.bits == 4 {
                self.qmm_nt_4b_tc128_bf16.as_ref()
            } else {
                self.qmm_nt_8b_tc128_bf16.as_ref()
            }
        {
            enc.set_kernel(tc_kern)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, y)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        }
        let kern = if w.bits == 4 {
            &self.qmm_nt_4b_bf16
        } else {
            &self.qmm_nt_8b_bf16
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w.w_q)?;
        enc.set_buffer(2, w.scales)?;
        enc.set_buffer(3, w.biases)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes zero-materialization fused QLoRA backward:
    /// `dX[M, K] = beta * dX + alpha * dY[M, N] @ dequant(W[N, K])` (`bits` in `{4, 8}`,
    /// `group_size` in `{32, 64, 128}`).
    ///
    /// Automatically dispatches coalesced Split-N QMV for `M == 1` and Metal 4 NAX / CUDA SM80+
    /// Tensor Core tiled QMM for `M > 1` with zero HBM dequantization buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits` / `group_size` or invalid
    /// dimensions.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn qmm_nn_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        w: QuantView<'_, B>,
        dx: B::View<'_>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        validate_quant_view("qmm_nn_bf16", w)?;
        if m == 0 {
            return Ok(());
        }
        let k = w.in_dim as usize;
        let params = QuantTrainParams {
            m: m as u32,
            n: w.out_dim,
            k: w.in_dim,
            group_size: w.group_size,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if m == 1 {
            let kern = if w.bits == 4 {
                &self.qmv_nn_4b_bf16
            } else {
                &self.qmv_nn_8b_bf16
            };
            enc.set_kernel(kern)?;
            enc.set_buffer(0, dy)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, dx)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((k.div_ceil(64), 1, 1), (8, 32, 1));
        }
        if qlora_tc128_enabled()
            && m >= 64
            && let Some(tc_kern) = if w.bits == 4 {
                self.qmm_nn_4b_tc128_bf16.as_ref()
            } else {
                self.qmm_nn_8b_tc128_bf16.as_ref()
            }
        {
            enc.set_kernel(tc_kern)?;
            enc.set_buffer(0, dy)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, dx)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((k.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        }
        let kern = if w.bits == 4 {
            &self.qmm_nn_4b_bf16
        } else {
            &self.qmm_nn_8b_bf16
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, w.w_q)?;
        enc.set_buffer(2, w.scales)?;
        enc.set_buffer(3, w.biases)?;
        enc.set_buffer(4, dx)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((k.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Attempts to encode fused `out[m, n] = beta * out + alpha * x[m, k] @ w[n, k]^T` directly
    /// via `cuBLASLt` BF16 Tensor Cores (`clade:DES-574`), eliminating intermediate buffers and
    /// separate `add_scaled_bf16` passes (e.g. LoRA forward `dst += scale * (u @ B^T)`).
    ///
    /// Returns `Ok(true)` when fused directly into `out`, or `Ok(false)` when the caller should
    /// fall back to `bf16_gemm_nt` + `add_scaled_bf16` (CPU/Metal or unaligned/small shapes).
    ///
    /// # Errors
    ///
    /// Propagates GPU command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_nt_accum<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        is_cuda: bool,
    ) -> Result<bool> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(true);
        }
        if !is_cuda {
            return Ok(false);
        }
        enc.try_encode_gemm(
            x,
            w,
            None,
            out,
            GemmDescriptor {
                layout: GemmLayout::Nt,
                in_dtype: DType::BF16,
                out_dtype: DType::BF16,
                m,
                n,
                k,
                alpha,
                beta,
            },
        )
    }

    /// Encodes BF16 forward linear projection `Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias)`.
    ///
    /// Automatically dispatches `bf16_gemv` for single-token decode (`M == 1`) and NAX / Tensor
    /// Core `bf16_gemm` for prefill & training (`M > 1`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn bf16_gemm_nt<'a, E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: Option<B::View<'a>>,
        dummy_bias: B::View<'a>,
        out: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
        is_cuda: bool,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if is_cuda
            && enc.try_encode_gemm(
                B::reborrow(x),
                B::reborrow(w),
                bias.map(B::reborrow),
                B::reborrow(out),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )?
        {
            return Ok(());
        }
        let has_bias: u32 = u32::from(bias.is_some());
        let bias_view = bias.unwrap_or(dummy_bias);
        if m == 1 {
            let k_u32 = k as u32;
            let n_u32 = n as u32;
            if is_cuda
                && n >= 1024
                && let Some(nr2) = &self.bf16_gemv_nt_nr2
            {
                enc.set_kernel(nr2)?;
                enc.set_buffer(0, x)?;
                enc.set_buffer(1, w)?;
                enc.set_buffer(2, bias_view)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &k_u32)?;
                enc.set_bytes(5, &n_u32)?;
                enc.set_bytes(6, &has_bias)?;
                return enc.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
            }
            enc.set_kernel(&self.bf16_gemv_nt)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &k_u32)?;
            enc.set_bytes(5, &n_u32)?;
            enc.set_bytes(6, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }
        let m_u32 = m as u32;
        let k_u32 = k as u32;
        let n_u32 = n as u32;
        if is_cuda {
            if let Some(nax) = &self.bf16_gemm_nt_nax {
                enc.set_kernel(nax)?;
                enc.set_buffer(0, x)?;
                enc.set_buffer(1, w)?;
                enc.set_buffer(2, bias_view)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &m_u32)?;
                enc.set_bytes(5, &k_u32)?;
                enc.set_bytes(6, &n_u32)?;
                enc.set_bytes(7, &has_bias)?;
                return enc
                    .dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
            }
            enc.set_kernel(&self.bf16_gemm_nt)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        if m >= 64
            && let Some(nax64) = &self.bf16_gemm_nt_nax_bm64
        {
            enc.set_kernel(nax64)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        if let Some(nax) = &self.bf16_gemm_nt_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        enc.set_kernel(&self.bf16_gemm_nt)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias_view)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &m_u32)?;
        enc.set_bytes(5, &k_u32)?;
        enc.set_bytes(6, &n_u32)?;
        enc.set_bytes(7, &has_bias)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }
}

fn qlora_tc128_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("TENSA_QLORA_TC128")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        )
    })
}

fn qlora_dequant_gemm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let off = |key: &str| {
            matches!(
                std::env::var(key).ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
            )
        };
        !off("TENSA_QLORA_DEQUANT_GEMM") && !off("TENSA_CUDA_CUBLASLT")
    })
}

fn validate_quant_view<B: Backend>(kernel: &'static str, w: QuantView<'_, B>) -> Result<()> {
    if w.bits != 4 && w.bits != 8 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("unsupported quant bits={} (expected 4 or 8)", w.bits),
        });
    }
    if !matches!(w.group_size, 32 | 64 | 128) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "unsupported group_size={} (expected 32, 64, or 128)",
                w.group_size
            ),
        });
    }
    if w.out_dim == 0 || w.in_dim == 0 || !w.in_dim.is_multiple_of(w.group_size) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "invalid quantized weight dims [{}, {}] for group_size={}",
                w.out_dim, w.in_dim, w.group_size
            ),
        });
    }
    Ok(())
}

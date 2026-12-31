//! BF16 Tensor Core GEMM (`NT`, `NN`, `TN->FP32`) and LoRA linear dispatches for
//! [`SharedVisionBf16TrainOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, DType, GemmDescriptor, GemmLayout, KernelEncoder, Result};

use super::{SharedVisionBf16TrainOps, Vbf16GemmParams};

impl<B: Backend> SharedVisionBf16TrainOps<B> {
    /// `C_bf16[M, N] = beta * C + alpha * A_bf16[M, K] @ B_bf16[N, K]^T + optional bias_bf16[N]`.
    ///
    /// Routes directly to `cuBLASLt` Tensor Cores (with `CUBLASLT_EPILOGUE_BIAS`) whenever
    /// dimensions satisfy alignment requirements; falls back cleanly for odd shapes (`c_in=3`,
    /// etc).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: Option<B::View<'_>>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            bias.map(B::reborrow),
            B::reborrow(c),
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
            return Ok(());
        }
        let params = Vbf16GemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: u32::from(bias.is_some()),
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if self.try_dispatch_metal_gemm_nt(
            enc,
            B::reborrow(a),
            B::reborrow(b),
            bias.map(B::reborrow),
            B::reborrow(c),
            m,
            k,
            n,
            &params,
        )? {
            return Ok(());
        }
        enc.set_kernel(&self.gemm_nt_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        self.set_opt_buf(enc, 2, bias)?;
        enc.set_buffer(3, c)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((n, m, 1), (16, 16, 1))
    }

    /// `C_bf16[M, N] = beta * C + alpha * A_bf16[M, K] @ B_bf16[K, N]` (input gradient `dX`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if enc.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            None,
            B::reborrow(c),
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
        )? {
            return Ok(());
        }
        let params = Vbf16GemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if self.try_dispatch_metal_gemm_nn(
            enc,
            B::reborrow(a),
            B::reborrow(b),
            B::reborrow(c),
            m,
            k,
            n,
            &params,
        )? {
            return Ok(());
        }
        enc.set_kernel(&self.gemm_nn_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, m, 1), (16, 16, 1))
    }

    /// `C_f32[M, N] = beta * C + alpha * A_bf16[K, M]^T @ B_bf16[K, N]` (FP32 LoRA weight grad).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn_bf16_to_f32<E: KernelEncoder<B>>(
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
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if enc.try_encode_gemm(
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
        )? {
            return Ok(());
        }
        let params = Vbf16GemmParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            has_bias: 0,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if self.try_dispatch_metal_gemm_tn_f32(
            enc,
            B::reborrow(a),
            B::reborrow(b),
            B::reborrow(c_f32),
            m,
            k,
            n,
            &params,
        )? {
            return Ok(());
        }
        enc.set_kernel(&self.gemm_tn_f32_acc)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, c_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((n, m, 1), (16, 16, 1))
    }

    /// Native BF16 LoRA-wrapped Linear forward (`Y = X @ W^T + bias + scale * (X @ A^T) @ B^T`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_linear_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        y: B::View<'_>,
        lora_h_scratch: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
    ) -> Result<()> {
        self.gemm_nt_bf16(
            enc,
            B::reborrow(x),
            weight,
            bias,
            B::reborrow(y),
            m,
            k,
            n,
            1.0,
            0.0,
        )?;
        self.gemm_nt_bf16(
            enc,
            x,
            lora_a,
            None,
            B::reborrow(lora_h_scratch),
            m,
            k,
            rank,
            1.0,
            0.0,
        )?;
        self.gemm_nt_bf16(enc, lora_h_scratch, lora_b, None, y, m, rank, n, scale, 1.0)
    }

    /// Native BF16 LoRA-wrapped Linear backward (`dX` BF16, `dA`/`dB` accumulated in FP32).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_linear_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        weight: B::View<'_>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        dx: B::View<'_>,
        d_lora_a_f32: B::View<'_>,
        d_lora_b_f32: B::View<'_>,
        lora_h_scratch: B::View<'_>,
        lora_dh_scratch: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
        beta_dx: f32,
    ) -> Result<()> {
        self.gemm_nt_bf16(
            enc,
            B::reborrow(x),
            B::reborrow(lora_a),
            None,
            B::reborrow(lora_h_scratch),
            m,
            k,
            rank,
            1.0,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(dy),
            lora_h_scratch,
            d_lora_b_f32,
            n,
            m,
            rank,
            scale,
            1.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            B::reborrow(dy),
            lora_b,
            B::reborrow(lora_dh_scratch),
            m,
            n,
            rank,
            scale,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(lora_dh_scratch),
            x,
            d_lora_a_f32,
            rank,
            m,
            k,
            1.0,
            1.0,
        )?;
        self.gemm_nn_bf16(enc, dy, weight, B::reborrow(dx), m, n, k, 1.0, beta_dx)?;
        self.gemm_nn_bf16(enc, lora_dh_scratch, lora_a, dx, m, rank, k, 1.0, 1.0)
    }
}

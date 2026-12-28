//! Matrix multiply (`BMM` / Metal 4 NAX / CUDA cuBLASLt) and device-native `im2col`/`col2im`
//! kernel encoders (`clade:DES-504`).
#![forbid(unsafe_code)]

use tensa_core::{
    Backend, CommandList, DType, DeviceKind, GemmDescriptor, GemmLayout, KernelEncoder,
};

use super::{
    PrimOps,
    params::{BmmParams, Im2Col2dParams, StridedBmmParams, to_u32},
};
use crate::error::Result;

impl<B: Backend> PrimOps<B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_f32(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        batch_size: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let params = BmmParams {
            batch: to_u32(batch_size, "batch")?,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: u32::from(trans_a),
            trans_b: u32::from(trans_b),
            alpha,
            beta,
        };
        let gemm_layout = match (trans_a, trans_b) {
            (false, true) => Some(GemmLayout::Nt),
            (false, false) => Some(GemmLayout::Nn),
            (true, false) => Some(GemmLayout::Tn),
            (true, true) => None,
        };
        let mut used_vendor = false;
        if batch_size == 1
            && let Some(layout) = gemm_layout
        {
            let desc = GemmDescriptor {
                layout,
                in_dtype: DType::F32,
                out_dtype: DType::F32,
                m,
                n,
                k,
                alpha,
                beta,
            };
            used_vendor =
                cmd.try_encode_gemm(B::reborrow(a), B::reborrow(b), None, B::reborrow(c), desc)?;
        }
        if !used_vendor {
            let pure_mul = (alpha - 1.0).abs() == 0.0 && beta == 0.0;
            let pure_acc = (alpha - 1.0).abs() == 0.0 && (beta - 1.0).abs() == 0.0;
            let nax_fast = if (pure_mul || pure_acc) && m >= 64 && n >= 64 && k >= 32 {
                if pure_mul {
                    match (trans_a, trans_b) {
                        (false, false) => self.bmm_nax_fast_nn_f32.as_ref(),
                        (false, true) => self.bmm_nax_fast_nt_f32.as_ref(),
                        (true, false) => self.bmm_nax_fast_tn_f32.as_ref(),
                        (true, true) => None,
                    }
                } else {
                    match (trans_a, trans_b) {
                        (false, false) => self.bmm_nax_fast_acc_nn_f32.as_ref(),
                        (false, true) => self.bmm_nax_fast_acc_nt_f32.as_ref(),
                        (true, false) => self.bmm_nax_fast_acc_tn_f32.as_ref(),
                        (true, true) => None,
                    }
                }
            } else {
                None
            };
            let grid_64 = m
                .div_ceil(64)
                .saturating_mul(n.div_ceil(64))
                .saturating_mul(batch_size);
            let prefer_wide =
                m >= 256 && n >= 1024 && m.div_ceil(64) * n.div_ceil(128) * batch_size >= 64;
            let prefer_nax32 = m <= 128 || n <= 128 || grid_64 < 64;
            let nax_wide = if prefer_wide {
                match (trans_a, trans_b) {
                    (false, false) => self.bmm_nax_64x128_nn_f32.as_ref(),
                    (false, true) => self.bmm_nax_64x128_nt_f32.as_ref(),
                    (true, false) => self.bmm_nax_64x128_tn_f32.as_ref(),
                    (true, true) => None,
                }
            } else {
                None
            };
            let nax32_kernel = if prefer_nax32 {
                match (trans_a, trans_b) {
                    (false, false) => self.bmm_nax32_nn_f32.as_ref(),
                    (false, true) => self.bmm_nax32_nt_f32.as_ref(),
                    (true, false) => self.bmm_nax32_tn_f32.as_ref(),
                    (true, true) => self.bmm_nax32_tt_f32.as_ref(),
                }
            } else {
                None
            };
            let nax64_kernel = match (trans_a, trans_b) {
                (false, false) => self.bmm_nax_nn_f32.as_ref(),
                (false, true) => self.bmm_nax_nt_f32.as_ref(),
                (true, false) => self.bmm_nax_tn_f32.as_ref(),
                (true, true) => self.bmm_nax_tt_f32.as_ref(),
            };
            if let Some(fast) = nax_fast {
                cmd.set_kernel(fast)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, c)?;
                cmd.set_bytes(3, &params)?;
                let gx = n.div_ceil(64);
                let gy = m.div_ceil(32);
                cmd.dispatch_threadgroups((gx, gy, batch_size), (64, 1, 1))?;
            } else if let Some(wide) = nax_wide {
                cmd.set_kernel(wide)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, c)?;
                cmd.set_bytes(3, &params)?;
                let gx = n.div_ceil(128);
                let gy = m.div_ceil(64);
                cmd.dispatch_threadgroups((gx, gy, batch_size), (128, 1, 1))?;
            } else if let Some(nax32) = nax32_kernel {
                cmd.set_kernel(nax32)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, c)?;
                cmd.set_bytes(3, &params)?;
                let gx = n.div_ceil(32);
                let gy = m.div_ceil(32);
                cmd.dispatch_threadgroups((gx, gy, batch_size), (128, 1, 1))?;
            } else if let Some(nax) = nax64_kernel {
                cmd.set_kernel(nax)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, c)?;
                cmd.set_bytes(3, &params)?;
                let gx = n.div_ceil(64);
                let gy = m.div_ceil(64);
                cmd.dispatch_threadgroups((gx, gy, batch_size), (128, 1, 1))?;
            } else {
                cmd.set_kernel(&self.bmm_f32)?;
                cmd.set_buffer(0, a)?;
                cmd.set_buffer(1, b)?;
                cmd.set_buffer(2, c)?;
                cmd.set_bytes(3, &params)?;
                if backend.caps().kind == DeviceKind::Metal {
                    let gx = n.div_ceil(32);
                    let gy = m.div_ceil(32);
                    cmd.dispatch_threadgroups((gx, gy, batch_size), (128, 1, 1))?;
                } else {
                    let gx = n.div_ceil(16);
                    let gy = m.div_ceil(16);
                    cmd.dispatch_threadgroups((gx, gy, batch_size), (16, 16, 1))?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_im2col_2d_f32(
        &self,
        cmd: &mut B::Batch,
        x: B::View<'_>,
        col: B::View<'_>,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        kh: usize,
        kw: usize,
        h_out: usize,
        w_out: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        dh: usize,
        dw: usize,
    ) -> Result<()> {
        let total = c_in * kh * kw * batch * h_out * w_out;
        if total == 0 {
            return Ok(());
        }
        let params = Im2Col2dParams {
            batch: to_u32(batch, "batch")?,
            c_in: to_u32(c_in, "c_in")?,
            h_in: to_u32(h_in, "h_in")?,
            w_in: to_u32(w_in, "w_in")?,
            kh: to_u32(kh, "kh")?,
            kw: to_u32(kw, "kw")?,
            h_out: to_u32(h_out, "h_out")?,
            w_out: to_u32(w_out, "w_out")?,
            sh: to_u32(sh, "sh")?,
            sw: to_u32(sw, "sw")?,
            ph: to_u32(ph, "ph")?,
            pw: to_u32(pw, "pw")?,
            dh: to_u32(dh, "dh")?,
            dw: to_u32(dw, "dw")?,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_kernel(&self.im2col_2d_f32)?;
        cmd.set_buffer(0, x)?;
        cmd.set_buffer(1, col)?;
        cmd.set_bytes(2, &params)?;
        cmd.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_col2im_2d_f32(
        &self,
        cmd: &mut B::Batch,
        col: B::View<'_>,
        dx: B::View<'_>,
        batch: usize,
        c_in: usize,
        h_in: usize,
        w_in: usize,
        kh: usize,
        kw: usize,
        h_out: usize,
        w_out: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        dh: usize,
        dw: usize,
    ) -> Result<()> {
        let total = batch * c_in * h_in * w_in;
        if total == 0 {
            return Ok(());
        }
        let params = Im2Col2dParams {
            batch: to_u32(batch, "batch")?,
            c_in: to_u32(c_in, "c_in")?,
            h_in: to_u32(h_in, "h_in")?,
            w_in: to_u32(w_in, "w_in")?,
            kh: to_u32(kh, "kh")?,
            kw: to_u32(kw, "kw")?,
            h_out: to_u32(h_out, "h_out")?,
            w_out: to_u32(w_out, "w_out")?,
            sh: to_u32(sh, "sh")?,
            sw: to_u32(sw, "sw")?,
            ph: to_u32(ph, "ph")?,
            pw: to_u32(pw, "pw")?,
            dh: to_u32(dh, "dh")?,
            dw: to_u32(dw, "dw")?,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_kernel(&self.col2im_2d_f32)?;
        cmd.set_buffer(0, col)?;
        cmd.set_buffer(1, dx)?;
        cmd.set_bytes(2, &params)?;
        cmd.dispatch_threads((total, 1, 1), (256.min(total), 1, 1))?;
        Ok(())
    }

    /// Batched FP32 matrix multiply: `C[b, m, n] = beta * C + alpha * op(A[b]) @ op(B[b])`.
    ///
    /// On CUDA (`batch == 1` with `NN`/`NT`/`TN`), transparently accelerates through
    /// [`KernelEncoder::try_encode_gemm`] (`cuBLASLt` Tensor Cores / TF32); on Apple Metal 4,
    /// runs the hardware NAX `64x64x32` batched matrix kernel (falling back to `32x32x16`
    /// `simdgroup_float8x8` on Metal 2/3); on CPU, dispatches directly to `tensa_cpu::sgemm_f32`
    /// (Apple Accelerate AMX / `faer` 0.24).
    ///
    /// # Errors
    ///
    /// Propagates execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bmm_f32(
        &self,
        backend: &B,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        batch_size: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if batch_size == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        let mut cmd = backend.begin_batch()?;
        self.encode_bmm_f32(
            backend, &mut cmd, a, b, c, batch_size, m, n, k, trans_a, trans_b, alpha, beta,
        )?;
        cmd.commit_and_wait()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_nt_bias_f32(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let desc = GemmDescriptor {
            layout: GemmLayout::Nt,
            in_dtype: DType::F32,
            out_dtype: DType::F32,
            m,
            n,
            k,
            alpha: 1.0,
            beta: 0.0,
        };
        if cmd.try_encode_gemm(
            B::reborrow(a),
            B::reborrow(b),
            Some(B::reborrow(bias)),
            B::reborrow(c),
            desc,
        )? {
            return Ok(());
        }
        let params = BmmParams {
            batch: 1,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: 0,
            trans_b: 1,
            alpha: 1.0,
            beta: 0.0,
        };
        let grid_64 = m.div_ceil(64).saturating_mul(n.div_ceil(64));
        let prefer_nax32 = m <= 128 || n <= 128 || grid_64 < 64;
        if prefer_nax32 && let Some(ref k32) = self.bmm_nax32_nt_bias_f32 {
            cmd.set_kernel(k32)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, c)?;
            cmd.set_bytes(4, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
        } else if let Some(ref k64) = self.bmm_nax_nt_bias_f32 {
            cmd.set_kernel(k64)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, c)?;
            cmd.set_bytes(4, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
        } else {
            cmd.set_kernel(&self.bmm_nt_bias_f32)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, c)?;
            cmd.set_bytes(4, &params)?;
            if backend.caps().kind == DeviceKind::Metal {
                cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
            } else {
                cmd.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), 1), (16, 16, 1))?;
            }
        }
        Ok(())
    }

    /// Returns `true` when this backend provides a fused `Linear + Bias + GeLU` kernel.
    #[must_use]
    pub const fn has_bmm_nt_bias_gelu(&self) -> bool {
        self.bmm_nax_nt_bias_gelu_f32.is_some()
            || self.bmm_nax32_nt_bias_gelu_f32.is_some()
            || self.bmm_nt_bias_gelu_f32.is_some()
    }

    /// Returns `true` when this backend provides native BF16 NAX `Linear + Bias` (`BF16 x BF16 ->
    /// F32`).
    #[must_use]
    pub const fn has_bmm_nt_bias_bf16(&self) -> bool {
        self.bmm_nax_nt_bias_bf16_f32.is_some() || self.bmm_nax32_nt_bias_bf16_f32.is_some()
    }

    /// Returns `true` when this backend provides native BF16 NAX `Linear + Bias + GeLU`.
    #[must_use]
    pub const fn has_bmm_nt_bias_gelu_bf16(&self) -> bool {
        self.bmm_nax_nt_bias_gelu_bf16_f32.is_some()
            || self.bmm_nax32_nt_bias_gelu_bf16_f32.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_nt_bias_bf16_f32(
        &self,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        c: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let params = BmmParams {
            batch: 1,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: 0,
            trans_b: 1,
            alpha: 1.0,
            beta: 0.0,
        };
        let grid_64 = m.div_ceil(64).saturating_mul(n.div_ceil(64));
        let prefer_nax32 = m <= 128 || n <= 128 || grid_64 < 64;
        if prefer_nax32 && let Some(ref k32) = self.bmm_nax32_nt_bias_bf16_f32 {
            cmd.set_kernel(k32)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, c)?;
            cmd.set_bytes(4, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
        } else if let Some(ref k64) = self.bmm_nax_nt_bias_bf16_f32 {
            cmd.set_kernel(k64)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, c)?;
            cmd.set_bytes(4, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
        } else {
            return Err(crate::error::TensorError::InvalidArg(
                "prim_bmm_nax_nt_bias_bf16_f32 unavailable on this backend".to_owned(),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_nt_bias_gelu_bf16_f32(
        &self,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        pre: B::View<'_>,
        act: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let params = BmmParams {
            batch: 1,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: 0,
            trans_b: 1,
            alpha: 1.0,
            beta: 0.0,
        };
        let grid_64 = m.div_ceil(64).saturating_mul(n.div_ceil(64));
        let prefer_nax32 = m <= 128 || n <= 128 || grid_64 < 64;
        if prefer_nax32 && let Some(ref k32) = self.bmm_nax32_nt_bias_gelu_bf16_f32 {
            cmd.set_kernel(k32)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, pre)?;
            cmd.set_buffer(4, act)?;
            cmd.set_bytes(5, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
        } else if let Some(ref k64) = self.bmm_nax_nt_bias_gelu_bf16_f32 {
            cmd.set_kernel(k64)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, pre)?;
            cmd.set_buffer(4, act)?;
            cmd.set_bytes(5, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
        } else {
            return Err(crate::error::TensorError::InvalidArg(
                "prim_bmm_nax_nt_bias_gelu_bf16_f32 unavailable on this backend".to_owned(),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bmm_nt_bias_gelu_f32(
        &self,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        bias: B::View<'_>,
        pre: B::View<'_>,
        act: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let params = BmmParams {
            batch: 1,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: 0,
            trans_b: 1,
            alpha: 1.0,
            beta: 0.0,
        };
        let grid_64 = m.div_ceil(64).saturating_mul(n.div_ceil(64));
        let prefer_nax32 = m <= 128 || n <= 128 || grid_64 < 64;
        if prefer_nax32 && let Some(ref k32) = self.bmm_nax32_nt_bias_gelu_f32 {
            cmd.set_kernel(k32)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, pre)?;
            cmd.set_buffer(4, act)?;
            cmd.set_bytes(5, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
        } else if let Some(ref k64) = self.bmm_nax_nt_bias_gelu_f32 {
            cmd.set_kernel(k64)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, pre)?;
            cmd.set_buffer(4, act)?;
            cmd.set_bytes(5, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))?;
        } else if let Some(ref kcpu) = self.bmm_nt_bias_gelu_f32 {
            cmd.set_kernel(kcpu)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, bias)?;
            cmd.set_buffer(3, pre)?;
            cmd.set_buffer(4, act)?;
            cmd.set_bytes(5, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), 1), (16, 16, 1))?;
        } else {
            return Err(crate::error::TensorError::InvalidArg(
                "prim_bmm_nt_bias_gelu_f32 unavailable on this backend".to_owned(),
            ));
        }
        Ok(())
    }

    pub(crate) fn encode_bmm_strided_f32(
        &self,
        backend: &B,
        cmd: &mut B::Batch,
        a: B::View<'_>,
        b: B::View<'_>,
        c: B::View<'_>,
        params: StridedBmmParams,
    ) -> Result<()> {
        let total_bh = (params.batch as usize) * (params.heads as usize);
        let m = params.m as usize;
        let n = params.n as usize;
        if total_bh == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        if cmd.try_encode_strided_bmm(
            B::reborrow(a),
            B::reborrow(b),
            B::reborrow(c),
            tensa_core::StridedBmmDescriptor {
                batch: params.batch as usize,
                heads: params.heads as usize,
                m,
                n,
                k: params.k as usize,
                a_row_stride: params.a_row_stride as usize,
                a_batch_stride: params.a_batch_stride as usize,
                a_head_stride: params.a_head_stride as usize,
                b_row_stride: params.b_row_stride as usize,
                b_batch_stride: params.b_batch_stride as usize,
                b_head_stride: params.b_head_stride as usize,
                c_row_stride: params.c_row_stride as usize,
                c_batch_stride: params.c_batch_stride as usize,
                c_head_stride: params.c_head_stride as usize,
                trans_a: params.trans_a != 0,
                trans_b: params.trans_b != 0,
                alpha: params.alpha,
                beta: params.beta,
            },
        )? {
            return Ok(());
        }
        let nax64 = if m >= 128 && n >= 128 {
            match (params.trans_a != 0, params.trans_b != 0) {
                (false, false) => self.bmm_strided_nax64_nn_f32.as_ref(),
                (false, true) => self.bmm_strided_nax64_nt_f32.as_ref(),
                (true, false) => self.bmm_strided_nax64_tn_f32.as_ref(),
                (true, true) => None,
            }
        } else {
            None
        };
        let nax = match (params.trans_a != 0, params.trans_b != 0) {
            (false, false) => self.bmm_strided_nax_nn_f32.as_ref(),
            (false, true) => self.bmm_strided_nax_nt_f32.as_ref(),
            (true, false) => self.bmm_strided_nax_tn_f32.as_ref(),
            (true, true) => None,
        };
        if let Some(k64) = nax64 {
            cmd.set_kernel(k64)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, c)?;
            cmd.set_bytes(3, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), total_bh), (128, 1, 1))?;
        } else if let Some(k_nax) = nax {
            cmd.set_kernel(k_nax)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, c)?;
            cmd.set_bytes(3, &params)?;
            cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), total_bh), (128, 1, 1))?;
        } else {
            cmd.set_kernel(&self.bmm_strided_f32)?;
            cmd.set_buffer(0, a)?;
            cmd.set_buffer(1, b)?;
            cmd.set_buffer(2, c)?;
            cmd.set_bytes(3, &params)?;
            if backend.caps().kind == DeviceKind::Metal {
                cmd.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), total_bh), (128, 1, 1))?;
            } else {
                cmd.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(16), total_bh), (16, 16, 1))?;
            }
        }
        Ok(())
    }
}

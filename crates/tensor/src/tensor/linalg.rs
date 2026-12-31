//! Linear algebra: batched matmul, Einstein summation, Cholesky, and solve (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    layout::Shape,
    prim_ops::{PrimBackend, QueuedPrim, StridedBmmParams, to_u32},
};

impl<B: PrimBackend> Tensor<B> {
    // ---- Linear algebra: matmul, bmm, einsum, cholesky, solve ----

    /// Batched matrix multiply with optional transpose flags (`op(self) @ op(rhs)`).
    ///
    /// Supports 2D `[M, K] x [K, N]` and N-D batched tensors with broadcast leading batch axes.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if ranks `< 2` or inner dimensions disagree.
    pub fn matmul_transposed(&self, rhs: &Self, trans_a: bool, trans_b: bool) -> Result<Self> {
        self.matmul_transposed_scaled(rhs, trans_a, trans_b, 1.0)
    }

    /// Batched matrix multiply with optional transpose flags and fused output scale `alpha`
    /// (`alpha * op(self) @ op(rhs)`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if ranks `< 2` or inner dimensions disagree.
    pub fn matmul_transposed_scaled(
        &self,
        rhs: &Self,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
    ) -> Result<Self> {
        if self.rank() < 2 || rhs.rank() < 2 {
            return Err(TensorError::Shape(format!(
                "matmul_transposed requires rank >= 2, got {:?} and {:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        // Native BF16 Tensor Core GEMM / batched strided BMM path (zero BF16->F32->BF16 upcast).
        if self.dtype == DType::BF16 && rhs.dtype == DType::BF16 {
            return self.matmul_transposed_scaled_bf16_inner(
                rhs,
                trans_a,
                trans_b,
                alpha,
                DType::BF16,
            );
        }
        let a_r = self.rank();
        let b_r = rhs.rank();
        let (m, ka) = if trans_a {
            (self.dims()[a_r - 1], self.dims()[a_r - 2])
        } else {
            (self.dims()[a_r - 2], self.dims()[a_r - 1])
        };
        let (kb, n) = if trans_b {
            (rhs.dims()[b_r - 1], rhs.dims()[b_r - 2])
        } else {
            (rhs.dims()[b_r - 2], rhs.dims()[b_r - 1])
        };
        if ka != kb {
            return Err(TensorError::Shape(format!(
                "matmul inner dim mismatch: {ka} vs {kb} (lhs={:?}, rhs={:?}, \
                 trans=({trans_a},{trans_b}))",
                self.dims(),
                rhs.dims()
            )));
        }
        let batch_shape = Shape::broadcast(&self.dims()[..a_r - 2], &rhs.dims()[..b_r - 2])?;
        let batch_size = batch_shape.numel();
        let orig_dtype = self.dtype;

        // Zero-copy 2D flatten fast path: `[B1, ..., M, K] @ [K, N]` (or `[N, K]^T`) avoids
        // physically broadcasting `rhs` `batch_size` times and routes directly to a single 2D
        // hardware GEMM (Metal 4 NAX / CUDA cuBLASLt / CPU AMX).
        if b_r == 2 && a_r >= 3 && !trans_a {
            let a_c = if self.dtype == DType::F32 {
                self.contiguous()?
            } else {
                self.to_dtype(DType::F32)?.contiguous()?
            };
            let b_c = if rhs.dtype == DType::F32 {
                rhs.contiguous()?
            } else {
                rhs.to_dtype(DType::F32)?.contiguous()?
            };
            let m_flat = batch_size * m;
            let mut out_dims = batch_shape.dims().to_vec();
            out_dims.push(m);
            out_dims.push(n);
            let c = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
            self.device.enqueue(QueuedPrim::Bmm {
                a: Arc::clone(&a_c.storage),
                b: Arc::clone(&b_c.storage),
                c: Arc::clone(&c.storage),
                batch_size: 1,
                m: m_flat,
                n,
                k: ka,
                trans_a: false,
                trans_b,
                alpha,
                beta: 0.0,
            })?;
            return if orig_dtype == DType::F32 {
                Ok(c)
            } else {
                c.to_dtype(orig_dtype)
            };
        }

        let mut a_bcast_dims = batch_shape.dims().to_vec();
        a_bcast_dims.push(self.dims()[a_r - 2]);
        a_bcast_dims.push(self.dims()[a_r - 1]);
        let mut b_bcast_dims = batch_shape.dims().to_vec();
        b_bcast_dims.push(rhs.dims()[b_r - 2]);
        b_bcast_dims.push(rhs.dims()[b_r - 1]);

        let a_c = if self.dtype == DType::F32 {
            self.broadcast_to(&a_bcast_dims)?.contiguous()?
        } else {
            self.to_dtype(DType::F32)?
                .broadcast_to(&a_bcast_dims)?
                .contiguous()?
        };
        let b_c = if rhs.dtype == DType::F32 {
            rhs.broadcast_to(&b_bcast_dims)?.contiguous()?
        } else {
            rhs.to_dtype(DType::F32)?
                .broadcast_to(&b_bcast_dims)?
                .contiguous()?
        };

        let mut out_dims = batch_shape.dims().to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let c = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        self.device.enqueue(QueuedPrim::Bmm {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            c: Arc::clone(&c.storage),
            batch_size,
            m,
            n,
            k: ka,
            trans_a,
            trans_b,
            alpha,
            beta: 0.0,
        })?;
        if orig_dtype == DType::F32 {
            Ok(c)
        } else {
            c.to_dtype(orig_dtype)
        }
    }

    /// PyTorch-compatible matrix multiplication supporting 1D dot, 2D GEMM, matrix-vector, and
    /// N-D batched broadcasted GEMM.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if dimensions are incompatible.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        match (self.rank(), rhs.rank()) {
            (1, 1) => {
                if self.dims()[0] != rhs.dims()[0] {
                    return Err(TensorError::Shape(format!(
                        "dot length mismatch: {} vs {}",
                        self.dims()[0],
                        rhs.dims()[0]
                    )));
                }
                self.mul(rhs)?.sum_all()
            }
            (1, _) => {
                let a = self.unsqueeze(0)?;
                let out = a.matmul_transposed(rhs, false, false)?;
                out.squeeze(Some((out.rank() - 2) as i32))
            }
            (_, 1) => {
                let b = rhs.unsqueeze(1)?;
                let out = self.matmul_transposed(&b, false, false)?;
                out.squeeze(Some((out.rank() - 1) as i32))
            }
            _ => self.matmul_transposed(rhs, false, false),
        }
    }

    /// Strict 3D batched matrix multiply `[B, M, K] @ [B, K, N] -> [B, M, N]`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if either operand is not 3D or batch sizes differ.
    pub fn bmm(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 3 || rhs.rank() != 3 {
            return Err(TensorError::Shape(format!(
                "bmm expects two 3D tensors, got {:?} and {:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        if self.dims()[0] != rhs.dims()[0] {
            return Err(TensorError::Shape(format!(
                "bmm batch mismatch: {} vs {}",
                self.dims()[0],
                rhs.dims()[0]
            )));
        }
        self.matmul_transposed(rhs, false, false)
    }

    /// Fused 2D linear forward `self[M, K] @ weight[N, K]^T + bias[N]` (single Metal 4 NAX /
    /// cuBLASLt / AMX dispatch with bias epilogue, zero extra buffer allocation).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn linear_nt_bias(&self, weight: &Self, bias: &Self) -> Result<Self> {
        if self.rank() != 2 || weight.rank() != 2 || bias.rank() != 1 {
            return Err(TensorError::Shape(format!(
                "linear_nt_bias expects [M,K], [N,K], [N], got {:?}, {:?}, {:?}",
                self.dims(),
                weight.dims(),
                bias.dims()
            )));
        }
        let (m, k) = (self.dims()[0], self.dims()[1]);
        let (n, wk) = (weight.dims()[0], weight.dims()[1]);
        if k != wk || bias.dims()[0] != n {
            return Err(TensorError::Shape(format!(
                "linear_nt_bias dim mismatch: [{m},{k}] @ [{n},{wk}]^T + [{}]",
                bias.dims()[0]
            )));
        }
        let orig_dtype = self.dtype;
        // Native BF16 hardware fast path (CUDA cuBLASLt BF16 + fused bias epilogue, Metal 4 NAX
        // BF16 Tensor Core GEMM, or portable BF16 tiled GEMM with FP32 accumulation).
        if weight.dtype == DType::BF16 {
            return self.linear_nt_bias_bf16_inner(weight, bias, m, n, k);
        }
        let a_c = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let b_c = if weight.dtype == DType::F32 {
            weight.contiguous()?
        } else {
            weight.to_dtype(DType::F32)?.contiguous()?
        };
        let bias_c = if bias.dtype == DType::F32 {
            bias.contiguous()?
        } else {
            bias.to_dtype(DType::F32)?.contiguous()?
        };
        let c = Self::alloc_uninit(&self.device, [m, n], DType::F32)?;
        self.device.enqueue(QueuedPrim::BmmNtBias {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            bias: Arc::clone(&bias_c.storage),
            c: Arc::clone(&c.storage),
            m,
            n,
            k,
        })?;
        if orig_dtype == DType::F32 {
            Ok(c)
        } else {
            c.to_dtype(orig_dtype)
        }
    }

    /// In-place 2D FP32 GEMM accumulate: `out += op(self) @ op(rhs)` (`beta = 1.0`), avoiding
    /// intermediate buffer allocations and elementwise `Add` kernels during multi-branch backward
    /// passes (e.g., QKV projections and SwiGLU `gate + up` projections).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes/dtypes are incompatible or `out` is non-contiguous.
    pub fn matmul_add_inplace(
        &self,
        rhs: &Self,
        out: &Self,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<()> {
        if self.rank() != 2 || rhs.rank() != 2 || out.rank() != 2 || !out.is_contiguous() {
            return Err(TensorError::Shape(format!(
                "matmul_add_inplace requires contiguous 2D tensors, got {:?}, {:?}, {:?}",
                self.dims(),
                rhs.dims(),
                out.dims()
            )));
        }
        let (m, ka) = if trans_a {
            (self.dims()[1], self.dims()[0])
        } else {
            (self.dims()[0], self.dims()[1])
        };
        let (kb, n) = if trans_b {
            (rhs.dims()[1], rhs.dims()[0])
        } else {
            (rhs.dims()[0], rhs.dims()[1])
        };
        if ka != kb || out.dims() != [m, n] || !matches!(out.dtype, DType::F32 | DType::BF16) {
            return Err(TensorError::Shape(format!(
                "matmul_add_inplace dim/dtype mismatch: [{m},{ka}] @ [{kb},{n}] -> {:?} ({:?})",
                out.dims(),
                out.dtype
            )));
        }
        if self.dtype == DType::BF16 && rhs.dtype == DType::BF16 {
            return self.matmul_add_inplace_bf16_inner(rhs, out, m, n, ka, trans_a, trans_b);
        }
        if out.dtype != DType::F32 {
            return Err(TensorError::DType {
                expected: "F32 output (or BF16 inputs with BF16/F32 output)",
                got: out.dtype,
            });
        }
        let a_c = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let b_c = if rhs.dtype == DType::F32 {
            rhs.contiguous()?
        } else {
            rhs.to_dtype(DType::F32)?.contiguous()?
        };
        self.device.enqueue(QueuedPrim::Bmm {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            c: Arc::clone(&out.storage),
            batch_size: 1,
            m,
            n,
            k: ka,
            trans_a,
            trans_b,
            alpha: 1.0,
            beta: 1.0,
        })
    }

    /// Fused 2D linear + bias + tanh-GeLU forward returning `(pre_activation, gelu(pre))` in one
    /// single Metal 4 NAX / CPU L1-hot pass (eliminating the separate GeLU DRAM read pass).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn linear_nt_bias_gelu(&self, weight: &Self, bias: &Self) -> Result<(Self, Self)> {
        if self.rank() != 2 || weight.rank() != 2 || bias.rank() != 1 {
            return Err(TensorError::Shape(format!(
                "linear_nt_bias_gelu expects [M,K], [N,K], [N], got {:?}, {:?}, {:?}",
                self.dims(),
                weight.dims(),
                bias.dims()
            )));
        }
        let (m, k) = (self.dims()[0], self.dims()[1]);
        let (n, wk) = (weight.dims()[0], weight.dims()[1]);
        if k != wk || bias.dims()[0] != n {
            return Err(TensorError::Shape(format!(
                "linear_nt_bias_gelu dim mismatch: [{m},{k}] @ [{n},{wk}]^T + [{}]",
                bias.dims()[0]
            )));
        }
        if weight.dtype == DType::BF16
            && self.dtype == DType::F32
            && bias.dtype == DType::F32
            && self.device.prim_ops().has_bmm_nt_bias_gelu_bf16()
        {
            let a_bf16 = self.to_dtype(DType::BF16)?.contiguous()?;
            let b_bf16 = weight.contiguous()?;
            let bias_c = bias.contiguous()?;
            let pre = Self::alloc_uninit(&self.device, [m, n], DType::F32)?;
            let act = Self::alloc_uninit(&self.device, [m, n], DType::F32)?;
            self.device.enqueue(QueuedPrim::BmmNtBiasGeluBf16 {
                a: Arc::clone(&a_bf16.storage),
                b: Arc::clone(&b_bf16.storage),
                bias: Arc::clone(&bias_c.storage),
                pre: Arc::clone(&pre.storage),
                act: Arc::clone(&act.storage),
                m,
                n,
                k,
            })?;
            return Ok((pre, act));
        }
        if self.dtype != DType::F32
            || weight.dtype != DType::F32
            || bias.dtype != DType::F32
            || !self.device.prim_ops().has_bmm_nt_bias_gelu()
        {
            let pre = self.linear_nt_bias(weight, bias)?;
            let act = pre.gelu()?;
            return Ok((pre, act));
        }
        let a_c = self.contiguous()?;
        let b_c = weight.contiguous()?;
        let bias_c = bias.contiguous()?;
        let pre = Self::alloc_uninit(&self.device, [m, n], DType::F32)?;
        let act = Self::alloc_uninit(&self.device, [m, n], DType::F32)?;
        self.device.enqueue(QueuedPrim::BmmNtBiasGelu {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            bias: Arc::clone(&bias_c.storage),
            pre: Arc::clone(&pre.storage),
            act: Arc::clone(&act.storage),
            m,
            n,
            k,
        })?;
        Ok((pre, act))
    }

    /// General strided-head batched FP32 GEMM (`C[b, h] = alpha * op(A[b, h]) @ op(B[b, h])`)
    /// operating directly on `[B, S, H, D]` and `[B, H, S_q, S_kv]` tensors with zero transpose
    /// copies across Metal 4 NAX, Metal 2/3, CUDA, and CPU Accelerate AMX.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bmm_strided(
        &self,
        rhs: &Self,
        out_dims: impl Into<Shape>,
        batch: usize,
        heads: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        a_strides_bhr: (usize, usize, usize),
        b_strides_bhr: (usize, usize, usize),
        c_strides_bhr: (usize, usize, usize),
        alpha: f32,
    ) -> Result<Self> {
        if self.dtype == DType::BF16 && rhs.dtype == DType::BF16 {
            return self.bmm_strided_bf16_inner(
                rhs,
                out_dims,
                DType::BF16,
                batch,
                heads,
                m,
                n,
                k,
                trans_a,
                trans_b,
                a_strides_bhr,
                b_strides_bhr,
                c_strides_bhr,
                alpha,
            );
        }
        let a_c = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let b_c = if rhs.dtype == DType::F32 {
            rhs.contiguous()?
        } else {
            rhs.to_dtype(DType::F32)?.contiguous()?
        };
        let c = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        let params = StridedBmmParams {
            batch: to_u32(batch, "batch")?,
            heads: to_u32(heads, "heads")?,
            m: to_u32(m, "m")?,
            n: to_u32(n, "n")?,
            k: to_u32(k, "k")?,
            trans_a: u32::from(trans_a),
            trans_b: u32::from(trans_b),
            _pad0: 0,
            a_batch_stride: to_u32(a_strides_bhr.0, "a_bs")?,
            a_head_stride: to_u32(a_strides_bhr.1, "a_hs")?,
            a_row_stride: to_u32(a_strides_bhr.2, "a_rs")?,
            b_batch_stride: to_u32(b_strides_bhr.0, "b_bs")?,
            b_head_stride: to_u32(b_strides_bhr.1, "b_hs")?,
            b_row_stride: to_u32(b_strides_bhr.2, "b_rs")?,
            c_batch_stride: to_u32(c_strides_bhr.0, "c_bs")?,
            c_head_stride: to_u32(c_strides_bhr.1, "c_hs")?,
            c_row_stride: to_u32(c_strides_bhr.2, "c_rs")?,
            alpha,
            beta: 0.0,
            _pad1: 0,
        };
        self.device.enqueue(QueuedPrim::BmmStrided {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            c: Arc::clone(&c.storage),
            params,
        })?;
        Ok(c)
    }

    /// Device-native 2D (or 1D with `h=1, kh=1`) `im2col`:
    /// `self: [N, C_in, H_in, W_in]` -> `[C_in * Kh * Kw, N * H_out * W_out]`.
    ///
    /// Executes entirely on the target device (Metal / CUDA / multithreaded CPU) with zero
    /// GPU-to-CPU synchronization.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `self` is not 4D.
    #[allow(clippy::too_many_arguments)]
    pub fn im2col_2d(
        &self,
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
    ) -> Result<Self> {
        if self.rank() != 4 {
            return Err(TensorError::Shape(format!(
                "im2col_2d expects 4D [N, C, H, W], got {:?}",
                self.dims()
            )));
        }
        let (batch, c_in, h_in, w_in) = (
            self.dims()[0],
            self.dims()[1],
            self.dims()[2],
            self.dims()[3],
        );
        let x_c = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let col = Self::alloc_uninit(
            &self.device,
            [c_in * kh * kw, batch * h_out * w_out],
            DType::F32,
        )?;
        self.device.enqueue(QueuedPrim::Im2Col2d {
            x: Arc::clone(&x_c.storage),
            col: Arc::clone(&col.storage),
            batch,
            c_in,
            h_in,
            w_in,
            kh,
            kw,
            h_out,
            w_out,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw,
        })?;
        Ok(col)
    }

    /// Device-native zero-atomic gather `col2im`:
    /// `self: [C_in * Kh * Kw, N * H_out * W_out]` -> `[N, C_in, H_in, W_in]`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `self` is not 2D.
    #[allow(clippy::too_many_arguments)]
    pub fn col2im_2d(
        &self,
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
    ) -> Result<Self> {
        if self.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "col2im_2d expects 2D [C*Kh*Kw, N*H_out*W_out], got {:?}",
                self.dims()
            )));
        }
        let col_c = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let dx = Self::alloc_uninit(&self.device, [batch, c_in, h_in, w_in], DType::F32)?;
        self.device.enqueue(QueuedPrim::Col2Im2d {
            col: Arc::clone(&col_c.storage),
            dx: Arc::clone(&dx.storage),
            batch,
            c_in,
            h_in,
            w_in,
            kh,
            kw,
            h_out,
            w_out,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw,
        })?;
        Ok(dx)
    }

    /// General Einstein summation (`einsum`, e.g. `"bij,bjk->bik"`, `"bhqd,bhkd->bhqk"`,
    /// `"ij->ji"`, `"ii->"`) with pairwise contraction acceleration over [`Tensor::matmul`].
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] or [`TensorError::Shape`] on malformed equations or
    /// mismatched axis lengths.
    pub fn einsum(equation: &str, operands: &[&Self]) -> Result<Self> {
        let eq: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
        let (lhs_str, rhs_opt) = match eq.split_once("->") {
            Some((l, r)) => (l, Some(r)),
            None => (eq.as_str(), None),
        };
        let in_subs: Vec<Vec<char>> = lhs_str
            .split(',')
            .map(|s| s.chars().collect::<Vec<char>>())
            .collect();
        if in_subs.len() != operands.len() || operands.is_empty() {
            return Err(TensorError::InvalidArg(format!(
                "einsum equation '{equation}' expects {} operands, got {}",
                in_subs.len(),
                operands.len()
            )));
        }
        let mut label_sizes: HashMap<char, usize> = HashMap::new();
        let mut label_counts: BTreeMap<char, usize> = BTreeMap::new();
        for (sub, &op) in in_subs.iter().zip(operands) {
            if sub.len() != op.rank() {
                return Err(TensorError::Shape(format!(
                    "einsum subscript len {} != operand rank {}",
                    sub.len(),
                    op.rank()
                )));
            }
            for (&ch, &sz) in sub.iter().zip(op.dims()) {
                if let Some(&prev) = label_sizes.get(&ch)
                    && prev != sz
                {
                    return Err(TensorError::Shape(format!(
                        "einsum label '{ch}' size mismatch: {prev} vs {sz}"
                    )));
                }
                label_sizes.insert(ch, sz);
                *label_counts.entry(ch).or_insert(0) += 1;
            }
        }
        let out_sub: Vec<char> = match rhs_opt {
            Some(r) => r.chars().collect(),
            None => label_counts
                .iter()
                .filter_map(|(&ch, &cnt)| (cnt == 1).then_some(ch))
                .collect(),
        };
        for &ch in &out_sub {
            if !label_sizes.contains_key(&ch) {
                return Err(TensorError::InvalidArg(format!(
                    "einsum output label '{ch}' not found in inputs"
                )));
            }
        }

        // Fast-path binary contraction lowered directly to permute + reshape + matmul!
        if operands.len() == 2
            && has_unique_labels(&in_subs[0])
            && has_unique_labels(&in_subs[1])
            && has_unique_labels(&out_sub)
        {
            return einsum_binary_via_matmul(
                operands[0],
                &in_subs[0],
                operands[1],
                &in_subs[1],
                &out_sub,
            );
        }

        // General N-operand reference evaluator (handles traces, diagonals, outer products, >=3
        // ops)
        let mut all_labels: Vec<char> = out_sub.clone();
        for sub in &in_subs {
            for &ch in sub {
                if !all_labels.contains(&ch) {
                    all_labels.push(ch);
                }
            }
        }
        let out_dims: Vec<usize> = out_sub.iter().map(|c| label_sizes[c]).collect();
        let out_shape = Shape::new(out_dims.clone());
        let contract_labels = &all_labels[out_sub.len()..];
        let contract_dims: Vec<usize> = contract_labels.iter().map(|c| label_sizes[c]).collect();
        let contract_total: usize = contract_dims.iter().product::<usize>().max(1);

        let host_ops: Vec<Vec<f32>> = operands
            .iter()
            .map(|t| t.to_vec_f32())
            .collect::<Result<Vec<_>>>()?;
        let op_strides: Vec<Vec<usize>> = operands
            .iter()
            .map(|t| t.shape().contiguous_strides())
            .collect();
        let label_pos: HashMap<char, usize> = all_labels
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i))
            .collect();
        let op_label_idx: Vec<Vec<usize>> = in_subs
            .iter()
            .map(|sub| sub.iter().map(|c| label_pos[c]).collect())
            .collect();

        let out_numel = out_shape.numel();
        let mut result = vec![0.0_f32; out_numel];
        let mut coords = vec![0_usize; all_labels.len()];
        for (out_flat, out_slot) in result.iter_mut().enumerate() {
            let mut rem = out_flat;
            for d in (0..out_sub.len()).rev() {
                let dim = out_dims[d];
                coords[d] = rem % dim;
                rem /= dim;
            }
            let mut sum = 0.0_f64;
            for c_flat in 0..contract_total {
                let mut crem = c_flat;
                for d in (0..contract_labels.len()).rev() {
                    let dim = contract_dims[d];
                    coords[out_sub.len() + d] = crem % dim;
                    crem /= dim;
                }
                let mut prod = 1.0_f64;
                for (op_i, data) in host_ops.iter().enumerate() {
                    let mut off = 0_usize;
                    for (&lidx, &st) in op_label_idx[op_i].iter().zip(&op_strides[op_i]) {
                        off += coords[lidx] * st;
                    }
                    prod *= f64::from(data[off]);
                }
                sum += prod;
            }
            *out_slot = sum as f32;
        }
        let first = operands[0];
        let out = Self::from_slice_f32(&first.device, &result, out_shape)?;
        if first.dtype == DType::F32 {
            Ok(out)
        } else {
            out.to_dtype(first.dtype)
        }
    }

    /// Batched lower-triangular Cholesky decomposition `A = L @ L^T` for symmetric positive
    /// definite matrices `[..., N, N]`.
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] if a matrix is not positive definite, or
    /// [`TensorError::Shape`] if `rank < 2` or not square.
    pub fn cholesky(&self) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape("cholesky requires rank >= 2".to_owned()));
        }
        let n = self.dims()[self.rank() - 1];
        if self.dims()[self.rank() - 2] != n {
            return Err(TensorError::Shape(format!(
                "cholesky requires square matrices, got {:?}",
                self.dims()
            )));
        }
        let batches: usize = self.dims()[..self.rank() - 2].iter().product();
        let src = self.to_vec_f32()?;
        let mut out = vec![0.0_f32; src.len()];
        for b in 0..batches {
            let base = b * n * n;
            let mut l = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..=i {
                    let mut sum = f64::from(src[base + i * n + j]);
                    for k in 0..j {
                        sum -= l[i * n + k] * l[j * n + k];
                    }
                    if i == j {
                        if sum <= 0.0 {
                            return Err(TensorError::InvalidArg(format!(
                                "cholesky failed: matrix {b} is not positive definite at pivot \
                                 {i} (val={sum})"
                            )));
                        }
                        l[i * n + j] = sum.sqrt();
                    } else {
                        l[i * n + j] = sum / l[j * n + j];
                    }
                }
            }
            for idx in 0..n * n {
                out[base + idx] = l[idx] as f32;
            }
        }
        let res = Self::from_slice_f32(&self.device, &out, self.shape().clone())?;
        if self.dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(self.dtype)
        }
    }

    /// Solves the batched linear system `self @ X = rhs` via FP64 LU decomposition with partial
    /// pivoting (`self`: `[..., N, N]`, `rhs`: `[..., N, K]` or `[..., N]`).
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] if `self` is singular, or [`TensorError::Shape`] on
    /// incompatible dimensions.
    pub fn solve(&self, rhs: &Self) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape("solve requires A rank >= 2".to_owned()));
        }
        let n = self.dims()[self.rank() - 1];
        if self.dims()[self.rank() - 2] != n {
            return Err(TensorError::Shape(format!(
                "solve requires square A, got {:?}",
                self.dims()
            )));
        }
        let rhs_is_vec = rhs.rank() == self.rank() - 1;
        let rhs_mat = if rhs_is_vec {
            rhs.unsqueeze(-1)?
        } else {
            rhs.clone()
        };
        if rhs_mat.rank() != self.rank()
            || rhs_mat.dims()[..self.rank() - 2] != self.dims()[..self.rank() - 2]
            || rhs_mat.dims()[self.rank() - 2] != n
        {
            return Err(TensorError::Shape(format!(
                "solve shape mismatch: A={:?}, B={:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        let k = rhs_mat.dims()[rhs_mat.rank() - 1];
        let batches: usize = self.dims()[..self.rank() - 2].iter().product();
        let a_data = self.to_vec_f32()?;
        let b_data = rhs_mat.to_vec_f32()?;
        let mut x_data = vec![0.0_f32; batches * n * k];

        for batch in 0..batches {
            let a_base = batch * n * n;
            let b_base = batch * n * k;
            let mut lu: Vec<f64> = a_data[a_base..a_base + n * n]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let mut piv: Vec<usize> = (0..n).collect();
            for col in 0..n {
                let mut pivot_row = col;
                let mut max_abs = lu[col * n + col].abs();
                for r in (col + 1)..n {
                    let v = lu[r * n + col].abs();
                    if v > max_abs {
                        max_abs = v;
                        pivot_row = r;
                    }
                }
                if max_abs < 1e-12 {
                    return Err(TensorError::InvalidArg(format!(
                        "solve failed: matrix {batch} is singular at column {col}"
                    )));
                }
                if pivot_row != col {
                    piv.swap(col, pivot_row);
                    for j in 0..n {
                        lu.swap(col * n + j, pivot_row * n + j);
                    }
                }
                let diag = lu[col * n + col];
                for r in (col + 1)..n {
                    lu[r * n + col] /= diag;
                    let mult = lu[r * n + col];
                    for j in (col + 1)..n {
                        lu[r * n + j] -= mult * lu[col * n + j];
                    }
                }
            }
            for rhs_col in 0..k {
                let mut y = vec![0.0_f64; n];
                for i in 0..n {
                    let mut s = f64::from(b_data[b_base + piv[i] * k + rhs_col]);
                    for j in 0..i {
                        s -= lu[i * n + j] * y[j];
                    }
                    y[i] = s;
                }
                for i in (0..n).rev() {
                    let mut s = y[i];
                    for j in (i + 1)..n {
                        s -= lu[i * n + j] * y[j];
                    }
                    y[i] = s / lu[i * n + i];
                }
                for i in 0..n {
                    x_data[b_base + i * k + rhs_col] = y[i] as f32;
                }
            }
        }
        let res = Self::from_slice_f32(&self.device, &x_data, rhs_mat.shape().clone())?;
        let res = if rhs_is_vec {
            res.squeeze(Some(-1))?
        } else {
            res
        };
        if self.dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(self.dtype)
        }
    }
}

fn has_unique_labels(labels: &[char]) -> bool {
    for i in 0..labels.len() {
        for j in (i + 1)..labels.len() {
            if labels[i] == labels[j] {
                return false;
            }
        }
    }
    true
}

/// Lowers any unique-label binary `einsum` into `(permute -> reshape -> matmul -> reshape ->
/// permute)` so GPU Tensor Cores / AMX accelerate contractions like `"bhqd,bhkd->bhqk"` and
/// `"bij,bjk->bik"`.
fn einsum_binary_via_matmul<B: PrimBackend>(
    a: &Tensor<B>,
    sub_a: &[char],
    b: &Tensor<B>,
    sub_b: &[char],
    out_sub: &[char],
) -> Result<Tensor<B>> {
    let mut cur_a = a.clone();
    let mut cur_sub_a = sub_a.to_vec();
    let mut i = 0;
    while i < cur_sub_a.len() {
        let ch = cur_sub_a[i];
        if !sub_b.contains(&ch) && !out_sub.contains(&ch) {
            cur_a = cur_a.sum_dim(i as i32, false)?;
            cur_sub_a.remove(i);
        } else {
            i += 1;
        }
    }
    let mut cur_b = b.clone();
    let mut cur_sub_b = sub_b.to_vec();
    let mut j = 0;
    while j < cur_sub_b.len() {
        let ch = cur_sub_b[j];
        if !cur_sub_a.contains(&ch) && !out_sub.contains(&ch) {
            cur_b = cur_b.sum_dim(j as i32, false)?;
            cur_sub_b.remove(j);
        } else {
            j += 1;
        }
    }

    let mut batch_labels = Vec::new();
    let mut contract_labels = Vec::new();
    let mut free_a = Vec::new();
    let mut free_b = Vec::new();

    for &ch in &cur_sub_a {
        if cur_sub_b.contains(&ch) {
            if out_sub.contains(&ch) {
                batch_labels.push(ch);
            } else {
                contract_labels.push(ch);
            }
        } else {
            free_a.push(ch);
        }
    }
    for &ch in &cur_sub_b {
        if !cur_sub_a.contains(&ch) {
            free_b.push(ch);
        }
    }

    let perm_for = |cur: &[char], groups: &[&[char]]| -> Vec<usize> {
        let mut p = Vec::with_capacity(cur.len());
        for g in groups {
            for &ch in *g {
                if let Some(pos) = cur.iter().position(|&x| x == ch) {
                    p.push(pos);
                }
            }
        }
        p
    };

    let pa = perm_for(&cur_sub_a, &[&batch_labels, &free_a, &contract_labels]);
    let pb = perm_for(&cur_sub_b, &[&batch_labels, &contract_labels, &free_b]);
    let a_p = cur_a.permute(&pa)?;
    let b_p = cur_b.permute(&pb)?;

    let batch_dims: Vec<usize> = batch_labels
        .iter()
        .map(|ch| {
            let pos = cur_sub_a.iter().position(|x| x == ch).unwrap_or(0);
            cur_a.dims()[pos]
        })
        .collect();
    let m_dims: Vec<usize> = free_a
        .iter()
        .map(|ch| {
            let pos = cur_sub_a.iter().position(|x| x == ch).unwrap_or(0);
            cur_a.dims()[pos]
        })
        .collect();
    let k_dims: Vec<usize> = contract_labels
        .iter()
        .map(|ch| {
            let pos = cur_sub_a.iter().position(|x| x == ch).unwrap_or(0);
            cur_a.dims()[pos]
        })
        .collect();
    let n_dims: Vec<usize> = free_b
        .iter()
        .map(|ch| {
            let pos = cur_sub_b.iter().position(|x| x == ch).unwrap_or(0);
            cur_b.dims()[pos]
        })
        .collect();

    let batch_sz: usize = batch_dims.iter().product::<usize>().max(1);
    let m_sz: usize = m_dims.iter().product::<usize>().max(1);
    let k_sz: usize = k_dims.iter().product::<usize>().max(1);
    let n_sz: usize = n_dims.iter().product::<usize>().max(1);

    let a_3d = a_p.reshape([batch_sz, m_sz, k_sz])?;
    let b_3d = b_p.reshape([batch_sz, k_sz, n_sz])?;
    let c_3d = a_3d.bmm(&b_3d)?;

    let mut cur_out_labels = Vec::new();
    let mut cur_out_dims = Vec::new();
    for (&ch, &d) in batch_labels.iter().zip(&batch_dims) {
        cur_out_labels.push(ch);
        cur_out_dims.push(d);
    }
    for (&ch, &d) in free_a.iter().zip(&m_dims) {
        cur_out_labels.push(ch);
        cur_out_dims.push(d);
    }
    for (&ch, &d) in free_b.iter().zip(&n_dims) {
        cur_out_labels.push(ch);
        cur_out_dims.push(d);
    }

    if out_sub.is_empty() {
        return c_3d.reshape(Shape::scalar());
    }
    let c_nd = c_3d.reshape(cur_out_dims)?;
    let out_perm: Vec<usize> = out_sub
        .iter()
        .map(|ch| cur_out_labels.iter().position(|x| x == ch).unwrap_or(0))
        .collect();
    c_nd.permute(&out_perm)?.contiguous()
}

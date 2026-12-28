//! Backend-neutral GEMM and strided batched-matmul descriptors for vendor BLAS / Tensor Core
//! dispatch (`clade:DES-497`, `clade:DES-539`, `clade:DES-545` §2.1).
#![forbid(unsafe_code)]

use crate::fp8::DType;

/// Row-major matrix multiplication transpose convention for hardware BLAS fast paths
/// (`clade:DES-497`, M0-PR3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GemmLayout {
    /// `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T` (linear forward).
    Nt,
    /// `C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]` (input gradient `dX`).
    Nn,
    /// `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]` (weight gradient `dW`).
    Tn,
}

/// Backend-neutral descriptor for a strided 2D-batched (`[batch, heads]`) row-major FP32 GEMM
/// dispatch eligible for vendor BLAS / Tensor Core fast paths (e.g. CUDA `cuBLASLt` strided
/// batched matmul, `clade:DES-539` §1A).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StridedBmmDescriptor {
    /// Outer batch dimension `B`.
    pub batch: usize,
    /// Inner head dimension `H`.
    pub heads: usize,
    /// Output row count `M`.
    pub m: usize,
    /// Output column count `N`.
    pub n: usize,
    /// Inner contraction dimension `K`.
    pub k: usize,
    /// Leading row stride (elements) of `A`.
    pub a_row_stride: usize,
    /// Batch stride (elements) of `A`.
    pub a_batch_stride: usize,
    /// Head stride (elements) of `A`.
    pub a_head_stride: usize,
    /// Leading row stride (elements) of `B`.
    pub b_row_stride: usize,
    /// Batch stride (elements) of `B`.
    pub b_batch_stride: usize,
    /// Head stride (elements) of `B`.
    pub b_head_stride: usize,
    /// Leading row stride (elements) of `C`.
    pub c_row_stride: usize,
    /// Batch stride (elements) of `C`.
    pub c_batch_stride: usize,
    /// Head stride (elements) of `C`.
    pub c_head_stride: usize,
    /// Whether `A` is transposed (`A[K, M]^T`).
    pub trans_a: bool,
    /// Whether `B` is transposed (`B[N, K]^T`).
    pub trans_b: bool,
    /// Scalar multiplier `alpha`.
    pub alpha: f32,
    /// Accumulation scale `beta`.
    pub beta: f32,
}

/// Backend-neutral descriptor for a single row-major GEMM dispatch eligible for vendor BLAS /
/// Tensor Core fast paths (e.g. CUDA `cuBLASLt`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemmDescriptor {
    /// Matrix transpose convention (`Nt`, `Nn`, or `Tn`).
    pub layout: GemmLayout,
    /// Input matrix element type (`DType::BF16`, `DType::F16`, `DType::F32`, or FP8).
    pub in_dtype: DType,
    /// Output/accumulator destination element type (`DType::BF16`, `DType::F16`, or `DType::F32`).
    pub out_dtype: DType,
    /// Output row count `M`.
    pub m: usize,
    /// Output column count `N`.
    pub n: usize,
    /// Reduction inner dimension `K`.
    pub k: usize,
    /// Multiplicative product scale `alpha`.
    pub alpha: f32,
    /// Destination accumulate scale `beta` (`0.0` = overwrite, `1.0` = accumulate).
    pub beta: f32,
}

/// Extended FP8 Tensor Core GEMM descriptor supporting mixed `F8E5M2 × F8E4M3` backward operands
/// and explicit fast-accumulation control (`clade:DES-545` §2.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fp8GemmDescriptor {
    /// Base row-major GEMM geometry, `A` input dtype (`in_dtype`), output dtype, and scales.
    pub base: GemmDescriptor,
    /// Optional distinct `B` matrix element type (when `None`, defaults to `base.in_dtype`).
    /// FP8 backward GEMMs pass `F8E5M2` for `dY` and `F8E4M3` for `W`/`X`.
    pub b_dtype: Option<DType>,
    /// Whether to allow fast FP8 accumulation (`CUBLASLT_MATMUL_DESC_FAST_ACCUM`). Set to `false`
    /// for precision-sensitive FP8 layers.
    pub fast_accum: bool,
}

impl Fp8GemmDescriptor {
    /// Wraps a standard [`GemmDescriptor`] with symmetric `A`/`B` dtype and `fast_accum = true`.
    #[inline]
    #[must_use]
    pub const fn from_gemm(base: GemmDescriptor) -> Self {
        Self {
            base,
            b_dtype: None,
            fast_accum: true,
        }
    }

    /// Effective element type of operand `A`.
    #[inline]
    #[must_use]
    pub const fn a_dtype(self) -> DType {
        self.base.in_dtype
    }

    /// Effective element type of operand `B`.
    #[inline]
    #[must_use]
    pub const fn effective_b_dtype(self) -> DType {
        match self.b_dtype {
            Some(dt) => dt,
            None => self.base.in_dtype,
        }
    }
}

impl From<GemmDescriptor> for Fp8GemmDescriptor {
    #[inline]
    fn from(base: GemmDescriptor) -> Self {
        Self::from_gemm(base)
    }
}

#[cfg(test)]
mod tests {
    use super::{Fp8GemmDescriptor, GemmDescriptor, GemmLayout};
    use crate::fp8::DType;

    #[test]
    fn test_should_resolve_mixed_fp8_operand_dtypes() {
        let base = GemmDescriptor {
            layout: GemmLayout::Nt,
            in_dtype: DType::F8E5M2,
            out_dtype: DType::BF16,
            m: 64,
            n: 128,
            k: 256,
            alpha: 1.0,
            beta: 0.0,
        };
        let sym = Fp8GemmDescriptor::from(base);
        assert_eq!(sym.a_dtype(), DType::F8E5M2);
        assert_eq!(sym.effective_b_dtype(), DType::F8E5M2);
        assert!(sym.fast_accum);

        let mixed = Fp8GemmDescriptor {
            base,
            b_dtype: Some(DType::F8E4M3),
            fast_accum: false,
        };
        assert_eq!(mixed.a_dtype(), DType::F8E5M2);
        assert_eq!(mixed.effective_b_dtype(), DType::F8E4M3);
        assert!(!mixed.fast_accum);
    }
}

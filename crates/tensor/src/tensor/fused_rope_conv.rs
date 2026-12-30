//! Fused zero-transpose Interleaved RoPE (`[B, S, H, D]`) and single-pass channel-last Grouped
//! 1D Convolution (`[B, T, D]` with optional fused Mish) methods on [`Tensor`].
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    prim_ops::{GroupedConv1dParams, PrimBackend, QueuedPrim, RopeBshdParams, to_u32},
};

fn ensure_f32_contiguous<B: PrimBackend>(t: &Tensor<B>) -> Result<Tensor<B>> {
    match t.dtype() {
        DType::F32 => t.contiguous(),
        DType::F16 | DType::BF16 => t.to_dtype(DType::F32)?.contiguous(),
        got => Err(TensorError::DType {
            expected: "F32, F16, or BF16",
            got,
        }),
    }
}

impl<B: PrimBackend> Tensor<B> {
    fn rope_bshd_impl(
        &self,
        cos: &Self,
        sin: &Self,
        backward: bool,
        half_split: bool,
    ) -> Result<Self> {
        let op_name = if half_split {
            "rope_half_split_bshd"
        } else {
            "rope_interleaved_bshd"
        };
        if self.rank() != 4 || cos.rank() != 2 || sin.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "{op_name} expects x [B,S,H,D] and cos/sin [S,D/2], got x={:?}, cos={:?}, sin={:?}",
                self.dims(),
                cos.dims(),
                sin.dims()
            )));
        }
        let (b, s, h, d) = (
            self.dims()[0],
            self.dims()[1],
            self.dims()[2],
            self.dims()[3],
        );
        if !d.is_multiple_of(2) || cos.dims() != [s, d / 2] || sin.dims() != [s, d / 2] {
            return Err(TensorError::Shape(format!(
                "{op_name} incompatible dims x={:?}, cos={:?}, sin={:?}",
                self.dims(),
                cos.dims(),
                sin.dims()
            )));
        }
        let x_c = ensure_f32_contiguous(self)?;
        let cos_c = ensure_f32_contiguous(cos)?;
        let sin_c = ensure_f32_contiguous(sin)?;
        let y = Self::alloc_uninit(&self.device, [b, s, h, d], DType::F32)?;
        let params = RopeBshdParams {
            batch: to_u32(b, "batch")?,
            seq: to_u32(s, "seq")?,
            heads: to_u32(h, "heads")?,
            half_dim: to_u32(d / 2, "half_dim")?,
            sin_sign: if backward { -1.0 } else { 1.0 },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let queued = if half_split {
            QueuedPrim::RopeHalfSplitBshd {
                x: Arc::clone(&x_c.storage),
                cos: Arc::clone(&cos_c.storage),
                sin: Arc::clone(&sin_c.storage),
                y: Arc::clone(&y.storage),
                params,
            }
        } else {
            QueuedPrim::RopeInterleavedBshd {
                x: Arc::clone(&x_c.storage),
                cos: Arc::clone(&cos_c.storage),
                sin: Arc::clone(&sin_c.storage),
                y: Arc::clone(&y.storage),
                params,
            }
        };
        self.device.enqueue(queued)?;
        Ok(y)
    }

    /// Fused zero-transpose Interleaved Rotary Position Embedding operating directly on
    /// `[B, S, H, D]` layout (`cos/sin: [S, D/2]`), rotating consecutive pairs `(x[2k], x[2k+1])`
    /// in a single Metal/CUDA/CPU kernel (`backward = true` applies the exact inverse rotation).
    /// `F16`/`BF16` inputs are upcast to `F32` before dispatch; non-floating dtypes are rejected.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `self` is not 4D with even last dim or `cos/sin` shapes
    /// disagree, or [`TensorError::DType`] if any operand has a non-floating dtype.
    pub fn rope_interleaved_bshd(&self, cos: &Self, sin: &Self, backward: bool) -> Result<Self> {
        self.rope_bshd_impl(cos, sin, backward, false)
    }

    /// Fused zero-transpose Half-Split (NeoX) Rotary Position Embedding operating directly on
    /// `[B, S, H, D]` layout (`cos/sin: [S, D/2]`), rotating paired halves
    /// `(x[k], x[k + D/2])` in a single Metal/CUDA/CPU kernel (`backward = true` applies the
    /// exact inverse rotation with negated `sin`).
    /// `F16`/`BF16` inputs are upcast to `F32` before dispatch; non-floating dtypes are rejected.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `self` is not 4D with even last dim or `cos/sin` shapes
    /// disagree, or [`TensorError::DType`] if any operand has a non-floating dtype.
    pub fn rope_half_split_bshd(&self, cos: &Self, sin: &Self, backward: bool) -> Result<Self> {
        self.rope_bshd_impl(cos, sin, backward, true)
    }

    /// Fused channel-last Grouped 1D Convolution (`x: [B, T, D]`, `weight_dkg: [D, K, D/groups]`,
    /// `bias: [D]`) with optional fused Mish activation, executing in a single Metal/CUDA/CPU
    /// pass without materializing an `im2col` matrix.
    /// `F16`/`BF16` inputs are upcast to `F32` before dispatch; non-floating dtypes are rejected.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if tensor ranks or channel/group dimensions disagree, or
    /// [`TensorError::DType`] if any operand has a non-floating dtype.
    pub fn grouped_conv1d_btc(
        &self,
        weight_dkg: &Self,
        bias: &Self,
        groups: usize,
        pad: usize,
        act_mish: bool,
    ) -> Result<Self> {
        if self.rank() != 3 || weight_dkg.rank() != 3 || bias.rank() != 1 {
            return Err(TensorError::Shape(format!(
                "grouped_conv1d_btc expects x [B,T,D], weight [D,K,Dg], bias [D], got x={:?}, \
                 w={:?}, b={:?}",
                self.dims(),
                weight_dkg.dims(),
                bias.dims()
            )));
        }
        let (b, s, d) = (self.dims()[0], self.dims()[1], self.dims()[2]);
        let (wd, ks, gd) = (
            weight_dkg.dims()[0],
            weight_dkg.dims()[1],
            weight_dkg.dims()[2],
        );
        if groups == 0
            || !d.is_multiple_of(groups)
            || wd != d
            || gd != d / groups
            || bias.dims()[0] != d
        {
            return Err(TensorError::Shape(format!(
                "grouped_conv1d_btc invalid group/channel dims: d={d}, groups={groups}, w={:?}, \
                 b={:?}",
                weight_dkg.dims(),
                bias.dims()
            )));
        }
        let params = GroupedConv1dParams {
            batch: to_u32(b, "batch")?,
            seq: to_u32(s, "seq")?,
            dim: to_u32(d, "dim")?,
            groups: to_u32(groups, "groups")?,
            g_dim: to_u32(gd, "g_dim")?,
            kernel_size: to_u32(ks, "kernel_size")?,
            pad: to_u32(pad, "pad")?,
            act_mish: u32::from(act_mish),
        };
        let y = Self::alloc_uninit(&self.device, [b, s, d], DType::F32)?;
        if weight_dkg.dtype() == DType::BF16
            && gd == 64
            && self.device.prim_ops().has_grouped_conv1d_nax64_bf16()
        {
            let x_bf16 = match self.dtype() {
                DType::BF16 => self.contiguous()?,
                DType::F32 | DType::F16 => self.to_dtype(DType::BF16)?.contiguous()?,
                got => {
                    return Err(TensorError::DType {
                        expected: "F32, F16, or BF16",
                        got,
                    });
                }
            };
            let w_bf16 = weight_dkg.contiguous()?;
            let b_c = ensure_f32_contiguous(bias)?;
            self.device.enqueue(QueuedPrim::GroupedConv1dNax64Bf16 {
                x: Arc::clone(&x_bf16.storage),
                w: Arc::clone(&w_bf16.storage),
                bias: Arc::clone(&b_c.storage),
                y: Arc::clone(&y.storage),
                params,
            })?;
            return Ok(y);
        }
        let x_c = ensure_f32_contiguous(self)?;
        let w_c = ensure_f32_contiguous(weight_dkg)?;
        let b_c = ensure_f32_contiguous(bias)?;
        self.device.enqueue(QueuedPrim::GroupedConv1d {
            x: Arc::clone(&x_c.storage),
            w: Arc::clone(&w_c.storage),
            bias: Arc::clone(&b_c.storage),
            y: Arc::clone(&y.storage),
            params,
        })?;
        Ok(y)
    }
}

//! Vocos `ConvNeXt` block (depthwise `Conv1d(k=7)` → `LayerNorm` → pointwise MLP with GELU →
//! layer scale → residual), shared by the semantic codec and the bandwidth extender.

use std::sync::Arc;

use crate::{
    core::{
        error::Result,
        models::{CoreMetal, FilteredWeights},
    },
    metal_runtime::{
        BufferSlice, CommandBatch, MetalBuffer, ScratchArena,
        ops::{BinaryOp, UnaryAct},
    },
};

/// Depthwise convolution kernel size (`7`).
const KERNEL: usize = 7;
/// Depthwise convolution padding (`3`).
const PADDING: i32 = 3;
/// `LayerNorm` epsilon (`1e-6`).
const NORM_EPS: f32 = 1e-6;

/// One `ConvNeXt` block operating on `[B, T, dim]` (channels-last) activations on native Metal.
#[derive(Debug, Clone)]
pub(crate) struct ConvNeXtBlock {
    dim: usize,
    intermediate: usize,
    dwconv_weight: Arc<MetalBuffer>,
    dwconv_bias: Arc<MetalBuffer>,
    norm_weight: Arc<MetalBuffer>,
    norm_bias: Arc<MetalBuffer>,
    pwconv1_weight: Arc<MetalBuffer>,
    pwconv1_bias: Arc<MetalBuffer>,
    pwconv2_weight: Arc<MetalBuffer>,
    pwconv2_bias: Arc<MetalBuffer>,
    gamma: Arc<MetalBuffer>,
}

impl ConvNeXtBlock {
    /// Loads `{prefix}.{dwconv,norm,pwconv1,pwconv2,gamma}` with the depthwise weight already in
    /// `[dim, 7, 1]` layout.
    pub(crate) fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        dim: usize,
        intermediate: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        let tensor = |name: &str, shape: &[usize]| {
            weights.tensor_metal_shaped(&format!("{prefix}.{name}"), shape, rt)
        };
        Ok(Self {
            dim,
            intermediate,
            dwconv_weight: tensor("dwconv.weight", &[dim, KERNEL, 1])?,
            dwconv_bias: tensor("dwconv.bias", &[dim])?,
            norm_weight: tensor("norm.weight", &[dim])?,
            norm_bias: tensor("norm.bias", &[dim])?,
            pwconv1_weight: tensor("pwconv1.weight", &[intermediate, dim])?,
            pwconv1_bias: tensor("pwconv1.bias", &[intermediate])?,
            pwconv2_weight: tensor("pwconv2.weight", &[dim, intermediate])?,
            pwconv2_bias: tensor("pwconv2.bias", &[dim])?,
            gamma: tensor("gamma", &[dim])?,
        })
    }

    /// Encodes `ConvNeXtBlock(x)` into `batch` using temporary slices from `arena`, writing the
    /// residual output to `dst` (`[b, t, dim]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let h_a = arena.alloc_f32(rows * self.dim)?;
        let h_b = arena.alloc_f32(rows * self.dim)?;
        let h_mid = arena.alloc_f32(rows * self.intermediate)?;

        rt.audio.dw_conv1d_f32(
            batch,
            x,
            self.dwconv_weight.as_slice(),
            Some(self.dwconv_bias.as_slice()),
            h_a,
            b,
            t,
            t,
            self.dim,
            KERNEL,
            1,
            1,
            PADDING,
        );
        rt.ops.layernorm_f32(
            batch,
            h_a,
            Some(self.norm_weight.as_slice()),
            Some(self.norm_bias.as_slice()),
            h_b,
            rows,
            self.dim,
            NORM_EPS,
        );
        rt.ops.matmul_f32(
            batch,
            h_b,
            self.pwconv1_weight.as_slice(),
            Some(self.pwconv1_bias.as_slice()),
            h_mid,
            rows,
            self.dim,
            self.intermediate,
        );
        rt.ops.unary_act_f32(
            batch,
            h_mid,
            h_mid,
            rows * self.intermediate,
            UnaryAct::GeluExact,
        );
        rt.ops.matmul_f32(
            batch,
            h_mid,
            self.pwconv2_weight.as_slice(),
            Some(self.pwconv2_bias.as_slice()),
            h_a,
            rows,
            self.intermediate,
            self.dim,
        );
        rt.ops
            .broadcast_col_f32(batch, h_a, self.gamma.as_slice(), h_b, rows, self.dim, true);
        rt.ops
            .binary_f32(batch, x, h_b, dst, rows * self.dim, BinaryOp::Add, 1.0);
        arena.restore(mark);
        Ok(())
    }
}

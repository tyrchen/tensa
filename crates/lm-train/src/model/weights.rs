//! Frozen base linear weight precision modes, [`LinearWeight`], and [`CausalDecoderLayer`]
//! representations for dense Causal LMs (`clade:RES-233`, `clade:DES-557`).
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, QuantWeight};
use tensa_ops::SharedTrainOps;

use crate::error::{LmTrainError, Result};

/// Frozen base linear weight storage precision (`BF16`, `Q8`, `Q4`, or `DynamicQ4` QLoRA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BaseQuantMode {
    /// Native BF16 dense weights (supports in-place PEFT merge).
    #[default]
    Bf16,
    /// MLX affine 8-bit quantized frozen weights (`~1.9x` linear VRAM compression).
    Q8 {
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// MLX affine 4-bit quantized frozen weights (`~3.6x` linear VRAM compression).
    Q4 {
        /// Quantization group size (`32`, `64`, or `128`).
        group_size: u32,
    },
    /// Unsloth-style Dynamic 4-bit quantization (`clade:DES-557` §3): preserves high-sensitivity
    /// layers (Layer 0, Layer `N-1`, and all `down_proj` matrices) in BF16 while compressing all
    /// remaining projections to MLX-affine 4-bit (near-BF16 accuracy while saving ~60% of linear
    /// base-weight VRAM vs pure BF16).
    DynamicQ4 {
        /// Quantization group size (`32`, `64`, or `128`) for 4-bit projections.
        group_size: u32,
    },
}

/// Returns `true` when `(layer_idx, proj_name)` is a quantization-sensitive projection that
/// [`BaseQuantMode::DynamicQ4`] keeps in native BF16 to protect model accuracy.
#[must_use]
pub fn should_keep_bf16_for_dynamic_q4(
    layer_idx: usize,
    num_layers: usize,
    proj_name: &str,
) -> bool {
    layer_idx == 0
        || (num_layers > 0 && layer_idx.saturating_add(1) >= num_layers)
        || proj_name == "down_proj"
}

impl BaseQuantMode {
    /// Resolves the concrete storage precision for projection `proj_name` at `layer_idx`.
    #[must_use]
    pub fn resolve_for_layer(self, layer_idx: usize, num_layers: usize, proj_name: &str) -> Self {
        match self {
            Self::DynamicQ4 { group_size } => {
                if should_keep_bf16_for_dynamic_q4(layer_idx, num_layers, proj_name) {
                    Self::Bf16
                } else {
                    Self::Q4 { group_size }
                }
            }
            other => other,
        }
    }
}

/// One frozen linear projection weight stored either in dense BF16 or MLX affine Q4/Q8.
pub enum LinearWeight<B: Backend> {
    /// Dense row-major BF16 `[out_dim, in_dim]`.
    Bf16(B::Buffer),
    /// Fused zero-materialization MLX affine Q4/Q8 weight `[out_dim, in_dim]`.
    Quant(QuantWeight<B>),
}

impl<B: Backend> std::fmt::Debug for LinearWeight<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bf16(b) => write!(f, "LinearWeight::Bf16({} B)", b.len_bytes()),
            Self::Quant(q) => write!(
                f,
                "LinearWeight::Quant({}b g={} {}x{})",
                q.bits, q.group_size, q.out_dim, q.in_dim
            ),
        }
    }
}

impl<B: Backend> LinearWeight<B> {
    /// Returns whether this linear projection stores quantized (`Q4`/`Q8`) weights.
    #[must_use]
    pub const fn is_quant(&self) -> bool {
        matches!(self, Self::Quant(_))
    }

    /// GPU bytes occupied by this weight.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.len_bytes(),
            Self::Quant(q) => q.memory_bytes(),
        }
    }

    /// Returns the underlying BF16 buffer or an error when quantized.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if this weight is quantized.
    pub fn as_bf16(&self, name: &str) -> Result<&B::Buffer> {
        match self {
            Self::Bf16(b) => Ok(b),
            Self::Quant(_) => Err(LmTrainError::Config(format!(
                "weight `{name}` is quantized; load with BaseQuantMode::Bf16 for in-place merge"
            ))),
        }
    }

    /// Encodes forward linear projection `out[m, out_dim] = x[m, in_dim] @ W^T (+ optional bias)`.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<'a>(
        &self,
        ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        bias: Option<B::View<'a>>,
        dummy_bias: B::View<'a>,
        out: B::View<'_>,
        m: usize,
        out_dim: usize,
        in_dim: usize,
        is_cuda: bool,
    ) -> Result<()> {
        self.forward_with_scratch(
            ops, batch, x, bias, dummy_bias, out, None, m, out_dim, in_dim, is_cuda,
        )
    }

    /// Encodes forward projection `out[m, out_dim] = x[m, in_dim] @ W^T (+ bias)` with an
    /// optional reusable BF16 dequantization scratch buffer (`clade:DES-574`) so SM80+ CUDA
    /// Q4/Q8 QLoRA routes through streaming dequant -> `cuBLASLt` BF16 Tensor Cores for `m >= 128`.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_scratch<'a>(
        &self,
        ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        x: B::View<'_>,
        bias: Option<B::View<'a>>,
        dummy_bias: B::View<'a>,
        out: B::View<'_>,
        dequant_scratch: Option<B::View<'_>>,
        m: usize,
        out_dim: usize,
        in_dim: usize,
        is_cuda: bool,
    ) -> Result<()> {
        match self {
            Self::Bf16(w) => {
                ops.bf16_gemm_nt(
                    batch,
                    x,
                    w.view(),
                    bias,
                    dummy_bias,
                    out,
                    m,
                    out_dim,
                    in_dim,
                    is_cuda,
                )?;
            }
            Self::Quant(qw) => {
                let bias_fused = ops.qmm_nt_bf16_with_scratch(
                    batch,
                    x,
                    qw.as_view(),
                    bias.map(B::reborrow),
                    B::reborrow(out),
                    dequant_scratch,
                    m,
                    1.0,
                    0.0,
                )?;
                if !bias_fused && let Some(b) = bias {
                    batch.barrier()?;
                    ops.bias_add_rows_bf16(batch, out, b, m, out_dim)?;
                }
            }
        }
        Ok(())
    }

    /// Encodes backward input gradient `dx[m, in_dim] = beta * dx + dy[m, out_dim] @ W`.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_dx(
        &self,
        ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        dy: B::View<'_>,
        dx: B::View<'_>,
        m: usize,
        out_dim: usize,
        in_dim: usize,
        beta: f32,
    ) -> Result<()> {
        self.backward_dx_with_scratch(ops, batch, dy, dx, None, m, out_dim, in_dim, beta)
    }

    /// Encodes backward input gradient `dx[m, in_dim] = beta * dx + dy[m, out_dim] @ W` with an
    /// optional reusable BF16 dequantization scratch buffer (`clade:DES-574`).
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_dx_with_scratch(
        &self,
        ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        dy: B::View<'_>,
        dx: B::View<'_>,
        dequant_scratch: Option<B::View<'_>>,
        m: usize,
        out_dim: usize,
        in_dim: usize,
        beta: f32,
    ) -> Result<()> {
        match self {
            Self::Bf16(w) => {
                ops.bf16_gemm_nn(
                    batch,
                    dy,
                    w.view(),
                    dx,
                    m,
                    out_dim,
                    in_dim,
                    1.0,
                    beta,
                    false,
                )?;
            }
            Self::Quant(qw) => {
                ops.qmm_nn_bf16_with_scratch(
                    batch,
                    dy,
                    qw.as_view(),
                    dx,
                    dequant_scratch,
                    m,
                    1.0,
                    beta,
                )?;
            }
        }
        Ok(())
    }
}

/// Weights for one dense transformer decoder layer (`qwen2` / `qwen3` / `llama` / `mistral`).
pub struct CausalDecoderLayer<B: Backend> {
    /// Pre-attention RMSNorm weight `[D]`.
    pub input_layernorm: B::Buffer,
    /// Query projection `[q_dim, D]`.
    pub q_proj: LinearWeight<B>,
    /// Optional query bias `[q_dim]` (Qwen2/2.5).
    pub q_bias: Option<B::Buffer>,
    /// Optional per-head Q RMSNorm `[head_dim]` (Qwen3).
    pub q_norm: Option<B::Buffer>,
    /// Key projection `[kv_dim, D]`.
    pub k_proj: LinearWeight<B>,
    /// Optional key bias `[kv_dim]` (Qwen2/2.5).
    pub k_bias: Option<B::Buffer>,
    /// Optional per-head K RMSNorm `[head_dim]` (Qwen3).
    pub k_norm: Option<B::Buffer>,
    /// Value projection `[kv_dim, D]`.
    pub v_proj: LinearWeight<B>,
    /// Optional value bias `[kv_dim]` (Qwen2/2.5).
    pub v_bias: Option<B::Buffer>,
    /// Attention output projection `[D, q_dim]`.
    pub o_proj: LinearWeight<B>,
    /// Optional post-attention RMSNorm `[D]` applied to `o_proj` output before residual add
    /// (Gemma 2 / Gemma 3 4-norm topology).
    pub post_attention_subnorm: Option<B::Buffer>,
    /// Pre-MLP RMSNorm weight `[D]` (`post_attention_layernorm` in Llama/Qwen/Mistral/Gemma1,
    /// `pre_feedforward_layernorm` in Gemma 2/3).
    pub post_attention_layernorm: B::Buffer,
    /// MLP gate projection `[inter, D]`.
    pub gate_proj: LinearWeight<B>,
    /// MLP up projection `[inter, D]`.
    pub up_proj: LinearWeight<B>,
    /// MLP down projection `[D, inter]`.
    pub down_proj: LinearWeight<B>,
    /// Optional post-feedforward RMSNorm `[D]` applied to `down_proj` output before residual add
    /// (Gemma 2 / Gemma 3 4-norm topology).
    pub post_feedforward_layernorm: Option<B::Buffer>,
}

impl<B: Backend> std::fmt::Debug for CausalDecoderLayer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalDecoderLayer")
            .field("q_proj", &self.q_proj)
            .field("has_qkv_bias", &self.q_bias.is_some())
            .field("has_qk_norm", &self.q_norm.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalDecoderLayer<B> {
    /// Total GPU memory in bytes for this layer.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.input_layernorm.len_bytes()
            + self.q_proj.memory_bytes()
            + self.q_bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.q_norm.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.k_proj.memory_bytes()
            + self.k_bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.k_norm.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.v_proj.memory_bytes()
            + self.v_bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.o_proj.memory_bytes()
            + self
                .post_attention_subnorm
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
            + self.post_attention_layernorm.len_bytes()
            + self.gate_proj.memory_bytes()
            + self.up_proj.memory_bytes()
            + self.down_proj.memory_bytes()
            + self
                .post_feedforward_layernorm
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
    }

    /// Linear projection weight memory in bytes for this layer.
    #[must_use]
    pub fn linear_memory_bytes(&self) -> usize {
        self.q_proj.memory_bytes()
            + self.k_proj.memory_bytes()
            + self.v_proj.memory_bytes()
            + self.o_proj.memory_bytes()
            + self.gate_proj.memory_bytes()
            + self.up_proj.memory_bytes()
            + self.down_proj.memory_bytes()
    }

    /// Returns whether any projection in this decoder layer uses quantized (`Q4`/`Q8`) weights.
    #[must_use]
    pub const fn has_quant_weights(&self) -> bool {
        self.q_proj.is_quant()
            || self.k_proj.is_quant()
            || self.v_proj.is_quant()
            || self.o_proj.is_quant()
            || self.gate_proj.is_quant()
            || self.up_proj.is_quant()
            || self.down_proj.is_quant()
    }
}

//! Dense Causal LM model loader (`qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`,
//! `gemma3`) with BF16 / Q8 / Q4 frozen base weights and zero-overhead offline PEFT adapter fusion
//! (`clade:RES-233`, Stage A).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors};
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceKind, QuantWeight};
use tensa_ops::{SharedTrainOps, TrainBackend};
use tokenizers::Tokenizer;

use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
    template::ChatTemplate,
};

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

/// GPU-resident frozen base dense Causal LM shared across training, reference scoring, and
/// autoregressive rollout generation with zero weight duplication.
pub struct CausalLmModel<B: Backend> {
    /// Shared GPU backend context.
    pub dev: Arc<B>,
    /// Pre-compiled backend-neutral `tensa-ops` forward/backward/optimizer kernels.
    pub ops: SharedTrainOps<B>,
    /// Whether `dev` is NVIDIA CUDA (`true`) or Apple Metal (`false`).
    pub is_cuda: bool,
    /// Small 4-byte dummy buffer passed as bias when a linear projection has no bias.
    pub dummy_bias: B::Buffer,
    /// Validated HuggingFace model architecture configuration.
    pub config: CausalLmConfig,
    /// Loaded HuggingFace tokenizer (`tokenizer.json`).
    pub tokenizer: Tokenizer,
    /// Native Jinja chat template loaded from `chat_template.jinja` or `tokenizer_config.json`
    /// (falls back to ChatML when absent).
    pub chat_template: ChatTemplate,
    /// Local HuggingFace checkpoint directory this model was loaded from (persisted in PEFT
    /// `adapter_config.json` / `manifest.json` so `tensa chat --adapter <dir>` auto-resolves).
    pub source_dir: Option<std::path::PathBuf>,
    /// Token embedding table `[vocab_size, hidden_size]` in BF16.
    pub embed_tokens: B::Buffer,
    /// Decoder layers `0..num_hidden_layers`.
    pub layers: Vec<CausalDecoderLayer<B>>,
    /// Final RMSNorm weight `[hidden_size]` in BF16.
    pub final_norm: B::Buffer,
    /// Untied `lm_head.weight` `[vocab_size, hidden_size]` in BF16 (`None` when tied to
    /// `embed_tokens`).
    pub lm_head: Option<B::Buffer>,
}

impl<B: Backend> std::fmt::Debug for CausalLmModel<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalLmModel")
            .field("family", &self.config.family)
            .field("layers", &self.layers.len())
            .field("hidden_size", &self.config.hidden_size)
            .field("vocab_size", &self.config.vocab_size)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalLmModel<B> {
    /// Returns the LM-head BF16 weight buffer (`lm_head` or tied `embed_tokens`).
    #[must_use]
    pub fn lm_head_weight(&self) -> &B::Buffer {
        self.lm_head.as_ref().unwrap_or(&self.embed_tokens)
    }

    /// Model architecture configuration.
    #[must_use]
    pub const fn config(&self) -> &CausalLmConfig {
        &self.config
    }

    /// Tokenizer associated with this checkpoint.
    #[must_use]
    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Native chat template associated with this checkpoint.
    #[must_use]
    pub const fn chat_template(&self) -> &ChatTemplate {
        &self.chat_template
    }

    /// Local checkpoint directory this model was loaded from, if available.
    #[must_use]
    pub fn source_dir(&self) -> Option<&Path> {
        self.source_dir.as_deref()
    }

    /// Returns this model with an optional default system prompt attached to its [`ChatTemplate`].
    #[must_use]
    pub fn with_system_prompt(mut self, system: Option<&str>) -> Self {
        self.chat_template = self.chat_template.with_system_prompt(system);
        self
    }

    /// Total GPU weight memory in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let layer_bytes: usize = self
            .layers
            .iter()
            .map(CausalDecoderLayer::memory_bytes)
            .sum();
        self.embed_tokens.len_bytes()
            + layer_bytes
            + self.final_norm.len_bytes()
            + self.lm_head.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }

    /// GPU memory occupied by transformer linear projection weights (`q/k/v/o/gate_up/down`).
    #[must_use]
    pub fn linear_memory_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(CausalDecoderLayer::linear_memory_bytes)
            .sum()
    }
}

/// Multi-shard safetensors reader supporting both single `model.safetensors` and HuggingFace
/// `model.safetensors.index.json` checkpoints (`clade:RFC-159`).
struct ShardedSafeTensors {
    shard_bytes: Vec<Vec<u8>>,
    weight_map: HashMap<String, usize>,
}

impl ShardedSafeTensors {
    #[allow(clippy::disallowed_methods)]
    fn open(model_dir: &Path) -> Result<Self> {
        let root =
            tensa_core::CheckpointRoot::open(model_dir).map_err(|e| LmTrainError::Weight {
                name: model_dir.display().to_string(),
                reason: e.to_string(),
            })?;
        let single_name = tensa_core::FileName::parse(tensa_core::ShardIndex::SINGLE_FILE_NAME)
            .map_err(|e| LmTrainError::Weight {
                name: tensa_core::ShardIndex::SINGLE_FILE_NAME.to_owned(),
                reason: e.to_string(),
            })?;
        if let Some(single) =
            root.resolve_optional_file(&single_name)
                .map_err(|e| LmTrainError::Weight {
                    name: tensa_core::ShardIndex::SINGLE_FILE_NAME.to_owned(),
                    reason: e.to_string(),
                })?
            && single.is_file()
        {
            let bytes = std::fs::read(&single)?;
            let st = SafeTensors::deserialize(&bytes).map_err(|e| LmTrainError::Weight {
                name: "model.safetensors".to_owned(),
                reason: e.to_string(),
            })?;
            let mut weight_map = HashMap::new();
            for name in st.names() {
                weight_map.insert((*name).to_owned(), 0);
            }
            return Ok(Self {
                shard_bytes: vec![bytes],
                weight_map,
            });
        }
        let Some(idx) =
            tensa_core::ShardIndex::load_in(&root).map_err(|e| LmTrainError::Weight {
                name: tensa_core::ShardIndex::INDEX_FILE_NAME.to_owned(),
                reason: e.to_string(),
            })?
        else {
            return Err(LmTrainError::Weight {
                name: model_dir.display().to_string(),
                reason: "neither `model.safetensors` nor `model.safetensors.index.json` found"
                    .to_owned(),
            });
        };
        let mut shard_id_by_file: BTreeMap<tensa_core::FileName, usize> = BTreeMap::new();
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        let mut weight_map = HashMap::with_capacity(idx.weight_map.len());
        for (tensor_name, filename) in idx.weight_map {
            let sid = if let Some(&existing) = shard_id_by_file.get(&filename) {
                existing
            } else {
                let resolved = root
                    .resolve_file(&filename)
                    .map_err(|e| LmTrainError::Weight {
                        name: filename.as_str().to_owned(),
                        reason: e.to_string(),
                    })?;
                let next = shard_paths.len();
                shard_id_by_file.insert(filename, next);
                shard_paths.push(resolved);
                next
            };
            weight_map.insert(tensor_name, sid);
        }
        let mut shard_bytes = Vec::with_capacity(shard_paths.len());
        for p in &shard_paths {
            shard_bytes.push(std::fs::read(p)?);
        }
        Ok(Self {
            shard_bytes,
            weight_map,
        })
    }

    fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    fn load_bf16_bytes(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<u8>> {
        let Some(&sid) = self.weight_map.get(name) else {
            return Err(LmTrainError::Weight {
                name: name.to_owned(),
                reason: "tensor missing from checkpoint".to_owned(),
            });
        };
        let bytes = self
            .shard_bytes
            .get(sid)
            .ok_or_else(|| LmTrainError::Weight {
                name: name.to_owned(),
                reason: format!("invalid shard index {sid}"),
            })?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| LmTrainError::Weight {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        decode_bf16_bytes(&st, name, expected_shape)
    }

    /// Returns `true` when `prefix` is stored in pre-quantized MLX affine format
    /// (`{prefix}.weight` + `{prefix}.scales` + `{prefix}.biases`).
    fn is_mlx_quantized(&self, prefix: &str) -> bool {
        self.contains(&format!("{prefix}.weight"))
            && self.contains(&format!("{prefix}.scales"))
            && self.contains(&format!("{prefix}.biases"))
    }

    fn load_raw_tensor(&self, name: &str) -> Result<(StDtype, Vec<usize>, Vec<u8>)> {
        let Some(&sid) = self.weight_map.get(name) else {
            return Err(LmTrainError::Weight {
                name: name.to_owned(),
                reason: "tensor missing from checkpoint".to_owned(),
            });
        };
        let bytes = self
            .shard_bytes
            .get(sid)
            .ok_or_else(|| LmTrainError::Weight {
                name: name.to_owned(),
                reason: format!("invalid shard index {sid}"),
            })?;
        let st = SafeTensors::deserialize(bytes).map_err(|e| LmTrainError::Weight {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        let t = st.tensor(name).map_err(|e| LmTrainError::Weight {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        Ok((t.dtype(), t.shape().to_vec(), t.data().to_vec()))
    }

    /// Directly uploads a pre-quantized MLX affine 4-bit or 8-bit linear projection onto the GPU
    /// with zero dequantization or re-quantization overhead.
    fn load_mlx_quant_linear<B: Backend>(
        &self,
        dev: &B,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<LinearWeight<B>> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");

        let (w_dtype, w_shape, w_bytes) = self.load_raw_tensor(&w_name)?;
        if w_dtype != StDtype::U32 || w_shape.len() != 2 || w_shape[0] != out_dim {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!(
                    "expected U32 [{out_dim}, packed] MLX weight, got {w_dtype:?} {w_shape:?}"
                ),
            });
        }
        let packed_cols = w_shape[1];
        let total_bits = packed_cols * 32;
        if packed_cols == 0 || !total_bits.is_multiple_of(in_dim) {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!(
                    "packed columns {packed_cols} do not divide logical in_dim {in_dim}"
                ),
            });
        }
        let bits = u32::try_from(total_bits / in_dim).unwrap_or(0);
        if !matches!(bits, 4 | 8) {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!("unsupported MLX quantization bit-width {bits}; expected 4 or 8"),
            });
        }

        let (s_dtype, s_shape, _) = self.load_raw_tensor(&s_name)?;
        if s_shape.len() != 2 || s_shape[0] != out_dim || s_shape[1] == 0 {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!(
                    "expected [{out_dim}, n_groups] MLX scales, got {s_dtype:?} {s_shape:?}"
                ),
            });
        }
        let n_groups = s_shape[1];
        if !in_dim.is_multiple_of(n_groups) {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!("n_groups {n_groups} does not divide in_dim {in_dim}"),
            });
        }
        let group_size = u32::try_from(in_dim / n_groups).unwrap_or(0);
        if !matches!(group_size, 32 | 64 | 128) {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!("unsupported MLX group_size {group_size}; expected 32, 64, or 128"),
            });
        }

        let scales_bf16 = self.load_bf16_bytes(&s_name, &[out_dim, n_groups])?;
        let biases_bf16 = self.load_bf16_bytes(&b_name, &[out_dim, n_groups])?;

        let w_u32: Vec<u32> = w_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        let w_q = dev.device_buffer_from_slice(&w_u32)?;
        let scales = upload_bf16_bytes(dev, &scales_bf16)?;
        let biases = upload_bf16_bytes(dev, &biases_bf16)?;

        Ok(LinearWeight::Quant(QuantWeight {
            w_q,
            scales,
            biases,
            out_dim: u32::try_from(out_dim).unwrap_or(u32::MAX),
            in_dim: u32::try_from(in_dim).unwrap_or(u32::MAX),
            bits,
            group_size,
        }))
    }

    /// Loads either a dense BF16/F16/F32 matrix or dequantizes a pre-quantized MLX 4-bit/8-bit
    /// embedding / LM-head matrix into BF16 bytes `[out_dim, in_dim]`.
    fn load_bf16_or_dequant_mlx(
        &self,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<u8>> {
        if !self.is_mlx_quantized(prefix) {
            return self.load_bf16_bytes(&format!("{prefix}.weight"), &[out_dim, in_dim]);
        }
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scales");
        let b_name = format!("{prefix}.biases");
        let (w_dtype, w_shape, w_bytes) = self.load_raw_tensor(&w_name)?;
        if w_dtype != StDtype::U32 || w_shape.len() != 2 || w_shape[0] != out_dim {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!("invalid MLX quantized table shape {w_dtype:?} {w_shape:?}"),
            });
        }
        let packed_cols = w_shape[1];
        let bits = (packed_cols * 32) / in_dim.max(1);
        if !matches!(bits, 4 | 8) || packed_cols * 32 != in_dim * bits {
            return Err(LmTrainError::Weight {
                name: w_name,
                reason: format!("unsupported MLX table bits={bits}"),
            });
        }
        let (_, s_shape, _) = self.load_raw_tensor(&s_name)?;
        if s_shape.len() != 2 || s_shape[0] != out_dim || s_shape[1] == 0 {
            return Err(LmTrainError::Weight {
                name: s_name,
                reason: format!("invalid MLX scales shape {s_shape:?}"),
            });
        }
        let n_groups = s_shape[1];
        let group_size = in_dim / n_groups;
        let scales_bytes = self.load_bf16_bytes(&s_name, &[out_dim, n_groups])?;
        let biases_bytes = self.load_bf16_bytes(&b_name, &[out_dim, n_groups])?;

        let scales: Vec<f32> = scales_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        let biases: Vec<f32> = biases_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        let words: Vec<u32> = w_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();

        let vals_per_word = 32 / bits;
        let mask = (1_u32 << bits) - 1;
        let mut out = Vec::with_capacity(out_dim * in_dim * 2);
        #[allow(clippy::cast_precision_loss)]
        for r in 0..out_dim {
            let row_words = &words[r * packed_cols..(r + 1) * packed_cols];
            let row_scales = &scales[r * n_groups..(r + 1) * n_groups];
            let row_biases = &biases[r * n_groups..(r + 1) * n_groups];
            for c in 0..in_dim {
                let w = row_words[c / vals_per_word];
                let shift = (c % vals_per_word) * bits;
                let q = ((w >> shift) & mask) as f32;
                let g = c / group_size;
                let v = q * row_scales[g] + row_biases[g];
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Loads one transformer linear projection: directly uploads pre-quantized MLX 4-bit/8-bit
    /// triples when present, otherwise loads BF16/F16/F32 and applies `quant_mode`.
    fn load_linear<B: Backend>(
        &self,
        dev: &B,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        quant_mode: BaseQuantMode,
    ) -> Result<LinearWeight<B>> {
        if self.is_mlx_quantized(prefix) {
            self.load_mlx_quant_linear(dev, prefix, out_dim, in_dim)
        } else {
            let bytes = self.load_bf16_bytes(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
            upload_linear(dev, &bytes, out_dim, in_dim, quant_mode)
        }
    }
}

pub(crate) fn decode_bf16_bytes(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u8>> {
    let view = st.tensor(name).map_err(|e| LmTrainError::Weight {
        name: name.to_owned(),
        reason: e.to_string(),
    })?;
    if view.shape() != expected_shape {
        return Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("expected shape {expected_shape:?}, got {:?}", view.shape()),
        });
    }
    match view.dtype() {
        StDtype::BF16 => Ok(view.data().to_vec()),
        StDtype::F16 => {
            let mut out = Vec::with_capacity(view.data().len());
            for &b in view.data().as_chunks::<2>().0 {
                let v = half::f16::from_le_bytes(b).to_f32();
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F32 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for &b in view.data().as_chunks::<4>().0 {
                let v = f32::from_le_bytes(b);
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported tensor dtype {other:?}"),
        }),
    }
}

fn upload_bf16_bytes<B: Backend>(dev: &B, bytes: &[u8]) -> Result<B::Buffer> {
    let vals: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_le_bytes(b))
        .collect();
    Ok(dev.device_buffer_from_slice(&vals)?)
}

fn upload_bf16_scaled<B: Backend>(dev: &B, bytes: &[u8], scale: f32) -> Result<B::Buffer> {
    let vals: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_f32(bf16::from_le_bytes(b).to_f32() * scale))
        .collect();
    Ok(dev.device_buffer_from_slice(&vals)?)
}

fn upload_norm_bf16<B: Backend>(dev: &B, bytes: &[u8], unit_offset: bool) -> Result<B::Buffer> {
    if !unit_offset {
        return upload_bf16_bytes(dev, bytes);
    }
    let vals: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_f32(bf16::from_le_bytes(b).to_f32() + 1.0))
        .collect();
    Ok(dev.device_buffer_from_slice(&vals)?)
}

fn upload_linear<B: Backend>(
    dev: &B,
    bf16_bytes: &[u8],
    out_dim: usize,
    in_dim: usize,
    quant_mode: BaseQuantMode,
) -> Result<LinearWeight<B>> {
    match quant_mode {
        BaseQuantMode::Bf16 => Ok(LinearWeight::Bf16(upload_bf16_bytes(dev, bf16_bytes)?)),
        BaseQuantMode::Q8 { group_size }
        | BaseQuantMode::Q4 { group_size }
        | BaseQuantMode::DynamicQ4 { group_size } => {
            let bits = if matches!(
                quant_mode,
                BaseQuantMode::Q4 { .. } | BaseQuantMode::DynamicQ4 { .. }
            ) {
                4
            } else {
                8
            };
            if in_dim.is_multiple_of(group_size as usize) {
                Ok(LinearWeight::Quant(QuantWeight::from_bf16_bytes(
                    dev, bf16_bytes, out_dim, in_dim, bits, group_size,
                )?))
            } else {
                Ok(LinearWeight::Bf16(upload_bf16_bytes(dev, bf16_bytes)?))
            }
        }
    }
}

impl<B: TrainBackend> CausalLmModel<B> {
    /// Loads a HuggingFace dense Causal LM checkpoint (`qwen2` / `qwen3` / `llama` / `mistral`)
    /// from `model_dir` in BF16 or fused Q4/Q8 QLoRA precision.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing/invalid config, tokenizer, or safetensors weights.
    pub fn load_with_quant(
        dev: Arc<B>,
        model_dir: &Path,
        quant_mode: BaseQuantMode,
    ) -> Result<Self> {
        let config = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
        let base_est = crate::plan::estimate_training_plan(
            &config,
            &crate::plan::TrainPlanRequest {
                mode: crate::plan::TrainPlanMode::Sft,
                quant: quant_mode,
                rank: 0,
                targets: Vec::new(),
                layer_range: None,
                optim_8bit: false,
                num_examples: 1,
                epochs: 1,
                batch_size: 1,
                micro_batch: 1,
                max_seq_len: 128,
                group_size: 1,
                cartridge_slots: 0,
                router_layers: 0,
                local_vram_budget_bytes: 0,
            },
        )
        .map_or(0, |p| p.base_model_bytes as u64);
        let _load_reservation = tensa_core::SafetensorsRepo::preflight_bytes(
            dev.as_ref(),
            base_est,
            "lm-train::CausalLmModel::load_with_quant",
        )?;
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer =
            Tokenizer::from_file(&tok_path).map_err(|e| LmTrainError::Tokenizer(e.to_string()))?;
        let chat_template = ChatTemplate::load_from_dir(model_dir);
        let ops = dev.load_train_ops()?;
        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        let dummy_bias = dev.device_buffer_from_slice(&[bf16::ZERO; 4])?;

        let st = ShardedSafeTensors::open(model_dir)?;
        let d = config.hidden_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();
        let hd = config.head_dim;
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;
        let unit_offset = config.rmsnorm_unit_offset();
        let embed_scale = config.embed_scale();

        let model_prefix = if st.contains("language_model.model.embed_tokens.weight")
            || st.is_mlx_quantized("language_model.model.embed_tokens")
        {
            "language_model.model"
        } else {
            "model"
        };
        let lm_head_prefix = if model_prefix == "language_model.model"
            && (st.contains("language_model.lm_head.weight")
                || st.is_mlx_quantized("language_model.lm_head"))
        {
            "language_model.lm_head"
        } else {
            "lm_head"
        };

        let embed_bytes =
            st.load_bf16_or_dequant_mlx(&format!("{model_prefix}.embed_tokens"), vocab, d)?;
        let embed_tokens = if (embed_scale - 1.0).abs() > f32::EPSILON {
            upload_bf16_scaled(dev.as_ref(), &embed_bytes, embed_scale)?
        } else {
            upload_bf16_bytes(dev.as_ref(), &embed_bytes)?
        };
        let norm_bytes = st.load_bf16_bytes(&format!("{model_prefix}.norm.weight"), &[d])?;
        let final_norm = upload_norm_bf16(dev.as_ref(), &norm_bytes, unit_offset)?;

        let lm_head = if !config.tie_word_embeddings
            && (st.contains(&format!("{lm_head_prefix}.weight"))
                || st.is_mlx_quantized(lm_head_prefix))
        {
            let lh_bytes = st.load_bf16_or_dequant_mlx(lm_head_prefix, vocab, d)?;
            Some(upload_bf16_bytes(dev.as_ref(), &lh_bytes)?)
        } else if (embed_scale - 1.0).abs() > f32::EPSILON {
            // Keep unscaled tied weights for `lm_head` while `embed_tokens` stays pre-scaled by
            // `sqrt(hidden_size)` for Gemma families.
            Some(upload_bf16_bytes(dev.as_ref(), &embed_bytes)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let n_layers = config.num_hidden_layers;
        for l in 0..n_layers {
            let p = format!("{model_prefix}.layers.{l}");
            let input_layernorm = upload_norm_bf16(
                dev.as_ref(),
                &st.load_bf16_bytes(&format!("{p}.input_layernorm.weight"), &[d])?,
                unit_offset,
            )?;
            let q_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.q_proj"),
                q_dim,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "q_proj"),
            )?;
            let k_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "k_proj"),
            )?;
            let v_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "v_proj"),
            )?;
            let o_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.self_attn.o_proj"),
                d,
                q_dim,
                quant_mode.resolve_for_layer(l, n_layers, "o_proj"),
            )?;

            let q_bias_name = format!("{p}.self_attn.q_proj.bias");
            let q_bias = if st.contains(&q_bias_name) {
                Some(upload_bf16_bytes(
                    dev.as_ref(),
                    &st.load_bf16_bytes(&q_bias_name, &[q_dim])?,
                )?)
            } else {
                None
            };
            let k_bias_name = format!("{p}.self_attn.k_proj.bias");
            let k_bias = if st.contains(&k_bias_name) {
                Some(upload_bf16_bytes(
                    dev.as_ref(),
                    &st.load_bf16_bytes(&k_bias_name, &[kv_dim])?,
                )?)
            } else {
                None
            };
            let v_bias_name = format!("{p}.self_attn.v_proj.bias");
            let v_bias = if st.contains(&v_bias_name) {
                Some(upload_bf16_bytes(
                    dev.as_ref(),
                    &st.load_bf16_bytes(&v_bias_name, &[kv_dim])?,
                )?)
            } else {
                None
            };

            let q_norm_candidates = [
                format!("{p}.self_attn.q_norm.weight"),
                format!("{p}.self_attn.query_layernorm.weight"),
            ];
            let q_norm = if let Some(name) = q_norm_candidates.iter().find(|n| st.contains(n)) {
                Some(upload_norm_bf16(
                    dev.as_ref(),
                    &st.load_bf16_bytes(name, &[hd])?,
                    unit_offset,
                )?)
            } else {
                None
            };
            let k_norm_candidates = [
                format!("{p}.self_attn.k_norm.weight"),
                format!("{p}.self_attn.key_layernorm.weight"),
            ];
            let k_norm = if let Some(name) = k_norm_candidates.iter().find(|n| st.contains(n)) {
                Some(upload_norm_bf16(
                    dev.as_ref(),
                    &st.load_bf16_bytes(name, &[hd])?,
                    unit_offset,
                )?)
            } else {
                None
            };

            let pre_ffn_name = format!("{p}.pre_feedforward_layernorm.weight");
            let post_ffn_name = format!("{p}.post_feedforward_layernorm.weight");
            let post_attn_name = format!("{p}.post_attention_layernorm.weight");
            let (post_attention_subnorm, post_attention_layernorm, post_feedforward_layernorm) =
                if st.contains(&pre_ffn_name) {
                    let sub = Some(upload_norm_bf16(
                        dev.as_ref(),
                        &st.load_bf16_bytes(&post_attn_name, &[d])?,
                        unit_offset,
                    )?);
                    let pre_ffn = upload_norm_bf16(
                        dev.as_ref(),
                        &st.load_bf16_bytes(&pre_ffn_name, &[d])?,
                        unit_offset,
                    )?;
                    let post_ffn = if st.contains(&post_ffn_name) {
                        Some(upload_norm_bf16(
                            dev.as_ref(),
                            &st.load_bf16_bytes(&post_ffn_name, &[d])?,
                            unit_offset,
                        )?)
                    } else {
                        None
                    };
                    (sub, pre_ffn, post_ffn)
                } else {
                    let pre_ffn = upload_norm_bf16(
                        dev.as_ref(),
                        &st.load_bf16_bytes(&post_attn_name, &[d])?,
                        unit_offset,
                    )?;
                    (None, pre_ffn, None)
                };

            let gate_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.mlp.gate_proj"),
                inter,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "gate_proj"),
            )?;
            let up_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.mlp.up_proj"),
                inter,
                d,
                quant_mode.resolve_for_layer(l, n_layers, "up_proj"),
            )?;
            let down_proj = st.load_linear(
                dev.as_ref(),
                &format!("{p}.mlp.down_proj"),
                d,
                inter,
                quant_mode.resolve_for_layer(l, n_layers, "down_proj"),
            )?;

            layers.push(CausalDecoderLayer {
                input_layernorm,
                q_proj,
                q_bias,
                q_norm,
                k_proj,
                k_bias,
                k_norm,
                v_proj,
                v_bias,
                o_proj,
                post_attention_subnorm,
                post_attention_layernorm,
                gate_proj,
                up_proj,
                down_proj,
                post_feedforward_layernorm,
            });
        }

        Ok(Self {
            dev,
            ops,
            is_cuda,
            dummy_bias,
            config,
            tokenizer,
            chat_template,
            source_dir: Some(model_dir.to_path_buf()),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Loads a BF16 dense Causal LM checkpoint from `model_dir`.
    ///
    /// # Errors
    ///
    /// Propagates model loading errors.
    pub fn load(dev: Arc<B>, model_dir: &Path) -> Result<Self> {
        Self::load_with_quant(dev, model_dir, BaseQuantMode::Bf16)
    }

    /// Fuses a standard HuggingFace PEFT LoRA adapter (`adapter_config.json` +
    /// `adapter_model.safetensors`, optional BLAKE3 check via `manifest.json`) in-place into this
    /// BF16 base model in ONE GPU command batch (0% inference overhead).
    ///
    /// Returns the number of fused `(lora_A, lora_B)` projection pairs.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid adapter files, checksum mismatch, shape mismatch, or
    /// quantized base weights.
    #[allow(clippy::disallowed_methods, clippy::too_many_lines)]
    pub fn apply_peft_adapter(&self, adapter_dir: &Path) -> Result<usize> {
        let cfg_text = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
        let cfg_val: serde_json::Value = serde_json::from_str(&cfg_text)?;
        let rank_u64 = cfg_val
            .get("r")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                LmTrainError::Config("adapter_config.json missing positive integer `r`".to_owned())
            })?;
        let rank = usize::try_from(rank_u64).map_err(|_| {
            LmTrainError::Config(format!("adapter_config.json rank overflow: {rank_u64}"))
        })?;
        if rank == 0 || rank > 4096 {
            return Err(LmTrainError::Config(format!(
                "adapter_config.json rank must be in 1..=4096, got {rank}"
            )));
        }
        #[allow(clippy::cast_possible_truncation)]
        let alpha = cfg_val
            .get("lora_alpha")
            .and_then(serde_json::Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| {
                LmTrainError::Config("adapter_config.json missing numeric `lora_alpha`".to_owned())
            })?;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "adapter_config.json `lora_alpha` must be finite and > 0, got {alpha}"
            )));
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = alpha / (rank as f32);

        let st_bytes = std::fs::read(adapter_dir.join("adapter_model.safetensors"))?;
        let manifest_path = adapter_dir.join("manifest.json");
        if manifest_path.is_file() {
            let m_text = std::fs::read_to_string(&manifest_path)?;
            let m_val: serde_json::Value = serde_json::from_str(&m_text)?;
            if let Some(expected) = m_val.get("adapter_blake3").and_then(|v| v.as_str()) {
                let actual = blake3::hash(&st_bytes).to_hex().to_string();
                if actual != expected {
                    return Err(LmTrainError::Weight {
                        name: "adapter_model.safetensors".to_owned(),
                        reason: format!(
                            "BLAKE3 checksum mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "adapter_model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;

        struct MergeItem<'a, B: Backend> {
            dst: &'a B::Buffer,
            byte_offset: usize,
            byte_len: usize,
            out_dim: usize,
            in_dim: usize,
            a_buf: B::Buffer,
            b_buf: B::Buffer,
        }

        fn find_pair(st: &SafeTensors<'_>, layer: usize, sub: &str) -> Option<(String, String)> {
            let prefixes = [
                format!("base_model.model.language_model.model.layers.{layer}.{sub}"),
                format!("language_model.model.layers.{layer}.{sub}"),
                format!("base_model.model.model.layers.{layer}.{sub}"),
                format!("model.layers.{layer}.{sub}"),
                format!("layers.{layer}.{sub}"),
            ];
            for p in prefixes {
                let a = format!("{p}.lora_A.weight");
                let b = format!("{p}.lora_B.weight");
                if st.tensor(&a).is_ok() && st.tensor(&b).is_ok() {
                    return Some((a, b));
                }
            }
            None
        }

        #[allow(clippy::too_many_arguments)]
        fn enqueue<'a, B: Backend>(
            items: &mut Vec<MergeItem<'a, B>>,
            dev: &B,
            st: &SafeTensors<'_>,
            rank: usize,
            dst: &'a B::Buffer,
            byte_offset: usize,
            layer: usize,
            sub: &str,
            out_dim: usize,
            in_dim: usize,
        ) -> Result<()> {
            if let Some((a_name, b_name)) = find_pair(st, layer, sub) {
                let a_bytes = decode_bf16_bytes(st, &a_name, &[rank, in_dim])?;
                let b_bytes = decode_bf16_bytes(st, &b_name, &[out_dim, rank])?;
                items.push(MergeItem {
                    dst,
                    byte_offset,
                    byte_len: out_dim * in_dim * 2,
                    out_dim,
                    in_dim,
                    a_buf: upload_bf16_bytes(dev, &a_bytes)?,
                    b_buf: upload_bf16_bytes(dev, &b_bytes)?,
                });
            }
            Ok(())
        }

        let dev = self.dev.as_ref();
        let d = self.config.hidden_size;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let inter = self.config.intermediate_size;
        let mut items: Vec<MergeItem<'_, B>> = Vec::new();

        for (l, layer) in self.layers.iter().enumerate() {
            if find_pair(&st, l, "self_attn.q_proj").is_some() {
                let w = layer.q_proj.as_bf16(&format!("layers.{l}.q_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.q_proj",
                    q_dim,
                    d,
                )?;
            }
            if find_pair(&st, l, "self_attn.k_proj").is_some() {
                let w = layer.k_proj.as_bf16(&format!("layers.{l}.k_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.k_proj",
                    kv_dim,
                    d,
                )?;
            }
            if find_pair(&st, l, "self_attn.v_proj").is_some() {
                let w = layer.v_proj.as_bf16(&format!("layers.{l}.v_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.v_proj",
                    kv_dim,
                    d,
                )?;
            }
            if find_pair(&st, l, "self_attn.o_proj").is_some() {
                let w = layer.o_proj.as_bf16(&format!("layers.{l}.o_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "self_attn.o_proj",
                    d,
                    q_dim,
                )?;
            }
            if find_pair(&st, l, "mlp.gate_proj").is_some() {
                let w = layer.gate_proj.as_bf16(&format!("layers.{l}.gate_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "mlp.gate_proj",
                    inter,
                    d,
                )?;
            }
            if find_pair(&st, l, "mlp.up_proj").is_some() {
                let w = layer.up_proj.as_bf16(&format!("layers.{l}.up_proj"))?;
                enqueue(&mut items, dev, &st, rank, w, 0, l, "mlp.up_proj", inter, d)?;
            }
            if find_pair(&st, l, "mlp.down_proj").is_some() {
                let w = layer.down_proj.as_bf16(&format!("layers.{l}.down_proj"))?;
                enqueue(
                    &mut items,
                    dev,
                    &st,
                    rank,
                    w,
                    0,
                    l,
                    "mlp.down_proj",
                    d,
                    inter,
                )?;
            }
        }

        if items.is_empty() {
            return Err(LmTrainError::Weight {
                name: "adapter_model.safetensors".to_owned(),
                reason: "no matching LoRA tensors found for this Causal LM".to_owned(),
            });
        }

        let mut batch = dev.begin_batch()?;
        for item in &items {
            let dst_view = item.dst.slice(item.byte_offset, item.byte_len)?;
            self.ops.bf16_gemm_nn(
                &mut batch,
                item.b_buf.view(),
                item.a_buf.view(),
                dst_view,
                item.out_dim,
                rank,
                item.in_dim,
                scale,
                1.0,
                false,
            )?;
        }
        batch.commit_and_wait()?;
        Ok(items.len())
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod security_tests {
    use super::ShardedSafeTensors;

    #[test]
    fn test_should_reject_traversal_shard_pointing_to_valid_outside_safetensors() {
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("outside.safetensors");
        // Minimal valid safetensors file (`{}` header).
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&2_u64.to_le_bytes());
        st_bytes.extend_from_slice(b"{}");
        std::fs::write(&outside, &st_bytes).unwrap();

        let model_dir = tmp.path().join("model");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(
            model_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"../outside.safetensors"}}"#,
        )
        .unwrap();

        let err = match ShardedSafeTensors::open(&model_dir) {
            Ok(_) => panic!("traversal shard must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("must be a plain file name"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_dynamic_q4_protects_boundary_layers_and_down_proj() {
        use super::{BaseQuantMode, should_keep_bf16_for_dynamic_q4};

        let n = 28;
        // Layer 0 and Layer N-1 stay BF16 across all projections.
        assert!(should_keep_bf16_for_dynamic_q4(0, n, "q_proj"));
        assert!(should_keep_bf16_for_dynamic_q4(n - 1, n, "gate_proj"));
        // Middle-layer down_proj stays BF16; other projections quantize to Q4.
        assert!(should_keep_bf16_for_dynamic_q4(10, n, "down_proj"));
        assert!(!should_keep_bf16_for_dynamic_q4(10, n, "q_proj"));
        assert!(!should_keep_bf16_for_dynamic_q4(10, n, "up_proj"));
        assert!(!should_keep_bf16_for_dynamic_q4(10, n, "o_proj"));

        let dq4 = BaseQuantMode::DynamicQ4 { group_size: 64 };
        assert_eq!(dq4.resolve_for_layer(0, n, "q_proj"), BaseQuantMode::Bf16);
        assert_eq!(
            dq4.resolve_for_layer(10, n, "down_proj"),
            BaseQuantMode::Bf16
        );
        assert_eq!(
            dq4.resolve_for_layer(10, n, "q_proj"),
            BaseQuantMode::Q4 { group_size: 64 }
        );
        // Edge cases: 0-layer, 1-layer, and usize::MAX must never overflow.
        assert!(should_keep_bf16_for_dynamic_q4(0, 0, "q_proj"));
        assert!(should_keep_bf16_for_dynamic_q4(0, 1, "q_proj"));
        assert!(should_keep_bf16_for_dynamic_q4(usize::MAX, 4, "q_proj"));
    }
}

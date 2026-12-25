//! Zero-PyTorch full-parameter Causal LM fine-tuning & continued pre-training engine
//! (`CausalFullTrainer`, `clade:DES-497`, M0-PR2).
//!
//! Trains **all parameters** of any dense HuggingFace decoder architecture (`qwen2`, `qwen3`,
//! `llama`, `mistral`, `gemma`, `gemma2`, `gemma3`) natively across CPU (`tensa-cpu`), Apple
//! Metal (`tensa-metal`), and NVIDIA CUDA (`tensa-cuda`):
//! - FP32 master weights + in-place BF16 model weight sync (`sync_bf16 = 1`)
//! - FP32 AdamW or `3.94x`-smaller 8-bit block-quantized AdamW (`optimizer_8bit = true`)
//! - Automatic parameter-group decay semantics: 2D weight matrices apply `weight_decay`, while 1D
//!   RMSNorm weights and biases use `weight_decay = 0.0`
//! - Exact tied-embedding gradient accumulation (Apple CCE `d_lm_head` + `embed_bwd_scatter_add`)
//! - `1.00 MiB` Apple Cut Cross-Entropy + per-layer activation checkpointing + varlen packing
//! - Atomic HuggingFace `model.safetensors` export (automatically inverting Gemma unit-offset
//!   RMSNorm weights)
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    AdamWStepParams, CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutLossMode, SdpaBwdParams,
    SdpaMaskMode,
};

use crate::{
    checkpoint::write_atomic_dir,
    config::CausalLmConfig,
    data::CausalExample,
    decoder::{DecoderLayerBuffers, LayerAttnMode, encode_decoder_layer_forward},
    error::{LmTrainError, Result},
    lora::{
        AdamState, CausalForwardOutput, CausalStepStats, OptimStepStats, PackedSeq, RopeCache,
        read_f32_host, validate_causal_example,
    },
    model::{CausalLmModel, LinearWeight},
};

/// Hyperparameters for [`CausalFullTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalFullConfig {
    /// Decoupled AdamW weight decay applied to 2D weight matrices (1D norms & biases use `0.0`).
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub grad_clip_norm: f32,
    /// AdamW `beta1`.
    pub beta1: f32,
    /// AdamW `beta2`.
    pub beta2: f32,
    /// AdamW numerical stability epsilon.
    pub eps: f32,
    /// Enable 8-bit block-quantized AdamW (`3.94x` smaller optimizer state).
    pub optimizer_8bit: bool,
    /// Freeze token embeddings (and tied `lm_head` when `tie_word_embeddings = true`) to save
    /// single-GPU memory on small-budget fine-tunes.
    pub freeze_embeddings: bool,
    /// Apple CCE sequence chunk size (default `128`).
    pub cce_chunk_s: usize,
    /// Apple CCE vocabulary tile width (default `4096`; `1.00 MiB` scratch).
    pub cce_chunk_v: usize,
}

impl Default for CausalFullConfig {
    fn default() -> Self {
        Self {
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            optimizer_8bit: false,
            freeze_embeddings: false,
            cce_chunk_s: 128,
            cce_chunk_v: 4096,
        }
    }
}

impl CausalFullConfig {
    /// Validates hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] on invalid values.
    pub fn validate(&self) -> Result<()> {
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(LmTrainError::Config(format!(
                "weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if !self.grad_clip_norm.is_finite() {
            return Err(LmTrainError::Config(format!(
                "grad_clip_norm must be finite, got {}",
                self.grad_clip_norm
            )));
        }
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(LmTrainError::Config(format!(
                "beta1 ({}) and beta2 ({}) must be in [0, 1)",
                self.beta1, self.beta2
            )));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "eps must be finite and > 0, got {}",
                self.eps
            )));
        }
        if self.cce_chunk_s == 0 || self.cce_chunk_v == 0 {
            return Err(LmTrainError::Config(
                "cce_chunk_s and cce_chunk_v must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

struct FullParamState<B: Backend> {
    name: String,
    shape: Vec<usize>,
    count: usize,
    apply_weight_decay: bool,
    is_rmsnorm_weight: bool,
    param_f32: B::Buffer,
    grad_f32: B::Buffer,
    opt: AdamState<B>,
}

impl<B: Backend> FullParamState<B> {
    fn from_bf16_buffer(
        dev: &B,
        name: String,
        shape: Vec<usize>,
        bf16_buf: &B::Buffer,
        apply_weight_decay: bool,
        is_rmsnorm_weight: bool,
        optimizer_8bit: bool,
    ) -> Result<Self> {
        let count: usize = shape.iter().product();
        let expected_bytes = count * 2;
        if bf16_buf.len_bytes() < expected_bytes {
            return Err(LmTrainError::Config(format!(
                "BF16 buffer for `{name}` has {} B, expected >= {expected_bytes} B",
                bf16_buf.len_bytes()
            )));
        }
        let mut raw = vec![0_u8; expected_bytes];
        dev.read_device_bytes_at(bf16_buf, 0, &mut raw)?;
        let mut f32_vals = Vec::with_capacity(count);
        for pair in raw.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes(*pair);
            f32_vals.push(bf16::from_bits(bits).to_f32());
        }
        let param_f32 = dev.device_buffer_from_slice(&f32_vals)?;
        let grad_f32 = dev.alloc_zeroed_buffer(count * 4, Placement::Device)?;
        let opt = AdamState::allocate(dev, count, optimizer_8bit)?;
        Ok(Self {
            name,
            shape,
            count,
            apply_weight_decay,
            is_rmsnorm_weight,
            param_f32,
            grad_f32,
            opt,
        })
    }

    fn memory_bytes(&self) -> usize {
        self.param_f32.len_bytes() + self.grad_f32.len_bytes() + self.opt.memory_bytes()
    }
}

struct FullLayerState<B: Backend> {
    input_layernorm: FullParamState<B>,
    q_proj: FullParamState<B>,
    q_bias: Option<FullParamState<B>>,
    q_norm: Option<FullParamState<B>>,
    k_proj: FullParamState<B>,
    k_bias: Option<FullParamState<B>>,
    k_norm: Option<FullParamState<B>>,
    v_proj: FullParamState<B>,
    v_bias: Option<FullParamState<B>>,
    o_proj: FullParamState<B>,
    post_attention_subnorm: Option<FullParamState<B>>,
    post_attention_layernorm: FullParamState<B>,
    gate_proj: FullParamState<B>,
    up_proj: FullParamState<B>,
    down_proj: FullParamState<B>,
    post_feedforward_layernorm: Option<FullParamState<B>>,
}

struct FullTrainScratch<B: Backend> {
    max_seq: usize,
    layer_inputs: Vec<B::Buffer>,
    pre_final_hidden: B::Buffer,
    final_hidden: B::Buffer,
    x_norm: B::Buffer,
    q_raw: B::Buffer,
    q_normed: B::Buffer,
    q_rot: B::Buffer,
    k_raw: B::Buffer,
    k_normed: B::Buffer,
    k_rot: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    lse: B::Buffer,
    sdpa_delta: B::Buffer,
    o_out: B::Buffer,
    h_mid: B::Buffer,
    mlp_norm: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    mlp_act: B::Buffer,
    down_out: B::Buffer,
    // Backward workspace
    dh: B::Buffer,
    d_final: B::Buffer,
    d_mlp_act: B::Buffer,
    d_gate: B::Buffer,
    d_up: B::Buffer,
    d_mlp_norm: B::Buffer,
    d_attn_out: B::Buffer,
    d_qr: B::Buffer,
    d_kr_f32: B::Buffer,
    d_v_f32: B::Buffer,
    d_kr_bf16: B::Buffer,
    d_v_bf16: B::Buffer,
    d_qn: B::Buffer,
    d_kn: B::Buffer,
    d_q: B::Buffer,
    d_k: B::Buffer,
    d_x_norm: B::Buffer,
    /// Reusable per-row FP32 inverse-RMS buffer (`max(S * n_heads, S)` floats).
    inv_rms: B::Buffer,
    loss_host: B::Buffer,
    logprob_host: B::Buffer,
    norm_partial: B::Buffer,
}

impl<B: Backend> FullTrainScratch<B> {
    fn allocate(
        dev: &B,
        cfg: &CausalLmConfig,
        max_seq: usize,
        max_norm_blocks: usize,
    ) -> Result<Self> {
        let s = max_seq.max(16);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let max_inv_rms = s * cfg.num_attention_heads.max(1);

        let mut layer_inputs = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layer_inputs.push(dev.alloc_buffer(s * d * 2, Placement::Device)?);
        }
        Ok(Self {
            max_seq: s,
            layer_inputs,
            pre_final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            lse: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            sdpa_delta: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            dh: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_final: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_qr: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kr_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_v_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_kr_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_v_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_qn: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kn: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_q: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_k: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            inv_rms: dev.alloc_buffer(max_inv_rms * 4, Placement::Device)?,
            loss_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            logprob_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            norm_partial: dev.alloc_buffer(max_norm_blocks.max(64) * 4, Placement::Host)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        needed_seq: usize,
        max_norm_blocks: usize,
    ) -> Result<()> {
        if needed_seq > self.max_seq {
            let next = needed_seq.next_power_of_two().max(64);
            *self = Self::allocate(dev, cfg, next, max_norm_blocks)?;
        }
        Ok(())
    }

    fn as_decoder_bufs(&self) -> DecoderLayerBuffers<'_, B> {
        DecoderLayerBuffers {
            x_norm: &self.x_norm,
            q_raw: &self.q_raw,
            q_normed: &self.q_normed,
            q_rot: &self.q_rot,
            k_raw: &self.k_raw,
            k_normed: &self.k_normed,
            k_rot: &self.k_rot,
            v: &self.v,
            attn_out: &self.attn_out,
            lse: &self.lse,
            o_out: &self.o_out,
            h_mid: &self.h_mid,
            mlp_norm: &self.mlp_norm,
            gate: &self.gate,
            up: &self.up,
            mlp_act: &self.mlp_act,
            down_out: &self.down_out,
            post_ffn_tmp: &self.d_x_norm,
        }
    }
}

/// Full-parameter Causal LM trainer supporting SFT, linear RL objectives, continued pre-training,
/// 8-bit AdamW, and HuggingFace Safetensors export across CPU, Metal, and CUDA.
pub struct CausalFullTrainer<B: Backend> {
    model: CausalLmModel<B>,
    config: CausalFullConfig,
    embed: Option<FullParamState<B>>,
    layers: Vec<FullLayerState<B>>,
    final_norm: FullParamState<B>,
    lm_head: Option<FullParamState<B>>,
    rope: RopeCache<B>,
    scratch: FullTrainScratch<B>,
    cce_scratch: CceScratch<B>,
    max_norm_blocks: usize,
    step: u64,
}

impl<B: Backend> std::fmt::Debug for CausalFullTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalFullTrainer")
            .field("step", &self.step)
            .field("trainable_params", &self.trainable_param_count())
            .field("optimizer_8bit", &self.config.optimizer_8bit)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalFullTrainer<B> {
    /// Creates a new full-parameter trainer owning `model` (all linear projections must be loaded
    /// with `BaseQuantMode::Bf16`).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if any projection is quantized or config is invalid, or
    /// propagates device allocation errors.
    pub fn new(model: CausalLmModel<B>, config: CausalFullConfig) -> Result<Self> {
        config.validate()?;
        let dev = model.dev.as_ref();
        let cfg = &model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let q8 = config.optimizer_8bit;

        let embed = if config.freeze_embeddings {
            None
        } else {
            Some(FullParamState::from_bf16_buffer(
                dev,
                "model.embed_tokens.weight".to_owned(),
                vec![cfg.vocab_size, d],
                &model.embed_tokens,
                true,
                false,
                q8,
            )?)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, layer) in model.layers.iter().enumerate() {
            let prefix = format!("model.layers.{l}");
            let post_attn_name = if layer.post_attention_subnorm.is_some()
                || layer.post_feedforward_layernorm.is_some()
            {
                format!("{prefix}.pre_feedforward_layernorm.weight")
            } else {
                format!("{prefix}.post_attention_layernorm.weight")
            };
            let q_w = layer
                .q_proj
                .as_bf16(&format!("{prefix}.self_attn.q_proj"))?;
            let k_w = layer
                .k_proj
                .as_bf16(&format!("{prefix}.self_attn.k_proj"))?;
            let v_w = layer
                .v_proj
                .as_bf16(&format!("{prefix}.self_attn.v_proj"))?;
            let o_w = layer
                .o_proj
                .as_bf16(&format!("{prefix}.self_attn.o_proj"))?;
            let gate_w = layer
                .gate_proj
                .as_bf16(&format!("{prefix}.mlp.gate_proj"))?;
            let up_w = layer.up_proj.as_bf16(&format!("{prefix}.mlp.up_proj"))?;
            let down_w = layer
                .down_proj
                .as_bf16(&format!("{prefix}.mlp.down_proj"))?;

            layers.push(FullLayerState {
                input_layernorm: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.input_layernorm.weight"),
                    vec![d],
                    &layer.input_layernorm,
                    false,
                    true,
                    q8,
                )?,
                q_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.q_proj.weight"),
                    vec![q_dim, d],
                    q_w,
                    true,
                    false,
                    q8,
                )?,
                q_bias: layer
                    .q_bias
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.q_proj.bias"),
                            vec![q_dim],
                            b,
                            false,
                            false,
                            q8,
                        )
                    })
                    .transpose()?,
                q_norm: layer
                    .q_norm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.q_norm.weight"),
                            vec![hd],
                            b,
                            false,
                            true,
                            q8,
                        )
                    })
                    .transpose()?,
                k_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.k_proj.weight"),
                    vec![kv_dim, d],
                    k_w,
                    true,
                    false,
                    q8,
                )?,
                k_bias: layer
                    .k_bias
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.k_proj.bias"),
                            vec![kv_dim],
                            b,
                            false,
                            false,
                            q8,
                        )
                    })
                    .transpose()?,
                k_norm: layer
                    .k_norm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.k_norm.weight"),
                            vec![hd],
                            b,
                            false,
                            true,
                            q8,
                        )
                    })
                    .transpose()?,
                v_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.v_proj.weight"),
                    vec![kv_dim, d],
                    v_w,
                    true,
                    false,
                    q8,
                )?,
                v_bias: layer
                    .v_bias
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.self_attn.v_proj.bias"),
                            vec![kv_dim],
                            b,
                            false,
                            false,
                            q8,
                        )
                    })
                    .transpose()?,
                o_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.self_attn.o_proj.weight"),
                    vec![d, q_dim],
                    o_w,
                    true,
                    false,
                    q8,
                )?,
                post_attention_subnorm: layer
                    .post_attention_subnorm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.post_attention_layernorm.weight"),
                            vec![d],
                            b,
                            false,
                            true,
                            q8,
                        )
                    })
                    .transpose()?,
                post_attention_layernorm: FullParamState::from_bf16_buffer(
                    dev,
                    post_attn_name,
                    vec![d],
                    &layer.post_attention_layernorm,
                    false,
                    true,
                    q8,
                )?,
                gate_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.mlp.gate_proj.weight"),
                    vec![inter, d],
                    gate_w,
                    true,
                    false,
                    q8,
                )?,
                up_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.mlp.up_proj.weight"),
                    vec![inter, d],
                    up_w,
                    true,
                    false,
                    q8,
                )?,
                down_proj: FullParamState::from_bf16_buffer(
                    dev,
                    format!("{prefix}.mlp.down_proj.weight"),
                    vec![d, inter],
                    down_w,
                    true,
                    false,
                    q8,
                )?,
                post_feedforward_layernorm: layer
                    .post_feedforward_layernorm
                    .as_ref()
                    .map(|b| {
                        FullParamState::from_bf16_buffer(
                            dev,
                            format!("{prefix}.post_feedforward_layernorm.weight"),
                            vec![d],
                            b,
                            false,
                            true,
                            q8,
                        )
                    })
                    .transpose()?,
            });
        }

        let final_norm = FullParamState::from_bf16_buffer(
            dev,
            "model.norm.weight".to_owned(),
            vec![d],
            &model.final_norm,
            false,
            true,
            q8,
        )?;

        let lm_head = match &model.lm_head {
            Some(head_buf) => Some(FullParamState::from_bf16_buffer(
                dev,
                "lm_head.weight".to_owned(),
                vec![cfg.vocab_size, d],
                head_buf,
                true,
                false,
                q8,
            )?),
            None => None,
        };

        // Upper bound on partial-sum blocks across all trainable parameter tensors (<= 64 per
        // tensor)
        let num_tensors = 2 + cfg.num_hidden_layers * 16;
        let max_norm_blocks = num_tensors * 64;
        let rope = RopeCache::build(dev, cfg, 512)?;
        let scratch = FullTrainScratch::allocate(dev, cfg, 128, max_norm_blocks)?;
        let cce_scratch = CceScratch::allocate(dev, config.cce_chunk_s, config.cce_chunk_v)?;

        Ok(Self {
            model,
            config,
            embed,
            layers,
            final_norm,
            lm_head,
            rope,
            scratch,
            cce_scratch,
            max_norm_blocks,
            step: 0,
        })
    }

    /// Borrowed reference to the underlying model.
    #[must_use]
    pub const fn model(&self) -> &CausalLmModel<B> {
        &self.model
    }

    /// Active full-parameter training configuration.
    #[must_use]
    pub const fn config(&self) -> &CausalFullConfig {
        &self.config
    }

    /// Number of completed optimizer steps.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    fn visit_params<'a>(&'a self, mut f: impl FnMut(&'a FullParamState<B>, &'a B::Buffer)) {
        if let Some(ref e) = self.embed {
            f(e, &self.model.embed_tokens);
        }
        for (st, layer) in self.layers.iter().zip(&self.model.layers) {
            f(&st.input_layernorm, &layer.input_layernorm);
            if let LinearWeight::Bf16(ref b) = layer.q_proj {
                f(&st.q_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.q_bias, &layer.q_bias) {
                f(p, b);
            }
            if let (Some(p), Some(b)) = (&st.q_norm, &layer.q_norm) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.k_proj {
                f(&st.k_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.k_bias, &layer.k_bias) {
                f(p, b);
            }
            if let (Some(p), Some(b)) = (&st.k_norm, &layer.k_norm) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.v_proj {
                f(&st.v_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.v_bias, &layer.v_bias) {
                f(p, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.o_proj {
                f(&st.o_proj, b);
            }
            if let (Some(p), Some(b)) = (&st.post_attention_subnorm, &layer.post_attention_subnorm)
            {
                f(p, b);
            }
            f(
                &st.post_attention_layernorm,
                &layer.post_attention_layernorm,
            );
            if let LinearWeight::Bf16(ref b) = layer.gate_proj {
                f(&st.gate_proj, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.up_proj {
                f(&st.up_proj, b);
            }
            if let LinearWeight::Bf16(ref b) = layer.down_proj {
                f(&st.down_proj, b);
            }
            if let (Some(p), Some(b)) = (
                &st.post_feedforward_layernorm,
                &layer.post_feedforward_layernorm,
            ) {
                f(p, b);
            }
        }
        f(&self.final_norm, &self.model.final_norm);
        if let (Some(p), Some(b)) = (&self.lm_head, &self.model.lm_head) {
            f(p, b);
        }
    }

    /// Total number of trainable scalar parameters.
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        let mut total = 0_usize;
        self.visit_params(|p, _| total += p.count);
        total
    }

    /// Total device memory occupied by FP32 master weights, gradients, and optimizer states.
    #[must_use]
    pub fn trainer_memory_bytes(&self) -> usize {
        let mut total = 0_usize;
        self.visit_params(|p, _| total += p.memory_bytes());
        total + self.cce_scratch.memory_bytes()
    }

    /// Zeros all accumulated FP32 parameter gradients.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    pub fn zero_grad(&mut self) -> Result<()> {
        let mut batch = self.model.dev.begin_batch()?;
        let mut zero_one = |p: &FullParamState<B>| -> Result<()> {
            self.model
                .ops
                .zero_u32(&mut batch, p.grad_f32.view(), p.count)?;
            Ok(())
        };
        if let Some(ref e) = self.embed {
            zero_one(e)?;
        }
        for st in &self.layers {
            zero_one(&st.input_layernorm)?;
            zero_one(&st.q_proj)?;
            if let Some(ref p) = st.q_bias {
                zero_one(p)?;
            }
            if let Some(ref p) = st.q_norm {
                zero_one(p)?;
            }
            zero_one(&st.k_proj)?;
            if let Some(ref p) = st.k_bias {
                zero_one(p)?;
            }
            if let Some(ref p) = st.k_norm {
                zero_one(p)?;
            }
            zero_one(&st.v_proj)?;
            if let Some(ref p) = st.v_bias {
                zero_one(p)?;
            }
            zero_one(&st.o_proj)?;
            if let Some(ref p) = st.post_attention_subnorm {
                zero_one(p)?;
            }
            zero_one(&st.post_attention_layernorm)?;
            zero_one(&st.gate_proj)?;
            zero_one(&st.up_proj)?;
            zero_one(&st.down_proj)?;
            if let Some(ref p) = st.post_feedforward_layernorm {
                zero_one(p)?;
            }
        }
        zero_one(&self.final_norm)?;
        if let Some(ref h) = self.lm_head {
            zero_one(h)?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Reads every accumulated FP32 gradient tensor back to host memory keyed by HuggingFace
    /// parameter name (primarily for numerical parity tests and diagnostics).
    ///
    /// # Errors
    ///
    /// Propagates device readback errors.
    pub fn read_grads(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        let dev = self.model.dev.as_ref();
        let mut out = BTreeMap::new();
        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, _| {
            if err.is_some() {
                return;
            }
            let mut raw = vec![0_u8; p.count * 4];
            if let Err(e) = dev.read_device_bytes_at(&p.grad_f32, 0, &mut raw) {
                err = Some(e.into());
                return;
            }
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            out.insert(p.name.clone(), vals);
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(out)
    }

    /// Forward-only log-probability evaluation over one [`CausalExample`].
    ///
    /// # Errors
    ///
    /// Propagates validation or execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn forward_logprobs(&mut self, ex: &CausalExample) -> Result<CausalForwardOutput> {
        validate_causal_example(ex)?;
        let s = ex.seq_len();
        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        self.rope.ensure_capacity(dev, cfg, s)?;
        self.scratch
            .ensure_capacity(dev, cfg, s, self.max_norm_blocks)?;

        let ids_i32: Vec<i32> = ex.input_ids.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..s as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&ex.targets)?;
        let ones = vec![1.0_f32; s];
        let wt_buf = dev.device_buffer_from_slice(&ones)?;
        let segs = [PackedSeq { offset: 0, len: s }];

        let mut batch = dev.begin_batch()?;
        self.encode_full_forward(&mut batch, ids_buf.view(), pos_buf.view(), &segs, s)?;
        let cce_params = CceParams {
            seq_len: s,
            vocab: cfg.vocab_size,
            hidden_dim: cfg.hidden_size,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };
        self.model.ops.chunked_logprobs_fwd_bf16(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
        )?;
        batch.commit_and_wait()?;

        let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, s)?;
        let mut nll_sum = 0.0_f64;
        let mut sup = 0_usize;
        for (&t, &lp) in ex.targets.iter().zip(&logprobs) {
            if t != CCE_IGNORE_INDEX {
                nll_sum -= f64::from(lp);
                sup += 1;
            }
        }
        Ok(CausalForwardOutput {
            logprobs,
            mean_nll: nll_sum / (sup.max(1) as f64),
            supervised_tokens: sup,
        })
    }

    /// Runs full-parameter Causal SFT forward + backward on one example, accumulating exact FP32
    /// gradients into every trainable parameter (including tied/untied embeddings, norms, biases,
    /// and linear projections).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward_sft(
        &mut self,
        ex: &CausalExample,
        loss_scale: f32,
    ) -> Result<CausalStepStats> {
        let mut res = self.forward_backward_sft_batch(&[ex], loss_scale)?;
        Ok(res.remove(0))
    }

    /// Runs packed varlen full-parameter Causal SFT forward + backward over `examples` in ONE
    /// command batch.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn forward_backward_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_scale: f32,
    ) -> Result<Vec<CausalStepStats>> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "forward_backward_sft_batch requires at least one example".to_owned(),
            ));
        }
        let mut total_sup = 0_usize;
        for &ex in examples {
            total_sup += ex
                .targets
                .iter()
                .filter(|&&t| t != CCE_IGNORE_INDEX)
                .count();
        }
        let token_weight = if total_sup > 0 {
            loss_scale / (total_sup as f32)
        } else {
            0.0
        };
        let mut row_weights = Vec::new();
        for &ex in examples {
            for &t in &ex.targets {
                row_weights.push(if t == CCE_IGNORE_INDEX {
                    0.0
                } else {
                    token_weight
                });
            }
        }
        self.forward_backward_packed(examples, &row_weights, ReadoutLossMode::CrossEntropy)
    }

    /// Runs full-parameter forward + backward with arbitrary per-token linear log-prob gradient
    /// coefficients (for full-parameter DPO / GRPO / RLOO / PPO).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward_linear(
        &mut self,
        ex: &CausalExample,
        token_coeffs: &[f32],
    ) -> Result<CausalStepStats> {
        if token_coeffs.len() != ex.seq_len() {
            return Err(LmTrainError::InvalidInput(format!(
                "token_coeffs len ({}) != seq_len ({})",
                token_coeffs.len(),
                ex.seq_len()
            )));
        }
        let mut res = self.forward_backward_packed(&[ex], token_coeffs, ReadoutLossMode::Linear)?;
        Ok(res.remove(0))
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn forward_backward_packed(
        &mut self,
        examples: &[&CausalExample],
        row_weights: &[f32],
        mode: ReadoutLossMode,
    ) -> Result<Vec<CausalStepStats>> {
        let mut total_s = 0_usize;
        let mut max_seq_len = 0_usize;
        let mut segs = Vec::with_capacity(examples.len());
        for &ex in examples {
            validate_causal_example(ex)?;
            let len = ex.seq_len();
            segs.push(PackedSeq {
                offset: total_s,
                len,
            });
            total_s += len;
            max_seq_len = max_seq_len.max(len);
        }
        if row_weights.len() != total_s {
            return Err(LmTrainError::InvalidInput(format!(
                "row_weights len ({}) != packed total_s ({total_s})",
                row_weights.len()
            )));
        }

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let num_layers = cfg.num_hidden_layers;
        let d = cfg.hidden_size;

        self.rope.ensure_capacity(dev, cfg, max_seq_len)?;
        self.scratch
            .ensure_capacity(dev, cfg, total_s, self.max_norm_blocks)?;

        let mut ids_i32 = Vec::with_capacity(total_s);
        let mut pos_ids = Vec::with_capacity(total_s);
        let mut targets = Vec::with_capacity(total_s);
        for &ex in examples {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
            pos_ids.extend(0..ex.seq_len() as u32);
            targets.extend_from_slice(&ex.targets);
        }
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&targets)?;
        let wt_buf = dev.device_buffer_from_slice(row_weights)?;

        let mut batch = dev.begin_batch()?;

        // 1. Full L-layer packed forward saving ONLY `layer_inputs[l]` checkpoints
        self.encode_full_forward(&mut batch, ids_buf.view(), pos_buf.view(), &segs, total_s)?;

        // 2. Apple CCE 1.00 MiB chunked LM-head loss + `d_final` + chunked `d_lm_head_f32`
        let d_lm_head_opt: Option<&B::Buffer> = match (&self.lm_head, &self.embed) {
            (Some(head), _) => Some(&head.grad_f32),
            (None, Some(emb)) => Some(&emb.grad_f32),
            (None, None) => None,
        };
        let cce_params = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: d,
            mode,
            softcap: 0.0,
            temperature: 1.0,
        };
        self.model.ops.chunked_ce_bwd_bf16(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.d_final,
            d_lm_head_opt,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
        )?;

        // 3. Final RMSNorm backward: both `dw` and `dh`
        self.model.ops.rmsnorm_inv_rms_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.scratch.inv_rms.view(),
            total_s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        self.model.ops.rmsnorm_bwd_dw_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.scratch.d_final.view(),
            self.scratch.inv_rms.view(),
            self.final_norm.grad_f32.view(),
            total_s,
            d,
            cfg.rms_norm_eps,
            1.0,
        )?;
        self.model.ops.rmsnorm_bwd_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.d_final.view(),
            self.scratch.dh.view(),
            total_s,
            d,
            true,
            cfg.rms_norm_eps,
            0.0,
        )?;
        batch.barrier()?;

        // 4. Reverse L-layer sweep with per-layer activation recomputation
        for l in (0..num_layers).rev() {
            let need_dx = l > 0 || self.embed.is_some();
            self.encode_layer_backward(&mut batch, l, pos_buf.view(), &segs, total_s, need_dx)?;
        }

        // 5. Token embedding scatter-add backward (naturally sums into tied `embed.grad_f32`!)
        if let Some(ref emb) = self.embed {
            self.model.ops.embed_bwd_scatter_add_f32(
                &mut batch,
                ids_buf.view(),
                self.scratch.dh.view(),
                emb.grad_f32.view(),
                total_s,
                d,
                cfg.vocab_size,
                cfg.embed_scale(),
            )?;
        }

        batch.commit_and_wait()?;

        let losses = read_f32_host::<B>(&self.scratch.loss_host, total_s)?;
        let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, total_s)?;
        let mut out = Vec::with_capacity(examples.len());
        for (&ex, seg) in examples.iter().zip(&segs) {
            let ls_slice = &losses[seg.offset..seg.offset + seg.len];
            let lp_slice = &logprobs[seg.offset..seg.offset + seg.len];
            let mut total_loss = 0.0_f64;
            let mut nll_sum = 0.0_f64;
            let mut sup = 0_usize;
            for ((&t, &ls), &lp) in ex.targets.iter().zip(ls_slice).zip(lp_slice) {
                if t != CCE_IGNORE_INDEX {
                    total_loss += f64::from(ls);
                    nll_sum -= f64::from(lp);
                    sup += 1;
                }
            }
            out.push(CausalStepStats {
                total_loss,
                mean_nll: nll_sum / (sup.max(1) as f64),
                supervised_tokens: sup,
                logprobs: lp_slice.to_vec(),
            });
        }
        Ok(out)
    }

    fn encode_full_forward(
        &self,
        batch: &mut B::Batch,
        ids_buf: B::View<'_>,
        pos_buf: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let d = cfg.hidden_size;
        let num_layers = cfg.num_hidden_layers;

        ops.embed_lookup_bf16(
            batch,
            ids_buf,
            self.model.embed_tokens.view(),
            self.scratch.layer_inputs[0].view(),
            s,
            d,
            cfg.vocab_size,
            cfg.embed_scale(),
        )?;
        batch.barrier()?;

        let bufs = self.scratch.as_decoder_bufs();
        for l in 0..num_layers {
            let h_in = self.scratch.layer_inputs[l].view();
            let h_out = if l + 1 < num_layers {
                self.scratch.layer_inputs[l + 1].view()
            } else {
                self.scratch.pre_final_hidden.view()
            };
            encode_decoder_layer_forward(
                &self.model,
                &self.model.layers[l],
                &self.rope,
                &bufs,
                None,
                LayerAttnMode::Packed { segs },
                batch,
                h_in,
                Some(h_out),
                pos_buf,
                s,
            )?;
        }

        ops.rmsnorm_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.final_hidden.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
    fn encode_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        pos_buf: B::View<'_>,
        segs: &[PackedSeq],
        s: usize,
        propagate_dh: bool,
    ) -> Result<()> {
        let cfg = &self.model.config;
        let ops = &self.model.ops;
        let layer = &self.model.layers[l];
        let st = &self.layers[l];
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;

        // 1. Recompute layer `l` forward intermediates from checkpointed `layer_inputs[l]`
        let bufs = self.scratch.as_decoder_bufs();
        encode_decoder_layer_forward(
            &self.model,
            layer,
            &self.rope,
            &bufs,
            None,
            LayerAttnMode::Packed { segs },
            batch,
            self.scratch.layer_inputs[l].view(),
            None,
            pos_buf,
            s,
        )?;

        // 2. Optional Gemma 2/3 post-feedforward RMSNorm backward
        let dh_for_down: B::View<'_> = if let (Some(post_ffn_w), Some(post_ffn_st)) = (
            layer.post_feedforward_layernorm.as_ref(),
            st.post_feedforward_layernorm.as_ref(),
        ) {
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.down_out.view(),
                self.scratch.inv_rms.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.down_out.view(),
                self.scratch.dh.view(),
                self.scratch.inv_rms.view(),
                post_ffn_st.grad_f32.view(),
                s,
                d,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.down_out.view(),
                post_ffn_w.view(),
                self.scratch.dh.view(),
                self.scratch.d_x_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            self.scratch.d_x_norm.view()
        } else {
            self.scratch.dh.view()
        };

        // 3. MLP `down_proj` backward: `dW_down += dh_for_down^T @ mlp_act`, `d_mlp_act =
        //    dh_for_down @ W_down`
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dh_for_down),
            self.scratch.mlp_act.view(),
            st.down_proj.grad_f32.view(),
            d,
            s,
            inter,
            1.0,
            1.0,
            false,
        )?;
        layer.down_proj.backward_dx(
            ops,
            batch,
            dh_for_down,
            self.scratch.d_mlp_act.view(),
            s,
            d,
            inter,
            0.0,
        )?;
        batch.barrier()?;

        // 4. SwiGLU / GeGLU backward -> `d_gate`, `d_up`
        if cfg.use_geglu() {
            ops.geglu_bwd_bf16(
                batch,
                self.scratch.gate.view(),
                self.scratch.up.view(),
                self.scratch.d_mlp_act.view(),
                self.scratch.d_gate.view(),
                self.scratch.d_up.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bwd_bf16(
                batch,
                self.scratch.gate.view(),
                self.scratch.up.view(),
                self.scratch.d_mlp_act.view(),
                self.scratch.d_gate.view(),
                self.scratch.d_up.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;

        // 5. `gate_proj` & `up_proj` backward: `dW_gate`, `dW_up`, and `d_mlp_norm`
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.d_gate.view(),
            self.scratch.mlp_norm.view(),
            st.gate_proj.grad_f32.view(),
            inter,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.d_up.view(),
            self.scratch.mlp_norm.view(),
            st.up_proj.grad_f32.view(),
            inter,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        layer.gate_proj.backward_dx(
            ops,
            batch,
            self.scratch.d_gate.view(),
            self.scratch.d_mlp_norm.view(),
            s,
            inter,
            d,
            0.0,
        )?;
        batch.barrier()?;
        layer.up_proj.backward_dx(
            ops,
            batch,
            self.scratch.d_up.view(),
            self.scratch.d_mlp_norm.view(),
            s,
            inter,
            d,
            1.0,
        )?;
        batch.barrier()?;

        // 6. Pre-MLP RMSNorm (`post_attention_layernorm`) backward: `dW` + residual add into `dh`
        ops.rmsnorm_inv_rms_bf16(
            batch,
            self.scratch.h_mid.view(),
            self.scratch.inv_rms.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.rmsnorm_bwd_dw_bf16(
            batch,
            self.scratch.h_mid.view(),
            self.scratch.d_mlp_norm.view(),
            self.scratch.inv_rms.view(),
            st.post_attention_layernorm.grad_f32.view(),
            s,
            d,
            cfg.rms_norm_eps,
            1.0,
        )?;
        ops.rmsnorm_bwd_bf16(
            batch,
            self.scratch.h_mid.view(),
            layer.post_attention_layernorm.view(),
            self.scratch.d_mlp_norm.view(),
            self.scratch.dh.view(),
            s,
            d,
            true,
            cfg.rms_norm_eps,
            1.0,
        )?;
        batch.barrier()?;

        // 7. Optional Gemma 2/3 post-attention subnorm backward
        let dh_for_o: B::View<'_> = if let (Some(post_attn_w), Some(post_attn_st)) = (
            layer.post_attention_subnorm.as_ref(),
            st.post_attention_subnorm.as_ref(),
        ) {
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.o_out.view(),
                self.scratch.inv_rms.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.o_out.view(),
                self.scratch.dh.view(),
                self.scratch.inv_rms.view(),
                post_attn_st.grad_f32.view(),
                s,
                d,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.o_out.view(),
                post_attn_w.view(),
                self.scratch.dh.view(),
                self.scratch.d_x_norm.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            self.scratch.d_x_norm.view()
        } else {
            self.scratch.dh.view()
        };

        // 8. `o_proj` backward: `dW_o += dh_for_o^T @ attn_out`, `d_attn_out = dh_for_o @ W_o`
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dh_for_o),
            self.scratch.attn_out.view(),
            st.o_proj.grad_f32.view(),
            d,
            s,
            q_dim,
            1.0,
            1.0,
            false,
        )?;
        layer.o_proj.backward_dx(
            ops,
            batch,
            dh_for_o,
            self.scratch.d_attn_out.view(),
            s,
            d,
            q_dim,
            0.0,
        )?;
        batch.barrier()?;

        // 9. Packed block-diagonal Causal GQA SDPA backward
        for seg in segs {
            let off_q = seg.offset * q_dim * 2;
            let len_q = seg.len * q_dim * 2;
            let off_kv = seg.offset * kv_dim * 2;
            let len_kv = seg.len * kv_dim * 2;
            let off_kv_f32 = seg.offset * kv_dim * 4;
            let len_kv_f32 = seg.len * kv_dim * 4;
            let off_stat = seg.offset * cfg.num_attention_heads * 4;
            let len_stat = seg.len * cfg.num_attention_heads * 4;

            let sdpa_bwd = SdpaBwdParams {
                q_len: seg.len as u32,
                kv_len: seg.len as u32,
                n_heads: cfg.num_attention_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale: cfg.attn_scale(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            ops.sdpa_bwd_dq_lse_bf16(
                batch,
                self.scratch.q_rot.slice(off_q, len_q)?,
                self.scratch.k_rot.slice(off_kv, len_kv)?,
                self.scratch.v.slice(off_kv, len_kv)?,
                self.scratch.attn_out.slice(off_q, len_q)?,
                self.scratch.d_attn_out.slice(off_q, len_q)?,
                self.scratch.d_qr.slice(off_q, len_q)?,
                self.scratch.lse.slice(off_stat, len_stat)?,
                self.scratch.sdpa_delta.slice(off_stat, len_stat)?,
                &sdpa_bwd,
            )?;
            batch.barrier()?;
            ops.sdpa_bwd_dkv_bf16(
                batch,
                self.scratch.q_rot.slice(off_q, len_q)?,
                self.scratch.k_rot.slice(off_kv, len_kv)?,
                self.scratch.v.slice(off_kv, len_kv)?,
                self.scratch.d_attn_out.slice(off_q, len_q)?,
                self.scratch.lse.slice(off_stat, len_stat)?,
                self.scratch.sdpa_delta.slice(off_stat, len_stat)?,
                self.scratch.d_kr_f32.slice(off_kv_f32, len_kv_f32)?,
                self.scratch.d_v_f32.slice(off_kv_f32, len_kv_f32)?,
                &sdpa_bwd,
            )?;
        }
        batch.barrier()?;

        ops.f32_to_bf16(
            batch,
            self.scratch.d_kr_f32.view(),
            self.scratch.d_kr_bf16.view(),
            s * kv_dim,
        )?;
        ops.f32_to_bf16(
            batch,
            self.scratch.d_v_f32.view(),
            self.scratch.d_v_bf16.view(),
            s * kv_dim,
        )?;
        batch.barrier()?;

        // 10. Inverse RoPE backward
        ops.rope_bwd_bf16(
            batch,
            self.scratch.d_qr.view(),
            B::reborrow(pos_buf),
            self.rope.cos.view(),
            self.rope.sin.view(),
            self.scratch.d_qn.view(),
            s,
            cfg.num_attention_heads,
            hd,
        )?;
        ops.rope_bwd_bf16(
            batch,
            self.scratch.d_kr_bf16.view(),
            pos_buf,
            self.rope.cos.view(),
            self.rope.sin.view(),
            self.scratch.d_kn.view(),
            s,
            cfg.num_key_value_heads,
            hd,
        )?;
        batch.barrier()?;

        // 11. Optional QK-norm backward (Qwen3 / Gemma 3): `dW` + `dX`
        let (dq_view, dk_view) = if let (Some(qn_w), Some(kn_w), Some(qn_st), Some(kn_st)) = (
            layer.q_norm.as_ref(),
            layer.k_norm.as_ref(),
            st.q_norm.as_ref(),
            st.k_norm.as_ref(),
        ) {
            let s_qh = s * cfg.num_attention_heads;
            let s_kh = s * cfg.num_key_value_heads;
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.q_raw.view(),
                self.scratch.inv_rms.view(),
                s_qh,
                hd,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.q_raw.view(),
                self.scratch.d_qn.view(),
                self.scratch.inv_rms.view(),
                qn_st.grad_f32.view(),
                s_qh,
                hd,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.q_raw.view(),
                qn_w.view(),
                self.scratch.d_qn.view(),
                self.scratch.d_q.view(),
                s_qh,
                hd,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            ops.rmsnorm_inv_rms_bf16(
                batch,
                self.scratch.k_raw.view(),
                self.scratch.inv_rms.view(),
                s_kh,
                hd,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_dw_bf16(
                batch,
                self.scratch.k_raw.view(),
                self.scratch.d_kn.view(),
                self.scratch.inv_rms.view(),
                kn_st.grad_f32.view(),
                s_kh,
                hd,
                cfg.rms_norm_eps,
                1.0,
            )?;
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.k_raw.view(),
                kn_w.view(),
                self.scratch.d_kn.view(),
                self.scratch.d_k.view(),
                s_kh,
                hd,
                true,
                cfg.rms_norm_eps,
                0.0,
            )?;
            batch.barrier()?;
            (self.scratch.d_q.view(), self.scratch.d_k.view())
        } else {
            (self.scratch.d_qn.view(), self.scratch.d_kn.view())
        };

        // 12. Optional QKV bias backward (Qwen2)
        if let Some(ref qb) = st.q_bias {
            ops.bias_bwd_f32(
                batch,
                B::reborrow(dq_view),
                qb.grad_f32.view(),
                s,
                q_dim,
                1.0,
            )?;
        }
        if let Some(ref kb) = st.k_bias {
            ops.bias_bwd_f32(
                batch,
                B::reborrow(dk_view),
                kb.grad_f32.view(),
                s,
                kv_dim,
                1.0,
            )?;
        }
        if let Some(ref vb) = st.v_bias {
            ops.bias_bwd_f32(
                batch,
                self.scratch.d_v_bf16.view(),
                vb.grad_f32.view(),
                s,
                kv_dim,
                1.0,
            )?;
        }

        // 13. `q_proj`, `k_proj`, `v_proj` weight gradients
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dq_view),
            self.scratch.x_norm.view(),
            st.q_proj.grad_f32.view(),
            q_dim,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        ops.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dk_view),
            self.scratch.x_norm.view(),
            st.k_proj.grad_f32.view(),
            kv_dim,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;
        ops.bf16_gemm_tn_f32(
            batch,
            self.scratch.d_v_bf16.view(),
            self.scratch.x_norm.view(),
            st.v_proj.grad_f32.view(),
            kv_dim,
            s,
            d,
            1.0,
            1.0,
            false,
        )?;

        // 14. Input gradient `d_x_norm` + `input_layernorm` backward (`dW` + optional residual
        //     `dh`)
        layer.q_proj.backward_dx(
            ops,
            batch,
            dq_view,
            self.scratch.d_x_norm.view(),
            s,
            q_dim,
            d,
            0.0,
        )?;
        batch.barrier()?;
        layer.k_proj.backward_dx(
            ops,
            batch,
            dk_view,
            self.scratch.d_x_norm.view(),
            s,
            kv_dim,
            d,
            1.0,
        )?;
        batch.barrier()?;
        layer.v_proj.backward_dx(
            ops,
            batch,
            self.scratch.d_v_bf16.view(),
            self.scratch.d_x_norm.view(),
            s,
            kv_dim,
            d,
            1.0,
        )?;
        batch.barrier()?;

        ops.rmsnorm_inv_rms_bf16(
            batch,
            self.scratch.layer_inputs[l].view(),
            self.scratch.inv_rms.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ops.rmsnorm_bwd_dw_bf16(
            batch,
            self.scratch.layer_inputs[l].view(),
            self.scratch.d_x_norm.view(),
            self.scratch.inv_rms.view(),
            st.input_layernorm.grad_f32.view(),
            s,
            d,
            cfg.rms_norm_eps,
            1.0,
        )?;
        if propagate_dh {
            ops.rmsnorm_bwd_bf16(
                batch,
                self.scratch.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                self.scratch.d_x_norm.view(),
                self.scratch.dh.view(),
                s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
        }
        batch.barrier()?;
        Ok(())
    }

    /// Computes global L2 gradient norm across all trainable parameters, applies gradient clipping,
    /// and runs fused FP32 or 8-bit AdamW with automatic 1D zero-decay, `zero_grad`, and in-place
    /// BF16 model weight synchronization in ONE command batch.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn optim_step(&mut self, lr: f32) -> Result<OptimStepStats> {
        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;

        // 1. Global L2 gradient norm squared across all trainable parameters
        let mut total_blocks = 0_usize;
        {
            let mut batch = dev.begin_batch()?;
            let mut encode_err: Option<LmTrainError> = None;
            self.visit_params(|p, _| {
                if encode_err.is_some() {
                    return;
                }
                let blocks = p.count.div_ceil(256).clamp(1, 64);
                let dst = match self
                    .scratch
                    .norm_partial
                    .slice(total_blocks * 4, blocks * 4)
                {
                    Ok(v) => v,
                    Err(e) => {
                        encode_err = Some(e.into());
                        return;
                    }
                };
                if let Err(e) =
                    ops.grad_norm_sq_f32(&mut batch, p.grad_f32.view(), dst, p.count, blocks)
                {
                    encode_err = Some(e.into());
                    return;
                }
                total_blocks += blocks;
            });
            if let Some(e) = encode_err {
                return Err(e);
            }
            batch.commit_and_wait()?;
        }

        let partials = read_f32_host::<B>(&self.scratch.norm_partial, total_blocks)?;
        let norm_sq: f64 = partials.iter().map(|&v| f64::from(v)).sum();
        let grad_norm = norm_sq.sqrt() as f32;
        let grad_scale =
            if self.config.grad_clip_norm > 0.0 && grad_norm > self.config.grad_clip_norm {
                self.config.grad_clip_norm / grad_norm.max(1e-12)
            } else {
                1.0
            };

        // 2. Step FP32 or 8-bit AdamW + sync updated BF16 directly into `self.model` buffers
        self.step += 1;
        let step_i32 = i32::try_from(self.step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.config.beta1.powi(step_i32);
        let bc2 = 1.0 - self.config.beta2.powi(step_i32);

        let mut batch = dev.begin_batch()?;
        let mut step_err: Option<LmTrainError> = None;
        self.visit_params(|p, bf16_buf| {
            if step_err.is_some() {
                return;
            }
            let params = AdamWStepParams {
                count: p.count as u32,
                lr,
                beta1: self.config.beta1,
                beta2: self.config.beta2,
                eps: self.config.eps,
                weight_decay: if p.apply_weight_decay {
                    self.config.weight_decay
                } else {
                    0.0
                },
                grad_scale,
                bc1,
                bc2,
                zero_grad: 1,
                sync_bf16: 1,
                _pad: 0,
            };
            let res = match &p.opt {
                AdamState::Fp32 { m, v } => ops.adamw_step_f32(
                    &mut batch,
                    p.param_f32.view(),
                    p.grad_f32.view(),
                    m.view(),
                    v.view(),
                    bf16_buf.view(),
                    &params,
                ),
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => ops.adamw_step_q8_f32(
                    &mut batch,
                    p.param_f32.view(),
                    p.grad_f32.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    bf16_buf.view(),
                    &params,
                ),
            };
            if let Err(e) = res {
                step_err = Some(e.into());
            }
        });
        if let Some(e) = step_err {
            return Err(e);
        }
        batch.commit_and_wait()?;

        Ok(OptimStepStats {
            step: self.step,
            lr,
            grad_norm,
            grad_scale,
        })
    }

    /// Exports all current BF16 weights into a standard HuggingFace `model.safetensors` inside
    /// `out_dir` (atomically staged), automatically inverting Gemma unit-offset RMSNorm weights.
    ///
    /// # Errors
    ///
    /// Propagates readback, serialization, or filesystem errors.
    pub fn export_safetensors(&self, out_dir: &Path) -> Result<()> {
        let dev = self.model.dev.as_ref();
        let unit_offset = self.model.config.rmsnorm_unit_offset();
        let mut owned_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

        // Include frozen embeddings if `freeze_embeddings` was enabled
        if self.embed.is_none() {
            let d = self.model.config.hidden_size;
            let v = self.model.config.vocab_size;
            let mut raw = vec![0_u8; v * d * 2];
            dev.read_device_bytes_at(&self.model.embed_tokens, 0, &mut raw)?;
            owned_tensors.insert("model.embed_tokens.weight".to_owned(), (vec![v, d], raw));
        }

        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, bf16_buf| {
            if err.is_some() {
                return;
            }
            let mut raw = vec![0_u8; p.count * 2];
            if let Err(e) = dev.read_device_bytes_at(bf16_buf, 0, &mut raw) {
                err = Some(e.into());
                return;
            }
            if unit_offset && p.is_rmsnorm_weight {
                for pair in raw.as_chunks_mut::<2>().0 {
                    let bits = u16::from_le_bytes(*pair);
                    let v = bf16::from_bits(bits).to_f32() - 1.0;
                    *pair = bf16::from_f32(v).to_le_bytes();
                }
            }
            owned_tensors.insert(p.name.clone(), (p.shape.clone(), raw));
        });
        if let Some(e) = err {
            return Err(e);
        }

        let mut views = Vec::with_capacity(owned_tensors.len());
        for (name, (shape, bytes)) in &owned_tensors {
            let tv = TensorView::new(StDtype::BF16, shape.clone(), bytes)
                .map_err(|e| LmTrainError::InvalidInput(format!("safetensors view {name}: {e}")))?;
            views.push((name.as_str(), tv));
        }
        let serialized = safetensors::serialize(views, None)
            .map_err(|e| LmTrainError::InvalidInput(format!("safetensors serialize: {e}")))?;

        write_atomic_dir(out_dir, &[("model.safetensors", &serialized)])
    }
}

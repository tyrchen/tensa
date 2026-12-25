//! Sparse Mixture-of-Experts (MoE) Causal Language Model & DoRA Training Recipes built on
//! `tensa-tensor`, `tensa-autograd`, `tensa-graph` (checkpointing), and `tensa-nn`
//! (`clade:DES-497`, M4-PR1).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensa_autograd::{Variable, dora_linear, moe_grouped_ffn, rms_norm, sdpa_general};
use tensa_graph::checkpoint;
use tensa_nn::{
    Embedding, Linear, Module, MultiheadAttention, Parameter, RmsNorm, init, join_prefix,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::error::{LmTrainError, Result};

/// Configuration for a Sparse Top-K Mixture-of-Experts Causal Language Model.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MoeLmConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden model dimension.
    pub hidden_size: usize,
    /// Number of Transformer + MoE decoder layers.
    pub num_layers: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of KV attention heads (GQA).
    pub num_kv_heads: usize,
    /// Intermediate FFN width per expert.
    pub expert_intermediate_size: usize,
    /// Total number of routed experts per MoE layer.
    pub num_experts: usize,
    /// Active experts routed per token (`top_k`).
    pub top_k: usize,
    /// Switch/Mixtral auxiliary load-balancing loss coefficient.
    pub aux_loss_coef: f32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Enable activation checkpointing per MoE block to cut activation VRAM.
    pub gradient_checkpointing: bool,
}

/// One Sparse MoE Decoder Block: Pre-RMSNorm + Causal GQA Attention + Pre-RMSNorm + Top-K Sparse
/// Grouped MoE FFN with differentiable router & load-balancing loss.
#[derive(Debug, Clone)]
pub struct MoeTransformerBlock<B: PrimBackend> {
    /// Pre-attention RMSNorm.
    pub attn_norm: RmsNorm<B>,
    /// Causal GQA attention.
    pub attn: MultiheadAttention<B>,
    /// Pre-MoE RMSNorm.
    pub moe_norm: RmsNorm<B>,
    /// Top-K router projection `[num_experts, hidden_size]`.
    pub router: Linear<B>,
    /// Per-expert up/gate projection `[expert_inter, hidden_size]`.
    pub experts_w1: Vec<Parameter<B>>,
    /// Per-expert down projection `[hidden_size, expert_inter]`.
    pub experts_w2: Vec<Parameter<B>>,
    top_k: usize,
}

impl<B: PrimBackend> MoeTransformerBlock<B> {
    /// Constructs a [`MoeTransformerBlock`] with Kaiming-initialized experts.
    ///
    /// # Errors
    /// Propagates allocation/dimension errors.
    pub fn new(dev: &Device<B>, cfg: &MoeLmConfig) -> Result<Self> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let mut experts_w1 = Vec::with_capacity(cfg.num_experts);
        let mut experts_w2 = Vec::with_capacity(cfg.num_experts);
        for _ in 0..cfg.num_experts {
            experts_w1.push(Parameter::new(
                init::kaiming_uniform(
                    dev,
                    [cfg.expert_intermediate_size, cfg.hidden_size],
                    5.0_f32.sqrt(),
                )
                .map_err(map_nn)?,
            ));
            experts_w2.push(Parameter::new(
                init::kaiming_uniform(
                    dev,
                    [cfg.hidden_size, cfg.expert_intermediate_size],
                    5.0_f32.sqrt(),
                )
                .map_err(map_nn)?,
            ));
        }
        Ok(Self {
            attn_norm: RmsNorm::new(dev, cfg.hidden_size, cfg.rms_norm_eps).map_err(map_nn)?,
            attn: MultiheadAttention::new(
                dev,
                cfg.hidden_size,
                cfg.num_heads,
                cfg.num_kv_heads,
                false,
            )
            .map_err(map_nn)?,
            moe_norm: RmsNorm::new(dev, cfg.hidden_size, cfg.rms_norm_eps).map_err(map_nn)?,
            router: Linear::new(dev, cfg.hidden_size, cfg.num_experts, false).map_err(map_nn)?,
            experts_w1,
            experts_w2,
            top_k: cfg.top_k,
        })
    }

    /// Forward pass returning `(hidden_out [B, S, D], aux_loss_scalar)`.
    ///
    /// # Errors
    /// Propagates shape/autograd errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<(Variable<B>, Variable<B>)> {
        let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let (b, s, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let h_attn = x
            .add(
                &self
                    .attn
                    .forward(&self.attn_norm.forward(x).map_err(map_nn)?, None, true)
                    .map_err(map_nn)?,
            )
            .map_err(map_ag)?;
        let n_flat = self
            .moe_norm
            .forward(&h_attn)
            .map_err(map_nn)?
            .reshape([b * s, d])
            .map_err(map_ag)?;
        let router_logits = self.router.forward(&n_flat).map_err(map_nn)?;
        let w1_vars: Vec<Variable<B>> = self.experts_w1.iter().map(Parameter::var).collect();
        let w2_vars: Vec<Variable<B>> = self.experts_w2.iter().map(Parameter::var).collect();
        let moe = moe_grouped_ffn(&n_flat, &router_logits, &w1_vars, &w2_vars, self.top_k)
            .map_err(map_ag)?;
        let out = h_attn
            .add(&moe.output.reshape([b, s, d]).map_err(map_ag)?)
            .map_err(map_ag)?;
        Ok((out, moe.aux_loss))
    }
}

impl<B: PrimBackend> Module<B> for MoeTransformerBlock<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.attn_norm
            .named_parameters(&join_prefix(prefix, "attn_norm"), out);
        self.attn
            .named_parameters(&join_prefix(prefix, "attn"), out);
        self.moe_norm
            .named_parameters(&join_prefix(prefix, "moe_norm"), out);
        self.router
            .named_parameters(&join_prefix(prefix, "router"), out);
        for (i, w) in self.experts_w1.iter().enumerate() {
            out.insert(join_prefix(prefix, &format!("experts.{i}.w1")), w.clone());
        }
        for (i, w) in self.experts_w2.iter().enumerate() {
            out.insert(join_prefix(prefix, &format!("experts.{i}.w2")), w.clone());
        }
    }
}

/// Forward output of [`MoeCausalLm`].
#[derive(Debug)]
pub struct MoeLmForwardOutput<B: tensa_core::Backend> {
    /// Vocabulary logits `[B, S, V]`.
    pub logits: Variable<B>,
    /// Final hidden states `[B, S, D]` (for feature distillation / reward heads).
    pub hidden_states: Variable<B>,
    /// Summed MoE auxiliary load-balancing loss across all layers.
    pub aux_loss: Variable<B>,
}

/// Complete trainable Sparse Mixture-of-Experts Causal Language Model supporting pre-training,
/// full SFT, preference alignment, distillation, and Safetensors checkpointing.
#[derive(Debug, Clone)]
pub struct MoeCausalLm<B: PrimBackend> {
    /// Model configuration.
    pub cfg: MoeLmConfig,
    /// Token embedding table.
    pub embed_tokens: Embedding<B>,
    /// MoE Transformer decoder layers.
    pub layers: Vec<MoeTransformerBlock<B>>,
    /// Final RMSNorm.
    pub norm: RmsNorm<B>,
    /// LM readout head `[vocab_size, hidden_size]`.
    pub lm_head: Linear<B>,
}

impl<B: PrimBackend> MoeCausalLm<B> {
    /// Initializes a new [`MoeCausalLm`] on `dev`.
    ///
    /// # Errors
    /// Propagates allocation/configuration errors.
    pub fn new(dev: &Device<B>, cfg: MoeLmConfig) -> Result<Self> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            layers.push(MoeTransformerBlock::new(dev, &cfg)?);
        }
        Ok(Self {
            embed_tokens: Embedding::new(dev, cfg.vocab_size, cfg.hidden_size).map_err(map_nn)?,
            layers,
            norm: RmsNorm::new(dev, cfg.hidden_size, cfg.rms_norm_eps).map_err(map_nn)?,
            lm_head: Linear::new(dev, cfg.hidden_size, cfg.vocab_size, false).map_err(map_nn)?,
            cfg,
        })
    }

    /// Runs the full causal forward pass over `input_ids: [B, S]` (`I32`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, input_ids: &Tensor<B>) -> Result<MoeLmForwardOutput<B>> {
        let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let map_t = |e: tensa_tensor::TensorError| LmTrainError::Config(e.to_string());
        let mut h = self.embed_tokens.forward(input_ids).map_err(map_nn)?;
        let mut total_aux = Variable::constant(
            Tensor::zeros(input_ids.device(), [], tensa_core::DType::F32).map_err(map_t)?,
        );
        for layer in &self.layers {
            let (next_h, aux) = if self.cfg.gradient_checkpointing {
                // Pass `h` and all attention/norm weights explicitly into `checkpoint` so
                // rematerialization computes exact gradients for every parameter without
                // capturing `&self` or retaining intermediate attention activations.
                let nw = layer.attn_norm.weight.var();
                let wq = layer.attn.q_proj.weight.var();
                let wk = layer.attn.k_proj.weight.var();
                let wv = layer.attn.v_proj.weight.var();
                let wo = layer.attn.o_proj.weight.var();
                let eps = layer.attn_norm.eps;
                let num_heads = layer.attn.num_heads;
                let num_kv_heads = layer.attn.num_kv_heads;
                let head_dim = layer.attn.head_dim;
                let h_attn_ck = checkpoint(&[&h, &nw, &wq, &wk, &wv, &wo], move |ins| {
                    let x_in = &ins[0];
                    let (b, s, _) = (x_in.dims()[0], x_in.dims()[1], x_in.dims()[2]);
                    let n = rms_norm(x_in, Some(&ins[1]), eps)?;
                    let q = n
                        .linear(&ins[2], None)?
                        .reshape([b, s, num_heads, head_dim])?
                        .transpose(1, 2)?;
                    let k = n
                        .linear(&ins[3], None)?
                        .reshape([b, s, num_kv_heads, head_dim])?
                        .transpose(1, 2)?;
                    let v = n
                        .linear(&ins[4], None)?
                        .reshape([b, s, num_kv_heads, head_dim])?
                        .transpose(1, 2)?;
                    let ctx = sdpa_general(&q, &k, &v, None, true, None)?
                        .transpose(1, 2)?
                        .reshape([b, s, num_heads * head_dim])?;
                    let a = ctx.linear(&ins[5], None)?;
                    x_in.add(&a)
                })
                .map_err(|e| LmTrainError::Config(e.to_string()))?;
                let (b, s, d) = (
                    h_attn_ck.dims()[0],
                    h_attn_ck.dims()[1],
                    h_attn_ck.dims()[2],
                );
                let n_flat = layer
                    .moe_norm
                    .forward(&h_attn_ck)
                    .map_err(map_nn)?
                    .reshape([b * s, d])
                    .map_err(map_ag)?;
                let router_logits = layer.router.forward(&n_flat).map_err(map_nn)?;
                let w1_v: Vec<Variable<B>> = layer.experts_w1.iter().map(Parameter::var).collect();
                let w2_v: Vec<Variable<B>> = layer.experts_w2.iter().map(Parameter::var).collect();
                let moe = moe_grouped_ffn(&n_flat, &router_logits, &w1_v, &w2_v, layer.top_k)
                    .map_err(map_ag)?;
                let out = h_attn_ck
                    .add(&moe.output.reshape([b, s, d]).map_err(map_ag)?)
                    .map_err(map_ag)?;
                (out, moe.aux_loss)
            } else {
                layer.forward(&h)?
            };
            h = next_h;
            total_aux = total_aux.add(&aux).map_err(map_ag)?;
        }
        let hidden_states = self.norm.forward(&h).map_err(map_nn)?;
        let logits = self.lm_head.forward(&hidden_states).map_err(map_nn)?;
        Ok(MoeLmForwardOutput {
            logits,
            hidden_states,
            aux_loss: total_aux,
        })
    }

    /// Computes causal next-token cross-entropy loss plus `aux_loss_coef * aux_loss`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn causal_lm_loss(
        &self,
        input_ids: &Tensor<B>,
        target_ids: &Tensor<B>,
    ) -> Result<(Variable<B>, Variable<B>, MoeLmForwardOutput<B>)> {
        let map_ag = |e: tensa_autograd::AutogradError| LmTrainError::Config(e.to_string());
        let map_t = |e: tensa_tensor::TensorError| LmTrainError::Config(e.to_string());
        let out = self.forward(input_ids)?;
        let v = self.cfg.vocab_size;
        let flat_logits = out
            .logits
            .reshape([target_ids.numel(), v])
            .map_err(map_ag)?;
        let flat_targets = target_ids.reshape([target_ids.numel()]).map_err(map_t)?;
        let ce = flat_logits
            .cross_entropy_logits(&flat_targets)
            .map_err(map_ag)?;
        let total = ce
            .add(
                &out.aux_loss
                    .mul_scalar(self.cfg.aux_loss_coef)
                    .map_err(map_ag)?,
            )
            .map_err(map_ag)?;
        Ok((total, ce, out))
    }
}

impl<B: PrimBackend> Module<B> for MoeCausalLm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.embed_tokens
            .named_parameters(&join_prefix(prefix, "embed_tokens"), out);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.named_parameters(&join_prefix(prefix, &format!("layers.{i}")), out);
        }
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.lm_head
            .named_parameters(&join_prefix(prefix, "lm_head"), out);
    }
}

/// Trainable DoRA (Weight-Decomposed Low-Rank Adaptation) wrapper freezing `w_base` while training
/// `lora_a`, `lora_b`, and per-row `magnitude` (`clade:DES-497`, M4-PR1).
#[derive(Debug, Clone)]
pub struct DoraLinearLayer<B: PrimBackend> {
    /// Frozen base weight `[out_features, in_features]`.
    pub w_base: Parameter<B>,
    /// Trainable LoRA A matrix `[rank, in_features]`.
    pub lora_a: Parameter<B>,
    /// Trainable LoRA B matrix `[out_features, rank]`.
    pub lora_b: Parameter<B>,
    /// Trainable per-row magnitude vector `[out_features, 1]`.
    pub magnitude: Parameter<B>,
    /// Scaling factor `alpha / rank`.
    pub scaling: f32,
}

impl<B: PrimBackend> DoraLinearLayer<B> {
    /// Wraps a base weight tensor with DoRA rank-`r` adapters (initializes `magnitude =
    /// ||W_base||_row` and `lora_b = 0` so step 0 reproduces `W_base` identically!).
    ///
    /// # Errors
    /// Propagates allocation/shape errors.
    pub fn from_base_weight(base_weight: Tensor<B>, rank: usize, alpha: f32) -> Result<Self> {
        let map_t = |e: tensa_tensor::TensorError| LmTrainError::Config(e.to_string());
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let (out_f, in_f) = (base_weight.dims()[0], base_weight.dims()[1]);
        let dev = base_weight.device();
        let row_norm = base_weight
            .square()
            .map_err(map_t)?
            .sum_dim(1, true)
            .map_err(map_t)?
            .add_scalar(1e-8)
            .map_err(map_t)?
            .sqrt()
            .map_err(map_t)?;
        let lora_a = init::kaiming_uniform(dev, [rank, in_f], 5.0_f32.sqrt()).map_err(map_nn)?;
        let lora_b = init::zeros(dev, [out_f, rank]).map_err(map_nn)?;
        Ok(Self {
            w_base: Parameter::with_requires_grad(base_weight, false),
            lora_a: Parameter::new(lora_a),
            lora_b: Parameter::new(lora_b),
            magnitude: Parameter::new(row_norm),
            scaling: alpha / (rank.max(1) as f32),
        })
    }

    /// Forward pass through [`dora_linear`].
    ///
    /// # Errors
    /// Propagates autograd errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        dora_linear(
            x,
            &self.w_base.var(),
            &self.lora_a.var(),
            &self.lora_b.var(),
            &self.magnitude.var(),
            self.scaling,
            None,
            1e-8,
        )
        .map_err(|e| LmTrainError::Config(e.to_string()))
    }
}

impl<B: PrimBackend> Module<B> for DoraLinearLayer<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "w_base"), self.w_base.clone());
        out.insert(join_prefix(prefix, "lora_a"), self.lora_a.clone());
        out.insert(join_prefix(prefix, "lora_b"), self.lora_b.clone());
        out.insert(join_prefix(prefix, "magnitude"), self.magnitude.clone());
    }
}

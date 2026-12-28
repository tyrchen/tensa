//! Nemotron-H Hybrid Trainable Backbone (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2).
//!
//! Executes the exact `hybrid_override_pattern` (`M` / `E` / `*` / `-`) with zero host sync:
//! - `'M'`: Mamba-2 mixer (`mamba2_conv1d_silu` + `mamba2_chunked_ssd` +
//!   `mamba2_grouped_rmsnorm_gated`
//!   + `out_proj`)
//! - `'E'`: Zero-Sync `ReLU^2` Grouped-MoE (`grouped_moe_ffn` with [`MoeActivation::Relu2`]) +
//!   Switch Aux Load-Balance Loss & Router Z-Loss
//! - `'*'`: NoPE Grouped-Query Self-Attention (causal GQA with zero positional rotation)
//! - `'-'`: Dense `ReLU^2` MLP
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use tensa_autograd::{
    MoeActivation, Variable, grouped_moe_ffn, mamba2_chunked_ssd, mamba2_conv1d_silu,
    mamba2_grouped_rmsnorm_gated, rms_norm, sdpa_general,
};
use tensa_nn::{Embedding, Linear, Module, Parameter, init};
use tensa_ops::{SharedMamba2BwdOps, SharedMoeTrainOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::error::{LmTrainError, Result};

/// Typed layer block kind parsed from Nemotron-H `hybrid_override_pattern`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronBlockKind {
    /// Mamba-2 selective state-space mixer (`'M'`).
    Mamba,
    /// Sparse `ReLU^2` Grouped-MoE (`'E'`).
    Moe,
    /// NoPE Grouped-Query Causal Attention (`'*'`).
    Attention,
    /// Dense `ReLU^2` MLP (`'-'`).
    Mlp,
}

/// Configuration for a trainable Nemotron-H hybrid Causal LM.
#[derive(Debug, Clone)]
pub struct NemotronTrainConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Model hidden width `D`.
    pub hidden_size: usize,
    /// Ordered hybrid pattern (`"ME*-"` etc.).
    pub hybrid_override_pattern: String,
    /// Mamba-2 head count `H`.
    pub mamba_num_heads: usize,
    /// Mamba-2 per-head dimension `P`.
    pub mamba_head_dim: usize,
    /// Mamba-2 B/C group count `G` (`H % G == 0`).
    pub mamba_n_groups: usize,
    /// Mamba-2 state size `N`.
    pub ssm_state_size: usize,
    /// Mamba-2 causal conv kernel width (`4`).
    pub conv_kernel: usize,
    /// NoPE attention query heads.
    pub num_attention_heads: usize,
    /// NoPE attention KV heads.
    pub num_key_value_heads: usize,
    /// NoPE attention head dimension.
    pub head_dim: usize,
    /// Dense MLP intermediate size.
    pub intermediate_size: usize,
    /// MoE expert count.
    pub num_experts: usize,
    /// MoE top-K active experts per token.
    pub top_k: usize,
    /// MoE expert intermediate size.
    pub moe_intermediate_size: usize,
    /// Switch auxiliary load-balance loss weight.
    pub aux_loss_coef: f32,
    /// Router Z-loss weight.
    pub z_loss_coef: f32,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f32,
}

impl NemotronTrainConfig {
    /// Parses `hybrid_override_pattern` into validated [`NemotronBlockKind`] layers.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on empty or unknown pattern characters.
    pub fn parse_schedule(&self) -> Result<Vec<NemotronBlockKind>> {
        if self.hybrid_override_pattern.is_empty() {
            return Err(LmTrainError::Config(
                "hybrid_override_pattern must not be empty".to_owned(),
            ));
        }
        self.hybrid_override_pattern
            .chars()
            .map(|ch| match ch {
                'M' => Ok(NemotronBlockKind::Mamba),
                'E' => Ok(NemotronBlockKind::Moe),
                '*' => Ok(NemotronBlockKind::Attention),
                '-' => Ok(NemotronBlockKind::Mlp),
                other => Err(LmTrainError::Config(format!(
                    "unsupported Nemotron-H pattern symbol `{other}` (expected M, E, *, -)"
                ))),
            })
            .collect()
    }
}

#[derive(Debug)]
struct Mamba2TrainBlock<B: PrimBackend + TrainBackend> {
    norm: Parameter<B>,
    in_proj: Linear<B>,
    conv_w: Parameter<B>,
    conv_b: Parameter<B>,
    a_log: Parameter<B>,
    d_skip: Parameter<B>,
    dt_bias: Parameter<B>,
    out_norm_w: Parameter<B>,
    out_proj: Linear<B>,
}

#[derive(Debug)]
struct Relu2MoeTrainBlock<B: PrimBackend + TrainBackend> {
    norm: Parameter<B>,
    router: Linear<B>,
    w_up: Parameter<B>,
    w_down: Parameter<B>,
}

#[derive(Debug)]
struct NopeAttnTrainBlock<B: PrimBackend + TrainBackend> {
    norm: Parameter<B>,
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    o_proj: Linear<B>,
}

#[derive(Debug)]
struct Relu2MlpTrainBlock<B: PrimBackend + TrainBackend> {
    norm: Parameter<B>,
    up_proj: Linear<B>,
    down_proj: Linear<B>,
}

#[derive(Debug)]
enum NemotronLayer<B: PrimBackend + TrainBackend> {
    Mamba(Mamba2TrainBlock<B>),
    Moe(Relu2MoeTrainBlock<B>),
    Attention(NopeAttnTrainBlock<B>),
    Mlp(Relu2MlpTrainBlock<B>),
}

/// Complete trainable Nemotron-H hybrid Causal LM (`M`/`E`/`*`/`-`).
#[derive(Debug)]
pub struct NemotronTrainModel<B: PrimBackend + TrainBackend> {
    cfg: NemotronTrainConfig,
    m2_ops: Arc<SharedMamba2BwdOps<B>>,
    moe_ops: Arc<SharedMoeTrainOps<B>>,
    /// Token embedding `[V, D]`.
    pub embed_tokens: Embedding<B>,
    layers: Vec<NemotronLayer<B>>,
    /// Final RMSNorm `[D]`.
    pub final_norm: Parameter<B>,
    /// Output LM head `[V, D]`.
    pub lm_head: Linear<B>,
}

impl<B: PrimBackend + TrainBackend> NemotronTrainModel<B> {
    /// Constructs a freshly initialized trainable [`NemotronTrainModel`].
    ///
    /// # Errors
    /// Propagates pattern validation, kernel loading, or allocation errors.
    pub fn new(dev: &Device<B>, cfg: NemotronTrainConfig) -> Result<Self> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let schedule = cfg.parse_schedule()?;
        if cfg.hidden_size == 0 || cfg.vocab_size == 0 {
            return Err(LmTrainError::Config(
                "NemotronTrainConfig hidden_size and vocab_size must be > 0".to_owned(),
            ));
        }
        if schedule.contains(&NemotronBlockKind::Mamba)
            && (cfg.mamba_n_groups == 0
                || !cfg.mamba_num_heads.is_multiple_of(cfg.mamba_n_groups)
                || cfg.mamba_head_dim == 0
                || cfg.ssm_state_size == 0
                || cfg.conv_kernel == 0)
        {
            return Err(LmTrainError::Config(
                "NemotronTrainConfig invalid Mamba-2 parameters".to_owned(),
            ));
        }
        if schedule.contains(&NemotronBlockKind::Attention)
            && (cfg.num_key_value_heads == 0
                || !cfg
                    .num_attention_heads
                    .is_multiple_of(cfg.num_key_value_heads)
                || cfg.head_dim == 0)
        {
            return Err(LmTrainError::Config(
                "NemotronTrainConfig invalid NoPE attention parameters".to_owned(),
            ));
        }
        if schedule.contains(&NemotronBlockKind::Moe)
            && (cfg.num_experts == 0 || cfg.top_k == 0 || cfg.top_k > cfg.num_experts)
        {
            return Err(LmTrainError::Config(
                "NemotronTrainConfig invalid MoE expert/top_k parameters".to_owned(),
            ));
        }
        let m2_ops = Arc::new(dev.backend().load_mamba2_bwd_ops()?);
        let moe_ops = Arc::new(dev.backend().load_moe_train_ops()?);
        let d = cfg.hidden_size;
        let d_inner = cfg.mamba_num_heads * cfg.mamba_head_dim;
        let conv_dim = d_inner + 2 * cfg.mamba_n_groups * cfg.ssm_state_size;
        let in_proj_dim = d_inner + conv_dim + cfg.mamba_num_heads;
        let ones = |n: usize| -> Result<Parameter<B>> {
            Ok(Parameter::new(Tensor::ones(
                dev,
                [n],
                tensa_core::DType::F32,
            )?))
        };

        let mut layers = Vec::with_capacity(schedule.len());
        for kind in schedule {
            match kind {
                NemotronBlockKind::Mamba => {
                    let conv_w = Parameter::new(
                        init::kaiming_uniform(dev, [conv_dim, cfg.conv_kernel], 5.0_f32.sqrt())
                            .map_err(map_nn)?,
                    );
                    let conv_b =
                        Parameter::new(Tensor::zeros(dev, [conv_dim], tensa_core::DType::F32)?);
                    let a_log = Parameter::new(Tensor::zeros(
                        dev,
                        [cfg.mamba_num_heads, cfg.ssm_state_size],
                        tensa_core::DType::F32,
                    )?);
                    let d_skip = ones(cfg.mamba_num_heads)?;
                    let dt_bias = Parameter::new(Tensor::zeros(
                        dev,
                        [cfg.mamba_num_heads],
                        tensa_core::DType::F32,
                    )?);
                    layers.push(NemotronLayer::Mamba(Mamba2TrainBlock {
                        norm: ones(d)?,
                        in_proj: Linear::new(dev, d, in_proj_dim, false).map_err(map_nn)?,
                        conv_w,
                        conv_b,
                        a_log,
                        d_skip,
                        dt_bias,
                        out_norm_w: ones(d_inner)?,
                        out_proj: Linear::new(dev, d_inner, d, false).map_err(map_nn)?,
                    }));
                }
                NemotronBlockKind::Moe => {
                    let w_up = Parameter::new(
                        init::kaiming_uniform(
                            dev,
                            [cfg.num_experts, cfg.moe_intermediate_size, d],
                            5.0_f32.sqrt(),
                        )
                        .map_err(map_nn)?,
                    );
                    let w_down = Parameter::new(
                        init::kaiming_uniform(
                            dev,
                            [cfg.num_experts, d, cfg.moe_intermediate_size],
                            5.0_f32.sqrt(),
                        )
                        .map_err(map_nn)?,
                    );
                    layers.push(NemotronLayer::Moe(Relu2MoeTrainBlock {
                        norm: ones(d)?,
                        router: Linear::new(dev, d, cfg.num_experts, false).map_err(map_nn)?,
                        w_up,
                        w_down,
                    }));
                }
                NemotronBlockKind::Attention => {
                    let q_dim = cfg.num_attention_heads * cfg.head_dim;
                    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                    layers.push(NemotronLayer::Attention(NopeAttnTrainBlock {
                        norm: ones(d)?,
                        q_proj: Linear::new(dev, d, q_dim, false).map_err(map_nn)?,
                        k_proj: Linear::new(dev, d, kv_dim, false).map_err(map_nn)?,
                        v_proj: Linear::new(dev, d, kv_dim, false).map_err(map_nn)?,
                        o_proj: Linear::new(dev, q_dim, d, false).map_err(map_nn)?,
                    }));
                }
                NemotronBlockKind::Mlp => {
                    layers.push(NemotronLayer::Mlp(Relu2MlpTrainBlock {
                        norm: ones(d)?,
                        up_proj: Linear::new(dev, d, cfg.intermediate_size, false)
                            .map_err(map_nn)?,
                        down_proj: Linear::new(dev, cfg.intermediate_size, d, false)
                            .map_err(map_nn)?,
                    }));
                }
            }
        }

        Ok(Self {
            embed_tokens: Embedding::new(dev, cfg.vocab_size, d).map_err(map_nn)?,
            final_norm: ones(d)?,
            lm_head: Linear::new(dev, d, cfg.vocab_size, false).map_err(map_nn)?,
            cfg,
            m2_ops,
            moe_ops,
            layers,
        })
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &NemotronTrainConfig {
        &self.cfg
    }

    /// Runs the full hybrid stack returning `(logits [B, S, V], aux_z_loss_total [1])`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    pub fn forward_with_aux(&self, input_ids: &Tensor<B>) -> Result<(Variable<B>, Variable<B>)> {
        let map_nn = |e: tensa_nn::NnError| LmTrainError::Config(e.to_string());
        let (bs, seq_len) = (input_ids.dims()[0], input_ids.dims()[1]);
        let d = self.cfg.hidden_size;
        let d_inner = self.cfg.mamba_num_heads * self.cfg.mamba_head_dim;
        let ng = self.cfg.mamba_n_groups;
        let ns = self.cfg.ssm_state_size;
        let conv_dim = d_inner + 2 * ng * ns;

        let mut h = self.embed_tokens.forward(input_ids).map_err(map_nn)?;
        let mut reg_loss =
            Variable::constant(Tensor::zeros(h.device(), [1], tensa_core::DType::F32)?);

        for layer in &self.layers {
            match layer {
                NemotronLayer::Mamba(blk) => {
                    let hn = rms_norm(&h, Some(&blk.norm.var()), self.cfg.rms_norm_eps)?;
                    let proj = blk.in_proj.forward(&hn).map_err(map_nn)?;
                    let z = proj.narrow(2, 0, d_inner)?;
                    let xbc_in = proj.narrow(2, d_inner, conv_dim)?;
                    let dt_raw = proj.narrow(2, d_inner + conv_dim, self.cfg.mamba_num_heads)?;

                    let xbc = mamba2_conv1d_silu(
                        Arc::clone(&self.m2_ops),
                        &xbc_in,
                        &blk.conv_w.var(),
                        Some(&blk.conv_b.var()),
                    )?;
                    let u = xbc.narrow(2, 0, d_inner)?.reshape([
                        bs,
                        seq_len,
                        self.cfg.mamba_num_heads,
                        self.cfg.mamba_head_dim,
                    ])?;
                    let b_mat = xbc
                        .narrow(2, d_inner, ng * ns)?
                        .reshape([bs, seq_len, ng, ns])?;
                    let c_mat = xbc
                        .narrow(2, d_inner + ng * ns, ng * ns)?
                        .reshape([bs, seq_len, ng, ns])?;

                    // Numerically stable softplus: relu(x) + log(1 + exp(-|x|))
                    let dt_pre = dt_raw.add(&blk.dt_bias.var().unsqueeze(0)?.unsqueeze(0)?)?;
                    let dt = dt_pre
                        .relu()?
                        .add(&dt_pre.abs()?.neg()?.exp()?.add_scalar(1.0)?.log()?)?;
                    let a_neg = blk.a_log.var().exp()?.neg()?;

                    let y_ssd = mamba2_chunked_ssd(
                        Arc::clone(&self.m2_ops),
                        &u,
                        &dt,
                        &a_neg,
                        &b_mat,
                        &c_mat,
                        &blk.d_skip.var(),
                        16,
                    )?
                    .reshape([bs, seq_len, d_inner])?;

                    let y_norm = mamba2_grouped_rmsnorm_gated(
                        Arc::clone(&self.m2_ops),
                        &y_ssd,
                        &z,
                        &blk.out_norm_w.var(),
                        ng,
                        self.cfg.rms_norm_eps,
                    )?;
                    let out = blk.out_proj.forward(&y_norm).map_err(map_nn)?;
                    h = h.add(&out)?;
                }
                NemotronLayer::Moe(blk) => {
                    let hn = rms_norm(&h, Some(&blk.norm.var()), self.cfg.rms_norm_eps)?;
                    let flat = hn.reshape([bs * seq_len, d])?;
                    let r_logits = blk.router.forward(&flat).map_err(map_nn)?;
                    let moe_out = grouped_moe_ffn(
                        Arc::clone(&self.moe_ops),
                        &flat,
                        &r_logits,
                        None,
                        &blk.w_up.var(),
                        &blk.w_down.var(),
                        self.cfg.top_k,
                        true,
                        MoeActivation::Relu2,
                    )?;
                    h = h.add(&moe_out.output.reshape([bs, seq_len, d])?)?;
                    reg_loss = reg_loss
                        .add(&moe_out.aux_loss.mul_scalar(self.cfg.aux_loss_coef)?)?
                        .add(&moe_out.z_loss.mul_scalar(self.cfg.z_loss_coef)?)?;
                }
                NemotronLayer::Attention(blk) => {
                    let hn = rms_norm(&h, Some(&blk.norm.var()), self.cfg.rms_norm_eps)?;
                    let (hq, hkv, hd) = (
                        self.cfg.num_attention_heads,
                        self.cfg.num_key_value_heads,
                        self.cfg.head_dim,
                    );
                    // NoPE GQA: no rotary embedding applied
                    let q = blk
                        .q_proj
                        .forward(&hn)
                        .map_err(map_nn)?
                        .reshape([bs, seq_len, hq, hd])?
                        .transpose(1, 2)?;
                    let k = blk
                        .k_proj
                        .forward(&hn)
                        .map_err(map_nn)?
                        .reshape([bs, seq_len, hkv, hd])?
                        .transpose(1, 2)?;
                    let v = blk
                        .v_proj
                        .forward(&hn)
                        .map_err(map_nn)?
                        .reshape([bs, seq_len, hkv, hd])?
                        .transpose(1, 2)?;
                    let (ka, va) = if hq == hkv {
                        (k, v)
                    } else {
                        let rep = hq / hkv;
                        let ku = k.unsqueeze(2)?;
                        let vu = v.unsqueeze(2)?;
                        let k_refs: Vec<&Variable<B>> = vec![&ku; rep];
                        let v_refs: Vec<&Variable<B>> = vec![&vu; rep];
                        (
                            Variable::cat(&k_refs, 2)?.reshape([bs, hq, seq_len, hd])?,
                            Variable::cat(&v_refs, 2)?.reshape([bs, hq, seq_len, hd])?,
                        )
                    };
                    let scale = (hd as f32).sqrt().recip();
                    let attn = sdpa_general(&q, &ka, &va, None, true, Some(scale))?
                        .transpose(1, 2)?
                        .reshape([bs, seq_len, hq * hd])?;
                    h = h.add(&blk.o_proj.forward(&attn).map_err(map_nn)?)?;
                }
                NemotronLayer::Mlp(blk) => {
                    let hn = rms_norm(&h, Some(&blk.norm.var()), self.cfg.rms_norm_eps)?;
                    let act = blk.up_proj.forward(&hn).map_err(map_nn)?.relu()?.square()?;
                    h = h.add(&blk.down_proj.forward(&act).map_err(map_nn)?)?;
                }
            }
        }

        let h_final = rms_norm(&h, Some(&self.final_norm.var()), self.cfg.rms_norm_eps)?;
        let logits = self.lm_head.forward(&h_final).map_err(map_nn)?;
        Ok((logits, reg_loss))
    }

    /// Computes total training loss (`CE + aux_loss + z_loss`).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward_loss(&self, input_ids: &Tensor<B>, targets: &Tensor<B>) -> Result<Variable<B>> {
        let (logits, reg_loss) = self.forward_with_aux(input_ids)?;
        let (bs, s, v) = (logits.dims()[0], logits.dims()[1], logits.dims()[2]);
        let ce = logits
            .reshape([bs * s, v])?
            .cross_entropy_logits(&targets.reshape([bs * s])?)?;
        Ok(ce.add(&reg_loss.sum_all()?)?)
    }

    /// Collects all trainable parameters keyed by deterministic canonical names.
    #[must_use]
    pub fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        self.embed_tokens.named_parameters("embed_tokens", &mut out);
        for (i, layer) in self.layers.iter().enumerate() {
            let p = format!("layers.{i}");
            match layer {
                NemotronLayer::Mamba(b) => {
                    out.insert(format!("{p}.norm"), b.norm.clone());
                    b.in_proj
                        .named_parameters(&format!("{p}.in_proj"), &mut out);
                    out.insert(format!("{p}.conv_w"), b.conv_w.clone());
                    out.insert(format!("{p}.conv_b"), b.conv_b.clone());
                    out.insert(format!("{p}.a_log"), b.a_log.clone());
                    out.insert(format!("{p}.d_skip"), b.d_skip.clone());
                    out.insert(format!("{p}.dt_bias"), b.dt_bias.clone());
                    out.insert(format!("{p}.out_norm_w"), b.out_norm_w.clone());
                    b.out_proj
                        .named_parameters(&format!("{p}.out_proj"), &mut out);
                }
                NemotronLayer::Moe(b) => {
                    out.insert(format!("{p}.norm"), b.norm.clone());
                    b.router.named_parameters(&format!("{p}.router"), &mut out);
                    out.insert(format!("{p}.w_up"), b.w_up.clone());
                    out.insert(format!("{p}.w_down"), b.w_down.clone());
                }
                NemotronLayer::Attention(b) => {
                    out.insert(format!("{p}.norm"), b.norm.clone());
                    b.q_proj.named_parameters(&format!("{p}.q_proj"), &mut out);
                    b.k_proj.named_parameters(&format!("{p}.k_proj"), &mut out);
                    b.v_proj.named_parameters(&format!("{p}.v_proj"), &mut out);
                    b.o_proj.named_parameters(&format!("{p}.o_proj"), &mut out);
                }
                NemotronLayer::Mlp(b) => {
                    out.insert(format!("{p}.norm"), b.norm.clone());
                    b.up_proj
                        .named_parameters(&format!("{p}.up_proj"), &mut out);
                    b.down_proj
                        .named_parameters(&format!("{p}.down_proj"), &mut out);
                }
            }
        }
        out.insert("final_norm".to_owned(), self.final_norm.clone());
        self.lm_head.named_parameters("lm_head", &mut out);
        out
    }
}

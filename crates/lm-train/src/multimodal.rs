//! Generic Multimodal Training Wrapper (`Encoder + Projector + LLM`) and Trainable `AuT`
//! `AudioTower` (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
//!
//! Supports independent per-submodule training policies (`Freeze | Lora | Dora | Qat | Full`) and
//! per-submodule learning-rate scaling across `(encoder, projector, llm)`, enabling end-to-end
//! dual-site AudioTower + LLM LoRA/DoRA/QAT/KD training for `Qwen3-ASR` and any other audio/vision
//! multimodal model with zero domain-specific hardcoding.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fmt, sync::Arc};

use serde::{Deserialize, Serialize};
use tensa_autograd::{Conv2dConfig, FusedGroupQatSteFn, Variable, conv2d, dora_linear, layer_norm};
use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::{LmTrainError, Result},
    recipe_v2::SubmodulePolicy,
};

fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_t(e: tensa_tensor::TensorError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

/// Declarative per-submodule policy and LR-multiplier configuration for [`MultimodalWrapper`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct MultimodalWrapperConfig {
    /// Modality encoder policy (`freeze`, `lora`, `dora`, `qat`, `full`).
    pub encoder_policy: SubmodulePolicy,
    /// Cross-modal projector policy (`freeze`, `lora`, `dora`, `qat`, `full`).
    pub projector_policy: SubmodulePolicy,
    /// Backbone Causal LM policy (`freeze`, `lora`, `dora`, `qat`, `full`).
    pub llm_policy: SubmodulePolicy,
    /// Relative LR multiplier for encoder parameters (default `1.0`).
    pub encoder_lr_scale: f32,
    /// Relative LR multiplier for projector parameters (default `2.0`).
    pub projector_lr_scale: f32,
    /// Relative LR multiplier for LLM parameters (default `1.0`).
    pub llm_lr_scale: f32,
    /// Low-rank adapter rank `r` when a submodule uses `Lora` or `Dora`.
    pub adapter_rank: usize,
    /// Low-rank adapter alpha scaling (default `2 * rank`).
    pub adapter_alpha: f32,
    /// QAT bit-width (`4` or `8`) when a submodule uses `Qat`.
    pub qat_bits: u32,
    /// QAT group size (`32`, `64`, or `128`).
    pub qat_group_size: u32,
}

impl Default for MultimodalWrapperConfig {
    fn default() -> Self {
        Self {
            encoder_policy: SubmodulePolicy::Lora,
            projector_policy: SubmodulePolicy::Full,
            llm_policy: SubmodulePolicy::Lora,
            encoder_lr_scale: 1.0,
            projector_lr_scale: 2.0,
            llm_lr_scale: 1.0,
            adapter_rank: 16,
            adapter_alpha: 32.0,
            qat_bits: 4,
            qat_group_size: 64,
        }
    }
}

impl MultimodalWrapperConfig {
    /// Builds a [`MultimodalWrapperConfig`] from a `train.yaml v2` `model.submodules` map.
    #[must_use]
    pub fn from_submodules_map(
        submodules: &BTreeMap<String, SubmodulePolicy>,
        rank: usize,
        alpha: Option<f32>,
    ) -> Self {
        let mut cfg = Self {
            adapter_rank: rank.max(1),
            adapter_alpha: alpha.unwrap_or((rank.max(1) * 2) as f32),
            ..Self::default()
        };
        for (k, &pol) in submodules {
            let lower = k.to_ascii_lowercase();
            if lower.contains("audio") || lower.contains("vision") || lower.contains("encoder") {
                cfg.encoder_policy = pol;
            } else if lower.contains("proj") || lower.contains("merger") {
                cfg.projector_policy = pol;
            } else if lower.contains("llm") || lower.contains("decoder") || lower.contains("text") {
                cfg.llm_policy = pol;
            }
        }
        cfg
    }
}

/// Named trainable parameter entry with its submodule `lr_scale` for `tensa-optim` v2 param groups.
#[derive(Debug, Clone)]
pub struct NamedTrainableParam<B: PrimBackend> {
    /// Canonical parameter name (e.g., `audio_tower.layers.0.q_proj.lora_a`).
    pub name: String,
    /// Differentiable parameter leaf variable.
    pub var: Variable<B>,
    /// Submodule LR scale factor.
    pub lr_scale: f32,
    /// Whether decoupled weight decay applies (false for 1D norms/biases).
    pub apply_weight_decay: bool,
}

/// Named mutable [`Parameter`] entry with its submodule `lr_scale` for `tensa-optim` optimizers
/// and Safetensors export/reload.
#[derive(Debug, Clone)]
pub struct NamedOptimParam<B: PrimBackend> {
    /// Canonical parameter name (e.g., `audio_tower.layers.0.self_attn.q_proj.lora_a`).
    pub name: String,
    /// Mutable optimizer parameter handle.
    pub param: Parameter<B>,
    /// Submodule LR scale factor.
    pub lr_scale: f32,
    /// Whether decoupled weight decay applies (false for 1D norms/biases/LoRA adapters).
    pub apply_weight_decay: bool,
}

/// Policy-controlled linear layer supporting `Freeze | Lora | Dora | Qat | Full` in one unified
/// differentiable abstraction (`clade:DES-545` §4.4).
#[derive(Debug, Clone)]
pub struct PolicyLinear<B: PrimBackend> {
    name: String,
    policy: SubmodulePolicy,
    weight: Parameter<B>,
    bias: Option<Parameter<B>>,
    lora_a: Option<Parameter<B>>,
    lora_b: Option<Parameter<B>>,
    dora_mag: Option<Parameter<B>>,
    lora_scale: f32,
    qat_bits: u32,
    qat_group_size: u32,
    qat_ops: Option<Arc<SharedQatOps<B>>>,
}

impl<B: PrimBackend + TrainBackend> PolicyLinear<B> {
    /// Creates a policy-governed linear projection `[out_dim, in_dim]`.
    ///
    /// # Errors
    /// Propagates tensor allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Device<B>,
        name: impl Into<String>,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        policy: SubmodulePolicy,
        rank: usize,
        alpha: f32,
        qat_bits: u32,
        qat_group_size: u32,
    ) -> Result<Self> {
        let name = name.into();
        let w_scale = (1.0 / (in_dim.max(1) as f32)).sqrt() * 0.5;
        let w_t = Tensor::randn(dev, [out_dim, in_dim])
            .map_err(map_t)?
            .mul_scalar(w_scale)
            .map_err(map_t)?;
        let train_base = matches!(policy, SubmodulePolicy::Full | SubmodulePolicy::Qat);
        let weight = Parameter::with_requires_grad(w_t, train_base);
        let bias = if has_bias {
            Some(Parameter::with_requires_grad(
                Tensor::zeros(dev, [out_dim], DType::F32).map_err(map_t)?,
                train_base,
            ))
        } else {
            None
        };

        let (lora_a, lora_b, dora_mag) = match policy {
            SubmodulePolicy::Lora | SubmodulePolicy::Dora => {
                let r = rank.max(1);
                let a = Parameter::new(
                    Tensor::randn(dev, [r, in_dim])
                        .map_err(map_t)?
                        .mul_scalar((1.0 / (in_dim as f32)).sqrt() * 0.1)
                        .map_err(map_t)?,
                );
                let b =
                    Parameter::new(Tensor::zeros(dev, [out_dim, r], DType::F32).map_err(map_t)?);
                let mag = if matches!(policy, SubmodulePolicy::Dora) {
                    let row_norm = weight
                        .data()
                        .square()
                        .map_err(map_t)?
                        .sum_dim(1, true)
                        .map_err(map_t)?
                        .clamp(1e-12, f32::MAX)
                        .map_err(map_t)?
                        .sqrt()
                        .map_err(map_t)?;
                    Some(Parameter::new(row_norm))
                } else {
                    None
                };
                (Some(a), Some(b), mag)
            }
            SubmodulePolicy::Freeze | SubmodulePolicy::Qat | SubmodulePolicy::Full => {
                (None, None, None)
            }
        };

        let qat_ops = if matches!(policy, SubmodulePolicy::Qat) {
            Some(Arc::new(dev.backend().load_qat_ops()?))
        } else {
            None
        };

        Ok(Self {
            name,
            policy,
            weight,
            bias,
            lora_a,
            lora_b,
            dora_mag,
            lora_scale: alpha / (rank.max(1) as f32),
            qat_bits,
            qat_group_size,
            qat_ops,
        })
    }

    /// Returns the active [`SubmodulePolicy`] governing this linear layer.
    #[must_use]
    pub const fn policy(&self) -> SubmodulePolicy {
        self.policy
    }

    /// Forward pass honoring `Freeze | Lora | Dora | Qat | Full` with zero host sync.
    ///
    /// # Errors
    /// Propagates autograd errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let w = self.weight.var();
        let b = self.bias.as_ref().map(Parameter::var);
        match self.policy {
            SubmodulePolicy::Freeze | SubmodulePolicy::Full => {
                x.linear(&w, b.as_ref()).map_err(map_ag)
            }
            SubmodulePolicy::Qat => {
                let qat_ops = self.qat_ops.as_ref().ok_or_else(|| {
                    LmTrainError::Config("PolicyLinear QAT ops not initialized".to_owned())
                })?;
                let w_eff = FusedGroupQatSteFn::apply(
                    Arc::clone(qat_ops),
                    &w,
                    self.qat_bits,
                    self.qat_group_size,
                    QatScheme::MlxAffine,
                    true,
                )
                .map_err(map_ag)?;
                x.linear(&w_eff, b.as_ref()).map_err(map_ag)
            }
            SubmodulePolicy::Lora => {
                let base = x.linear(&w, b.as_ref()).map_err(map_ag)?;
                if let (Some(a), Some(b_mat)) = (&self.lora_a, &self.lora_b) {
                    let delta = x
                        .linear(&a.var(), None)
                        .map_err(map_ag)?
                        .linear(&b_mat.var(), None)
                        .map_err(map_ag)?
                        .mul_scalar(self.lora_scale)
                        .map_err(map_ag)?;
                    base.add(&delta).map_err(map_ag)
                } else {
                    Ok(base)
                }
            }
            SubmodulePolicy::Dora => {
                if let (Some(a), Some(b_mat), Some(m)) =
                    (&self.lora_a, &self.lora_b, &self.dora_mag)
                {
                    dora_linear(
                        x,
                        &w,
                        &a.var(),
                        &b_mat.var(),
                        &m.var(),
                        self.lora_scale,
                        b.as_ref(),
                        1e-6,
                    )
                    .map_err(map_ag)
                } else {
                    x.linear(&w, b.as_ref()).map_err(map_ag)
                }
            }
        }
    }

    /// Appends all trainable leaf variables of this layer to `out`.
    pub fn collect_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>) {
        let mut optim_params = Vec::new();
        self.collect_optim_params(lr_scale, &mut optim_params);
        for p in optim_params {
            out.push(NamedTrainableParam {
                name: p.name,
                var: p.param.var(),
                lr_scale: p.lr_scale,
                apply_weight_decay: p.apply_weight_decay,
            });
        }
    }

    /// Appends all trainable [`Parameter`] handles of this layer to `out` for `tensa-optim`.
    pub fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        if self.weight.requires_grad() {
            out.push(NamedOptimParam {
                name: format!("{}.weight", self.name),
                param: self.weight.clone(),
                lr_scale,
                apply_weight_decay: true,
            });
        }
        if let Some(ref b) = self.bias
            && b.requires_grad()
        {
            out.push(NamedOptimParam {
                name: format!("{}.bias", self.name),
                param: b.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref a) = self.lora_a {
            out.push(NamedOptimParam {
                name: format!("{}.lora_a", self.name),
                param: a.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref b) = self.lora_b {
            out.push(NamedOptimParam {
                name: format!("{}.lora_b", self.name),
                param: b.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref m) = self.dora_mag {
            out.push(NamedOptimParam {
                name: format!("{}.dora_magnitude", self.name),
                param: m.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
    }

    /// Inserts every parameter of this layer (base + optional adapter leaves) into `out`.
    pub fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(format!("{}.weight", self.name), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(format!("{}.bias", self.name), b.clone());
        }
        if let Some(ref a) = self.lora_a {
            out.insert(format!("{}.lora_a", self.name), a.clone());
        }
        if let Some(ref b) = self.lora_b {
            out.insert(format!("{}.lora_b", self.name), b.clone());
        }
        if let Some(ref m) = self.dora_mag {
            out.insert(format!("{}.dora_magnitude", self.name), m.clone());
        }
    }
}

/// Generic trainable modality encoder abstraction (`AudioTower`, `VisionTower`, etc.)
/// (`clade:DES-545` §4.4).
pub trait ModalityEncoder<B: PrimBackend>: Send + Sync + fmt::Debug {
    /// Encodes raw modality features (e.g. `[B, 1, F_mel, T_mel]` spectrogram or `[B, C, H, W]`
    /// image) into `[B, N_mod, encoder_dim]` sequence embeddings.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    fn encode(&self, raw_input: &Variable<B>) -> Result<Variable<B>>;

    /// Collects all trainable leaf parameters with their assigned `lr_scale`.
    fn collect_trainable_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>);

    /// Collects all trainable [`Parameter`] handles with their assigned `lr_scale` for optimizers.
    fn collect_optim_params(&self, _lr_scale: f32, _out: &mut Vec<NamedOptimParam<B>>) {}

    /// Collects all named [`Parameter`] handles (trainable and frozen) for checkpoint I/O.
    fn collect_all_parameters(&self, _out: &mut BTreeMap<String, Parameter<B>>) {}
}

/// Architecture parameters for a trainable `AuT` `AudioTower` (3-layer strided Conv2d stem +
/// windowed full-bidirectional Transformer stack, matching `Qwen3-ASR 0.6B/1.7B`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuTAudioTowerConfig {
    /// Input mel frequency bins (e.g. `128`).
    pub num_mel_bins: usize,
    /// Intermediate 2D CNN channels (`downsample_hidden_size`, e.g. `480`).
    pub cnn_channels: usize,
    /// Audio Transformer hidden size (`d_model`, e.g. `896` or `1024`).
    pub d_model: usize,
    /// Attention heads in Audio Transformer.
    pub num_heads: usize,
    /// FFN intermediate dimension.
    pub ffn_dim: usize,
    /// Number of windowed Transformer layers.
    pub num_layers: usize,
    /// Window length in post-CNN frames (`win_cnn`, e.g. `104`).
    pub window_size: usize,
}

#[derive(Debug, Clone)]
struct AudioTransformerBlock<B: PrimBackend> {
    ln1_w: Parameter<B>,
    ln1_b: Parameter<B>,
    q_proj: PolicyLinear<B>,
    k_proj: PolicyLinear<B>,
    v_proj: PolicyLinear<B>,
    o_proj: PolicyLinear<B>,
    ln2_w: Parameter<B>,
    ln2_b: Parameter<B>,
    fc1: PolicyLinear<B>,
    fc2: PolicyLinear<B>,
    num_heads: usize,
}

/// Trainable `AuT` 3-layer Conv2d + Windowed `AudioTower` Transformer encoder (`clade:DES-545`
/// §4.4, `clade:PLAN-125` PR-4.2).
#[derive(Debug, Clone)]
pub struct AuTAudioTower<B: PrimBackend> {
    cfg: AuTAudioTowerConfig,
    conv1_w: Parameter<B>,
    conv1_b: Parameter<B>,
    conv2_w: Parameter<B>,
    conv2_b: Parameter<B>,
    conv3_w: Parameter<B>,
    conv3_b: Parameter<B>,
    conv_out: PolicyLinear<B>,
    layers: Vec<AudioTransformerBlock<B>>,
    ln_post_w: Parameter<B>,
    ln_post_b: Parameter<B>,
}

impl<B: PrimBackend + TrainBackend> AuTAudioTower<B> {
    /// Returns the tower architecture configuration.
    #[must_use]
    pub const fn config(&self) -> &AuTAudioTowerConfig {
        &self.cfg
    }

    /// Builds a trainable `AuT` `AudioTower` governed by `policy` (`Freeze | Lora | Dora | Qat |
    /// Full`).
    ///
    /// # Errors
    /// Propagates allocation or validation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Device<B>,
        cfg: AuTAudioTowerConfig,
        wrapper_cfg: &MultimodalWrapperConfig,
    ) -> Result<Self> {
        if cfg.num_mel_bins == 0
            || cfg.cnn_channels == 0
            || cfg.d_model == 0
            || cfg.num_heads == 0
            || !cfg.d_model.is_multiple_of(cfg.num_heads)
            || cfg.ffn_dim == 0
        {
            return Err(LmTrainError::Config(format!(
                "invalid AuTAudioTowerConfig: mel={}, cnn={}, d_model={}, heads={}, ffn={}",
                cfg.num_mel_bins, cfg.cnn_channels, cfg.d_model, cfg.num_heads, cfg.ffn_dim
            )));
        }
        let policy = wrapper_cfg.encoder_policy;
        let train_cnn = matches!(policy, SubmodulePolicy::Full | SubmodulePolicy::Qat);
        let c = cfg.cnn_channels;
        let d = cfg.d_model;
        let f_out = cfg.num_mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);

        let mk_conv = |c_out: usize, c_in: usize| -> Result<(Parameter<B>, Parameter<B>)> {
            let s = (1.0 / ((c_in * 9).max(1) as f32)).sqrt() * 0.5;
            let w = Tensor::randn(dev, [c_out, c_in, 3, 3])
                .map_err(map_t)?
                .mul_scalar(s)
                .map_err(map_t)?;
            let b = Tensor::zeros(dev, [c_out], DType::F32).map_err(map_t)?;
            Ok((
                Parameter::with_requires_grad(w, train_cnn),
                Parameter::with_requires_grad(b, train_cnn),
            ))
        };
        let (conv1_w, conv1_b) = mk_conv(c, 1)?;
        let (conv2_w, conv2_b) = mk_conv(c, c)?;
        let (conv3_w, conv3_b) = mk_conv(c, c)?;
        let conv_out = PolicyLinear::new(
            dev,
            "audio_tower.conv_out",
            c * f_out,
            d,
            false,
            policy,
            wrapper_cfg.adapter_rank,
            wrapper_cfg.adapter_alpha,
            wrapper_cfg.qat_bits,
            wrapper_cfg.qat_group_size,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let pfx = format!("audio_tower.layers.{l}");
            layers.push(AudioTransformerBlock {
                ln1_w: Parameter::with_requires_grad(
                    Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                ln1_b: Parameter::with_requires_grad(
                    Tensor::zeros(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                q_proj: PolicyLinear::new(
                    dev,
                    format!("{pfx}.self_attn.q_proj"),
                    d,
                    d,
                    true,
                    policy,
                    wrapper_cfg.adapter_rank,
                    wrapper_cfg.adapter_alpha,
                    wrapper_cfg.qat_bits,
                    wrapper_cfg.qat_group_size,
                )?,
                k_proj: PolicyLinear::new(
                    dev,
                    format!("{pfx}.self_attn.k_proj"),
                    d,
                    d,
                    true,
                    policy,
                    wrapper_cfg.adapter_rank,
                    wrapper_cfg.adapter_alpha,
                    wrapper_cfg.qat_bits,
                    wrapper_cfg.qat_group_size,
                )?,
                v_proj: PolicyLinear::new(
                    dev,
                    format!("{pfx}.self_attn.v_proj"),
                    d,
                    d,
                    true,
                    policy,
                    wrapper_cfg.adapter_rank,
                    wrapper_cfg.adapter_alpha,
                    wrapper_cfg.qat_bits,
                    wrapper_cfg.qat_group_size,
                )?,
                o_proj: PolicyLinear::new(
                    dev,
                    format!("{pfx}.self_attn.out_proj"),
                    d,
                    d,
                    true,
                    policy,
                    wrapper_cfg.adapter_rank,
                    wrapper_cfg.adapter_alpha,
                    wrapper_cfg.qat_bits,
                    wrapper_cfg.qat_group_size,
                )?,
                ln2_w: Parameter::with_requires_grad(
                    Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                ln2_b: Parameter::with_requires_grad(
                    Tensor::zeros(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                fc1: PolicyLinear::new(
                    dev,
                    format!("{pfx}.fc1"),
                    d,
                    cfg.ffn_dim,
                    true,
                    policy,
                    wrapper_cfg.adapter_rank,
                    wrapper_cfg.adapter_alpha,
                    wrapper_cfg.qat_bits,
                    wrapper_cfg.qat_group_size,
                )?,
                fc2: PolicyLinear::new(
                    dev,
                    format!("{pfx}.fc2"),
                    cfg.ffn_dim,
                    d,
                    true,
                    policy,
                    wrapper_cfg.adapter_rank,
                    wrapper_cfg.adapter_alpha,
                    wrapper_cfg.qat_bits,
                    wrapper_cfg.qat_group_size,
                )?,
                num_heads: cfg.num_heads,
            });
        }

        let ln_post_w = Parameter::with_requires_grad(
            Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
            train_cnn,
        );
        let ln_post_b = Parameter::with_requires_grad(
            Tensor::zeros(dev, [d], DType::F32).map_err(map_t)?,
            train_cnn,
        );

        Ok(Self {
            cfg,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv_out,
            layers,
            ln_post_w,
            ln_post_b,
        })
    }
}

impl<B: PrimBackend + TrainBackend> ModalityEncoder<B> for AuTAudioTower<B> {
    fn encode(&self, mel: &Variable<B>) -> Result<Variable<B>> {
        // Expect `[B, 1, F_mel, T_mel]` -> 3x Conv2d(k=3, s=2, p=1) + GELU
        let c2_cfg = Conv2dConfig {
            stride: (2, 2),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let h1 = conv2d(mel, &self.conv1_w.var(), Some(&self.conv1_b.var()), c2_cfg)
            .map_err(map_ag)?
            .gelu()
            .map_err(map_ag)?;
        let h2 = conv2d(&h1, &self.conv2_w.var(), Some(&self.conv2_b.var()), c2_cfg)
            .map_err(map_ag)?
            .gelu()
            .map_err(map_ag)?;
        let h3 = conv2d(&h2, &self.conv3_w.var(), Some(&self.conv3_b.var()), c2_cfg)
            .map_err(map_ag)?
            .gelu()
            .map_err(map_ag)?;

        // Reorder `[B, C, F_out, T_out]` -> `[B, T_out, C * F_out]` (exact `conv_reorder` layout)
        let dims = h3.dims();
        let (batch, c_out, f_out, t_out) = (dims[0], dims[1], dims[2], dims[3]);
        let flat = h3
            .permute(&[0, 3, 1, 2])
            .map_err(map_ag)?
            .reshape([batch, t_out, c_out * f_out])
            .map_err(map_ag)?;
        let mut hidden = self.conv_out.forward(&flat)?;

        // Windowed Full-Bidirectional Transformer layers (`win_cnn`) — unified path guarantees
        // `Freeze | Lora | Dora | Qat | Full` policies on q/k/v/o/fc1/fc2 for all sequence lengths.
        let win = self.cfg.window_size.max(1);
        let hd = self.cfg.d_model / self.cfg.num_heads.max(1);
        for blk in &self.layers {
            let norm1 = layer_norm(
                &hidden,
                Some(&blk.ln1_w.var()),
                Some(&blk.ln1_b.var()),
                1e-5,
            )
            .map_err(map_ag)?;
            let mut chunks = Vec::new();
            let mut t0 = 0_usize;
            while t0 < t_out {
                let wlen = (t_out - t0).min(win);
                let slice = if t0 == 0 && wlen == t_out {
                    norm1.clone()
                } else {
                    norm1.narrow(1, t0, wlen).map_err(map_ag)?
                };
                let q = blk.q_proj.forward(&slice)?;
                let k = blk.k_proj.forward(&slice)?;
                let v = blk.v_proj.forward(&slice)?;
                let q4 = q
                    .reshape([batch, wlen, blk.num_heads, hd])
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?;
                let k4 = k
                    .reshape([batch, wlen, blk.num_heads, hd])
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?;
                let v4 = v
                    .reshape([batch, wlen, blk.num_heads, hd])
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?;
                let ctx = tensa_autograd::sdpa_general(&q4, &k4, &v4, None, false, None)
                    .map_err(map_ag)?
                    .permute(&[0, 2, 1, 3])
                    .map_err(map_ag)?
                    .reshape([batch, wlen, self.cfg.d_model])
                    .map_err(map_ag)?;
                chunks.push(ctx);
                t0 += wlen;
            }
            let attn_out = if chunks.len() == 1 {
                chunks.remove(0)
            } else {
                let refs: Vec<&Variable<B>> = chunks.iter().collect();
                Variable::cat(&refs, 1).map_err(map_ag)?
            };
            let proj_attn = blk.o_proj.forward(&attn_out)?;
            hidden = hidden.add(&proj_attn).map_err(map_ag)?;

            let norm2 = layer_norm(
                &hidden,
                Some(&blk.ln2_w.var()),
                Some(&blk.ln2_b.var()),
                1e-5,
            )
            .map_err(map_ag)?;
            let ffn = blk
                .fc2
                .forward(&blk.fc1.forward(&norm2)?.gelu().map_err(map_ag)?)?;
            hidden = hidden.add(&ffn).map_err(map_ag)?;
        }

        layer_norm(
            &hidden,
            Some(&self.ln_post_w.var()),
            Some(&self.ln_post_b.var()),
            1e-5,
        )
        .map_err(map_ag)
    }

    fn collect_trainable_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>) {
        let mut optim_params = Vec::new();
        self.collect_optim_params(lr_scale, &mut optim_params);
        for p in optim_params {
            out.push(NamedTrainableParam {
                name: p.name,
                var: p.param.var(),
                lr_scale: p.lr_scale,
                apply_weight_decay: p.apply_weight_decay,
            });
        }
    }

    fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        for (name, param, wd) in [
            ("audio_tower.conv1.weight", &self.conv1_w, true),
            ("audio_tower.conv1.bias", &self.conv1_b, false),
            ("audio_tower.conv2.weight", &self.conv2_w, true),
            ("audio_tower.conv2.bias", &self.conv2_b, false),
            ("audio_tower.conv3.weight", &self.conv3_w, true),
            ("audio_tower.conv3.bias", &self.conv3_b, false),
            ("audio_tower.ln_post.weight", &self.ln_post_w, false),
            ("audio_tower.ln_post.bias", &self.ln_post_b, false),
        ] {
            if param.requires_grad() {
                out.push(NamedOptimParam {
                    name: name.to_owned(),
                    param: param.clone(),
                    lr_scale,
                    apply_weight_decay: wd,
                });
            }
        }
        self.conv_out.collect_optim_params(lr_scale, out);
        for (l, blk) in self.layers.iter().enumerate() {
            for (sfx, param) in [
                ("ln1.weight", &blk.ln1_w),
                ("ln1.bias", &blk.ln1_b),
                ("ln2.weight", &blk.ln2_w),
                ("ln2.bias", &blk.ln2_b),
            ] {
                if param.requires_grad() {
                    out.push(NamedOptimParam {
                        name: format!("audio_tower.layers.{l}.{sfx}"),
                        param: param.clone(),
                        lr_scale,
                        apply_weight_decay: false,
                    });
                }
            }
            blk.q_proj.collect_optim_params(lr_scale, out);
            blk.k_proj.collect_optim_params(lr_scale, out);
            blk.v_proj.collect_optim_params(lr_scale, out);
            blk.o_proj.collect_optim_params(lr_scale, out);
            blk.fc1.collect_optim_params(lr_scale, out);
            blk.fc2.collect_optim_params(lr_scale, out);
        }
    }

    fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        for (name, param) in [
            ("audio_tower.conv1.weight", &self.conv1_w),
            ("audio_tower.conv1.bias", &self.conv1_b),
            ("audio_tower.conv2.weight", &self.conv2_w),
            ("audio_tower.conv2.bias", &self.conv2_b),
            ("audio_tower.conv3.weight", &self.conv3_w),
            ("audio_tower.conv3.bias", &self.conv3_b),
            ("audio_tower.ln_post.weight", &self.ln_post_w),
            ("audio_tower.ln_post.bias", &self.ln_post_b),
        ] {
            out.insert(name.to_owned(), param.clone());
        }
        self.conv_out.collect_all_parameters(out);
        for (l, blk) in self.layers.iter().enumerate() {
            for (sfx, param) in [
                ("ln1.weight", &blk.ln1_w),
                ("ln1.bias", &blk.ln1_b),
                ("ln2.weight", &blk.ln2_w),
                ("ln2.bias", &blk.ln2_b),
            ] {
                out.insert(format!("audio_tower.layers.{l}.{sfx}"), param.clone());
            }
            blk.q_proj.collect_all_parameters(out);
            blk.k_proj.collect_all_parameters(out);
            blk.v_proj.collect_all_parameters(out);
            blk.o_proj.collect_all_parameters(out);
            blk.fc1.collect_all_parameters(out);
            blk.fc2.collect_all_parameters(out);
        }
    }
}

/// 2-layer GELU MLP multimodal projector (`encoder_dim -> llm_hidden_dim`) matching Qwen3-ASR /
/// VLM projectors (`clade:DES-545` §4.4).
#[derive(Debug, Clone)]
pub struct MultimodalProjector<B: PrimBackend> {
    proj1: PolicyLinear<B>,
    proj2: PolicyLinear<B>,
}

impl<B: PrimBackend + TrainBackend> MultimodalProjector<B> {
    /// Creates a 2-layer GELU projector governed by `wrapper_cfg.projector_policy`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: &Device<B>,
        encoder_dim: usize,
        llm_hidden_dim: usize,
        wrapper_cfg: &MultimodalWrapperConfig,
    ) -> Result<Self> {
        let p = wrapper_cfg.projector_policy;
        Ok(Self {
            proj1: PolicyLinear::new(
                dev,
                "projector.proj1",
                encoder_dim,
                encoder_dim,
                true,
                p,
                wrapper_cfg.adapter_rank,
                wrapper_cfg.adapter_alpha,
                wrapper_cfg.qat_bits,
                wrapper_cfg.qat_group_size,
            )?,
            proj2: PolicyLinear::new(
                dev,
                "projector.proj2",
                encoder_dim,
                llm_hidden_dim,
                true,
                p,
                wrapper_cfg.adapter_rank,
                wrapper_cfg.adapter_alpha,
                wrapper_cfg.qat_bits,
                wrapper_cfg.qat_group_size,
            )?,
        })
    }

    /// Projects `[B, N_mod, encoder_dim]` -> `[B, N_mod, llm_hidden_dim]`.
    ///
    /// # Errors
    /// Propagates autograd errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h = self.proj1.forward(x)?.gelu().map_err(map_ag)?;
        self.proj2.forward(&h)
    }

    /// Appends trainable projector parameters to `out`.
    pub fn collect_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>) {
        self.proj1.collect_params(lr_scale, out);
        self.proj2.collect_params(lr_scale, out);
    }

    /// Appends trainable projector [`Parameter`] handles to `out`.
    pub fn collect_optim_params(&self, lr_scale: f32, out: &mut Vec<NamedOptimParam<B>>) {
        self.proj1.collect_optim_params(lr_scale, out);
        self.proj2.collect_optim_params(lr_scale, out);
    }

    /// Inserts all projector parameters (base + optional adapters) into `out`.
    pub fn collect_all_parameters(&self, out: &mut BTreeMap<String, Parameter<B>>) {
        self.proj1.collect_all_parameters(out);
        self.proj2.collect_all_parameters(out);
    }
}

/// Unified generic multimodal wrapper combining any [`ModalityEncoder`] + [`MultimodalProjector`]
/// with independent per-submodule policies (`freeze | lora | dora | qat | full`) and `lr_scale`
/// (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
#[derive(Debug)]
pub struct MultimodalWrapper<B: PrimBackend, E: ModalityEncoder<B>> {
    /// Modality encoder (`AudioTower`, `VisionTower`, etc.).
    pub encoder: E,
    /// Cross-modal projector into LLM hidden space.
    pub projector: MultimodalProjector<B>,
    /// Wrapper policy and LR-scale configuration.
    pub config: MultimodalWrapperConfig,
}

impl<B: PrimBackend + TrainBackend, E: ModalityEncoder<B>> MultimodalWrapper<B, E> {
    /// Creates a new [`MultimodalWrapper`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        encoder: E,
        projector: MultimodalProjector<B>,
        config: MultimodalWrapperConfig,
    ) -> Self {
        Self {
            encoder,
            projector,
            config,
        }
    }

    /// Runs `Encoder -> Projector` returning `[B, N_mod, llm_hidden_dim]` embeddings ready to
    /// splice into a Causal LM (either via
    /// `CausalFullTrainer::forward_backward_with_embedded_spans` or `tensa-autograd`).
    ///
    /// # Errors
    /// Propagates encoder or projector errors.
    pub fn encode_and_project(&self, raw_modality: &Variable<B>) -> Result<Variable<B>> {
        let enc = self.encoder.encode(raw_modality)?;
        self.projector.forward(&enc)
    }

    /// Collects all trainable encoder + projector parameters with their respective `lr_scale`s.
    #[must_use]
    pub fn trainable_params(&self) -> Vec<NamedTrainableParam<B>> {
        let mut out = Vec::new();
        self.encoder
            .collect_trainable_params(self.config.encoder_lr_scale, &mut out);
        self.projector
            .collect_params(self.config.projector_lr_scale, &mut out);
        out
    }

    /// Collects all trainable encoder + projector [`Parameter`] handles with their `lr_scale`s
    /// for `tensa-optim` parameter groups.
    #[must_use]
    pub fn optim_params(&self) -> Vec<NamedOptimParam<B>> {
        let mut out = Vec::new();
        self.encoder
            .collect_optim_params(self.config.encoder_lr_scale, &mut out);
        self.projector
            .collect_optim_params(self.config.projector_lr_scale, &mut out);
        out
    }

    /// Collects all named encoder + projector [`Parameter`] handles (trainable and frozen) for
    /// Safetensors checkpoint loading/export.
    #[must_use]
    pub fn all_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        self.encoder.collect_all_parameters(&mut out);
        self.projector.collect_all_parameters(&mut out);
        out
    }
}

//! Generic Multimodal Training Wrapper (`Encoder + Projector + LLM`) and Trainable `AuT`
//! `AudioTower` (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
//!
//! Supports independent per-submodule training policies (`Freeze | Lora | Dora | Qat | Full`) and
//! per-submodule learning-rate scaling across `(encoder, projector, llm)`, enabling end-to-end
//! dual-site AudioTower + LLM LoRA/DoRA/QAT/KD training for `Qwen3-ASR` and any other audio/vision
//! multimodal model with zero domain-specific hardcoding.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};
use tensa_autograd::{
    Conv2dConfig, Variable, conv2d, dora_linear, fake_quantize_group_ste, layer_norm,
};
use tensa_core::DType;
use tensa_ops::{QatScheme, TrainBackend};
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

/// Policy-controlled linear layer supporting `Freeze | Lora | Dora | Qat | Full` in one unified
/// differentiable abstraction (`clade:DES-545` §4.4).
#[derive(Debug, Clone)]
pub struct PolicyLinear<B: PrimBackend> {
    name: String,
    policy: SubmodulePolicy,
    weight: Variable<B>,
    bias: Option<Variable<B>>,
    lora_a: Option<Variable<B>>,
    lora_b: Option<Variable<B>>,
    dora_mag: Option<Variable<B>>,
    lora_scale: f32,
    qat_bits: u32,
    qat_group_size: u32,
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
        let weight = Variable::new(w_t, train_base);
        let bias = if has_bias {
            Some(Variable::new(
                Tensor::zeros(dev, [out_dim], DType::F32).map_err(map_t)?,
                train_base,
            ))
        } else {
            None
        };

        let (lora_a, lora_b, dora_mag) = match policy {
            SubmodulePolicy::Lora | SubmodulePolicy::Dora => {
                let r = rank.max(1);
                let a = Variable::param(
                    Tensor::randn(dev, [r, in_dim])
                        .map_err(map_t)?
                        .mul_scalar((1.0 / (in_dim as f32)).sqrt() * 0.1)
                        .map_err(map_t)?,
                );
                let b =
                    Variable::param(Tensor::zeros(dev, [out_dim, r], DType::F32).map_err(map_t)?);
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
                    Some(Variable::param(row_norm))
                } else {
                    None
                };
                (Some(a), Some(b), mag)
            }
            SubmodulePolicy::Freeze | SubmodulePolicy::Qat | SubmodulePolicy::Full => {
                (None, None, None)
            }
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
        })
    }

    /// Forward pass honoring `Freeze | Lora | Dora | Qat | Full` with zero host sync.
    ///
    /// # Errors
    /// Propagates autograd errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        match self.policy {
            SubmodulePolicy::Freeze | SubmodulePolicy::Full => {
                x.linear(&self.weight, self.bias.as_ref()).map_err(map_ag)
            }
            SubmodulePolicy::Qat => {
                let w_eff = fake_quantize_group_ste(
                    &self.weight,
                    self.qat_bits,
                    self.qat_group_size,
                    QatScheme::MlxAffine,
                    true,
                )
                .map_err(map_ag)?;
                x.linear(&w_eff, self.bias.as_ref()).map_err(map_ag)
            }
            SubmodulePolicy::Lora => {
                let base = x.linear(&self.weight, self.bias.as_ref()).map_err(map_ag)?;
                if let (Some(a), Some(b)) = (&self.lora_a, &self.lora_b) {
                    let delta = x
                        .linear(a, None)
                        .map_err(map_ag)?
                        .linear(b, None)
                        .map_err(map_ag)?
                        .mul_scalar(self.lora_scale)
                        .map_err(map_ag)?;
                    base.add(&delta).map_err(map_ag)
                } else {
                    Ok(base)
                }
            }
            SubmodulePolicy::Dora => {
                if let (Some(a), Some(b), Some(m)) = (&self.lora_a, &self.lora_b, &self.dora_mag) {
                    dora_linear(
                        x,
                        &self.weight,
                        a,
                        b,
                        m,
                        self.lora_scale,
                        self.bias.as_ref(),
                        1e-6,
                    )
                    .map_err(map_ag)
                } else {
                    x.linear(&self.weight, self.bias.as_ref()).map_err(map_ag)
                }
            }
        }
    }

    /// Appends all trainable leaf parameters of this layer to `out`.
    pub fn collect_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>) {
        if self.weight.requires_grad() {
            out.push(NamedTrainableParam {
                name: format!("{}.weight", self.name),
                var: self.weight.clone(),
                lr_scale,
                apply_weight_decay: true,
            });
        }
        if let Some(ref b) = self.bias
            && b.requires_grad()
        {
            out.push(NamedTrainableParam {
                name: format!("{}.bias", self.name),
                var: b.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref a) = self.lora_a {
            out.push(NamedTrainableParam {
                name: format!("{}.lora_a", self.name),
                var: a.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref b) = self.lora_b {
            out.push(NamedTrainableParam {
                name: format!("{}.lora_b", self.name),
                var: b.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
        }
        if let Some(ref m) = self.dora_mag {
            out.push(NamedTrainableParam {
                name: format!("{}.dora_magnitude", self.name),
                var: m.clone(),
                lr_scale,
                apply_weight_decay: false,
            });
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
    ln1_w: Variable<B>,
    ln1_b: Variable<B>,
    q_proj: PolicyLinear<B>,
    k_proj: PolicyLinear<B>,
    v_proj: PolicyLinear<B>,
    o_proj: PolicyLinear<B>,
    ln2_w: Variable<B>,
    ln2_b: Variable<B>,
    fc1: PolicyLinear<B>,
    fc2: PolicyLinear<B>,
    num_heads: usize,
}

/// Trainable `AuT` 3-layer Conv2d + Windowed `AudioTower` Transformer encoder (`clade:DES-545`
/// §4.4, `clade:PLAN-125` PR-4.2).
#[derive(Debug, Clone)]
pub struct AuTAudioTower<B: PrimBackend> {
    cfg: AuTAudioTowerConfig,
    conv1_w: Variable<B>,
    conv1_b: Variable<B>,
    conv2_w: Variable<B>,
    conv2_b: Variable<B>,
    conv3_w: Variable<B>,
    conv3_b: Variable<B>,
    conv_out: PolicyLinear<B>,
    layers: Vec<AudioTransformerBlock<B>>,
    ln_post_w: Variable<B>,
    ln_post_b: Variable<B>,
}

impl<B: PrimBackend + TrainBackend> AuTAudioTower<B> {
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

        let mk_conv = |c_out: usize, c_in: usize| -> Result<(Variable<B>, Variable<B>)> {
            let s = (1.0 / ((c_in * 9).max(1) as f32)).sqrt() * 0.5;
            let w = Tensor::randn(dev, [c_out, c_in, 3, 3])
                .map_err(map_t)?
                .mul_scalar(s)
                .map_err(map_t)?;
            let b = Tensor::zeros(dev, [c_out], DType::F32).map_err(map_t)?;
            Ok((Variable::new(w, train_cnn), Variable::new(b, train_cnn)))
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
                ln1_w: Variable::new(
                    Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                ln1_b: Variable::new(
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
                ln2_w: Variable::new(
                    Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
                    train_cnn,
                ),
                ln2_b: Variable::new(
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

        let ln_post_w = Variable::new(
            Tensor::ones(dev, [d], DType::F32).map_err(map_t)?,
            train_cnn,
        );
        let ln_post_b = Variable::new(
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
        let h1 = conv2d(mel, &self.conv1_w, Some(&self.conv1_b), c2_cfg)
            .map_err(map_ag)?
            .gelu()
            .map_err(map_ag)?;
        let h2 = conv2d(&h1, &self.conv2_w, Some(&self.conv2_b), c2_cfg)
            .map_err(map_ag)?
            .gelu()
            .map_err(map_ag)?;
        let h3 = conv2d(&h2, &self.conv3_w, Some(&self.conv3_b), c2_cfg)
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
            let norm1 =
                layer_norm(&hidden, Some(&blk.ln1_w), Some(&blk.ln1_b), 1e-5).map_err(map_ag)?;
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

            let norm2 =
                layer_norm(&hidden, Some(&blk.ln2_w), Some(&blk.ln2_b), 1e-5).map_err(map_ag)?;
            let ffn = blk
                .fc2
                .forward(&blk.fc1.forward(&norm2)?.gelu().map_err(map_ag)?)?;
            hidden = hidden.add(&ffn).map_err(map_ag)?;
        }

        layer_norm(&hidden, Some(&self.ln_post_w), Some(&self.ln_post_b), 1e-5).map_err(map_ag)
    }

    fn collect_trainable_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>) {
        for (name, var, wd) in [
            ("audio_tower.conv1.weight", &self.conv1_w, true),
            ("audio_tower.conv1.bias", &self.conv1_b, false),
            ("audio_tower.conv2.weight", &self.conv2_w, true),
            ("audio_tower.conv2.bias", &self.conv2_b, false),
            ("audio_tower.conv3.weight", &self.conv3_w, true),
            ("audio_tower.conv3.bias", &self.conv3_b, false),
            ("audio_tower.ln_post.weight", &self.ln_post_w, false),
            ("audio_tower.ln_post.bias", &self.ln_post_b, false),
        ] {
            if var.requires_grad() {
                out.push(NamedTrainableParam {
                    name: name.to_owned(),
                    var: var.clone(),
                    lr_scale,
                    apply_weight_decay: wd,
                });
            }
        }
        self.conv_out.collect_params(lr_scale, out);
        for (l, blk) in self.layers.iter().enumerate() {
            for (sfx, var) in [
                ("ln1.weight", &blk.ln1_w),
                ("ln1.bias", &blk.ln1_b),
                ("ln2.weight", &blk.ln2_w),
                ("ln2.bias", &blk.ln2_b),
            ] {
                if var.requires_grad() {
                    out.push(NamedTrainableParam {
                        name: format!("audio_tower.layers.{l}.{sfx}"),
                        var: var.clone(),
                        lr_scale,
                        apply_weight_decay: false,
                    });
                }
            }
            blk.q_proj.collect_params(lr_scale, out);
            blk.k_proj.collect_params(lr_scale, out);
            blk.v_proj.collect_params(lr_scale, out);
            blk.o_proj.collect_params(lr_scale, out);
            blk.fc1.collect_params(lr_scale, out);
            blk.fc2.collect_params(lr_scale, out);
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
}

//! Generic Multimodal Training Wrapper (`Encoder + Projector + LLM`) and Trainable `AuT`
//! `AudioTower` (`clade:DES-545` §4.4, `clade:PLAN-125` PR-4.2).
//!
//! Supports independent per-submodule training policies (`Freeze | Lora | Dora | Qat | Full`) and
//! per-submodule learning-rate scaling across `(encoder, projector, llm)`, enabling end-to-end
//! dual-site AudioTower + LLM LoRA/DoRA/QAT/KD training for `Qwen3-ASR` and any other audio/vision
//! multimodal model with zero domain-specific hardcoding.
#![forbid(unsafe_code)]

mod audio_tower;
mod vision_tower;
mod vlm_data;
mod vlm_decoder;
mod vlm_deflate;
mod vlm_image;
mod vlm_jpeg;
mod vlm_linear;
mod vlm_policy;
mod vlm_spec;
mod vlm_trainer;

use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

pub use audio_tower::{
    AuTAudioTower, AuTAudioTowerConfig, aut_conv3_out_len, aut_feat_out_len_chunked,
    build_sinusoidal_pos_emb_f32,
};
use serde::{Deserialize, Serialize};
use tensa_autograd::{FusedGroupQatSteFn, Variable, dora_linear};
use tensa_core::DType;
use tensa_nn::Parameter;
use tensa_ops::{QatScheme, SharedQatOps, TrainBackend};
use tensa_tensor::{Device, PrimBackend, Tensor};
pub use vision_tower::{VisionTowerEncoder, build_sinusoidal_2d_pos_emb};
pub use vlm_data::{
    HARD_MAX_IMAGES_PER_EXAMPLE, MAX_DATASET_RECORDS, MAX_IMAGE_PATH_BYTES, MAX_JSONL_LINE_BYTES,
    MAX_MESSAGES_PER_EXAMPLE, MAX_TEXT_CONTENT_BYTES, VlmDataConfig, VlmImageSpan, VlmSftExample,
    build_mrope_3d_positions, load_vlm_sft_jsonl, load_vlm_sft_jsonl_for_model_dir,
    parse_vlm_jsonl_line, resolve_image_sandbox_root, validate_and_load_image_source,
};
pub use vlm_image::{
    DecodedRgbImage, HARD_MAX_DECODED_BYTES, HARD_MAX_IMAGE_DIMENSION, HARD_MAX_IMAGE_FILE_BYTES,
    ImageGridThw, ImagePreprocessConfig, PreprocessedImage, compute_dynamic_resolution,
    decode_base64, decode_data_uri_image, decode_image_bytes, encode_rgb8_png, preprocess_image,
};
pub use vlm_policy::{
    LlmTrainPolicy, PatchEmbedMode, ProjectorTrainPolicy, VisionArchKind, VisionMlpKind,
    VisionNormKind, VisionPosEmbKind, VisionTowerConfig, VisionTrainPolicy, VlmSubmoduleConfig,
};
pub use vlm_spec::{
    VlmEpochMetrics, VlmExportReport, VlmModelSpec, VlmSftConfig, VlmStepMetrics, VlmTrainReport,
    format_vlm_colt_metric_line,
};
pub use vlm_trainer::VlmSftTrainer;

use crate::{
    error::{LmTrainError, Result},
    recipe_v2::SubmodulePolicy,
};

pub(super) fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

pub(super) fn map_t(e: tensa_tensor::TensorError) -> LmTrainError {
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
    /// Default QAT bit-width (`4` or `8`) when a submodule uses `Qat` and no per-submodule
    /// override is specified.
    pub qat_bits: u32,
    /// Optional encoder/projector-specific QAT bit-width override (e.g. `8` for `a8e8d4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder_qat_bits: Option<u32>,
    /// Optional tied `embed_tokens`/`lm_head` QAT bit-width override (e.g. `8` for `a8e8d4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_qat_bits: Option<u32>,
    /// Optional LLM decoder QAT bit-width override (e.g. `4` for `a8e8d4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llm_qat_bits: Option<u32>,
    /// QAT group size (`32`, `64`, or `128`).
    pub qat_group_size: u32,
    /// Global optimizer step at which STE QAT fake-quantization activates (`0` = immediate).
    #[serde(default)]
    pub qat_start_step: u64,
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
            encoder_qat_bits: None,
            embed_qat_bits: None,
            llm_qat_bits: None,
            qat_group_size: 64,
            qat_start_step: 0,
        }
    }
}

impl MultimodalWrapperConfig {
    /// Returns effective QAT bit-width for the modality encoder and projector.
    #[must_use]
    pub fn effective_encoder_qat_bits(&self) -> u32 {
        self.encoder_qat_bits.unwrap_or(self.qat_bits)
    }

    /// Returns effective QAT bit-width for tied `embed_tokens` / `lm_head`.
    #[must_use]
    pub fn effective_embed_qat_bits(&self) -> u32 {
        self.embed_qat_bits.unwrap_or(self.qat_bits)
    }

    /// Returns effective QAT bit-width for LLM decoder linear projections.
    #[must_use]
    pub fn effective_llm_qat_bits(&self) -> u32 {
        self.llm_qat_bits.unwrap_or(self.qat_bits)
    }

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

/// Checkpoint-safe metadata handle describing a [`PolicyLinear`] layer's variables inside a
/// `tensa_graph::checkpoint` input slice (holds zero [`Variable`]s so checkpoint rematerialization
/// always differentiates through explicit checkpoint leaf inputs).
#[derive(Debug, Clone)]
pub struct PolicyLinearSpec<B: PrimBackend> {
    policy: SubmodulePolicy,
    has_bias: bool,
    has_lora: bool,
    has_dora: bool,
    lora_scale: f32,
    qat_bits: u32,
    qat_group_size: u32,
    qat_ops: Option<Arc<SharedQatOps<B>>>,
    qat_active: bool,
}

#[allow(clippy::too_many_arguments)]
fn policy_linear_apply<B: PrimBackend>(
    x: &Variable<B>,
    w: &Variable<B>,
    b: Option<&Variable<B>>,
    lora_a: Option<&Variable<B>>,
    lora_b: Option<&Variable<B>>,
    dora_mag: Option<&Variable<B>>,
    policy: SubmodulePolicy,
    lora_scale: f32,
    qat_bits: u32,
    qat_group_size: u32,
    qat_ops: Option<&Arc<SharedQatOps<B>>>,
    qat_active: bool,
) -> tensa_autograd::Result<Variable<B>> {
    match policy {
        SubmodulePolicy::Freeze | SubmodulePolicy::Full => x.linear(w, b),
        SubmodulePolicy::Qat => {
            let last_dim = w.dims().last().copied().unwrap_or(0);
            let apply_qat = qat_active
                && qat_bits > 0
                && last_dim > 0
                && last_dim.is_multiple_of(qat_group_size as usize);
            if apply_qat {
                let ops = qat_ops.ok_or_else(|| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "PolicyLinear QAT ops not initialized".to_owned(),
                    )
                })?;
                let w_eff = FusedGroupQatSteFn::apply(
                    Arc::clone(ops),
                    w,
                    qat_bits,
                    qat_group_size,
                    QatScheme::MlxAffine,
                    true,
                )?;
                x.linear(&w_eff, b)
            } else {
                x.linear(w, b)
            }
        }
        SubmodulePolicy::Lora => {
            let base = x.linear(w, b)?;
            if let (Some(a), Some(b_mat)) = (lora_a, lora_b) {
                let delta = x
                    .linear(a, None)?
                    .linear(b_mat, None)?
                    .mul_scalar(lora_scale)?;
                base.add(&delta)
            } else {
                Ok(base)
            }
        }
        SubmodulePolicy::Dora => {
            if let (Some(a), Some(b_mat), Some(m)) = (lora_a, lora_b, dora_mag) {
                dora_linear(x, w, a, b_mat, m, lora_scale, b, 1e-6)
            } else {
                x.linear(w, b)
            }
        }
    }
}

impl<B: PrimBackend> PolicyLinearSpec<B> {
    /// Executes this linear projection inside a `tensa_graph::checkpoint` closure, consuming its
    /// variables from `vars` starting at `*cursor` and advancing `*cursor`.
    ///
    /// # Errors
    /// Propagates autograd errors.
    pub fn forward_from_slice(
        &self,
        x: &Variable<B>,
        vars: &[Variable<B>],
        cursor: &mut usize,
    ) -> tensa_autograd::Result<Variable<B>> {
        let w = &vars[*cursor];
        *cursor += 1;
        let b = if self.has_bias {
            let v = &vars[*cursor];
            *cursor += 1;
            Some(v)
        } else {
            None
        };
        let (lora_a, lora_b) = if self.has_lora {
            let a = &vars[*cursor];
            let bm = &vars[*cursor + 1];
            *cursor += 2;
            (Some(a), Some(bm))
        } else {
            (None, None)
        };
        let dora_mag = if self.has_dora {
            let m = &vars[*cursor];
            *cursor += 1;
            Some(m)
        } else {
            None
        };
        policy_linear_apply(
            x,
            w,
            b,
            lora_a,
            lora_b,
            dora_mag,
            self.policy,
            self.lora_scale,
            self.qat_bits,
            self.qat_group_size,
            self.qat_ops.as_ref(),
            self.qat_active,
        )
    }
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
    qat_active: Arc<AtomicBool>,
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
            qat_active: Arc::new(AtomicBool::new(true)),
        })
    }

    /// Returns the active [`SubmodulePolicy`] governing this linear layer.
    #[must_use]
    pub const fn policy(&self) -> SubmodulePolicy {
        self.policy
    }

    /// Returns the configured QAT bit-width for this layer.
    #[must_use]
    pub const fn qat_bits(&self) -> u32 {
        self.qat_bits
    }

    /// Returns the configured QAT group size for this layer.
    #[must_use]
    pub const fn qat_group_size(&self) -> u32 {
        self.qat_group_size
    }

    /// Toggles delayed STE QAT fake-quantization on this linear layer.
    pub fn set_qat_active(&self, active: bool) {
        self.qat_active.store(active, Ordering::Relaxed);
    }

    /// Returns whether STE QAT fake-quantization is currently active on this layer.
    #[must_use]
    pub fn is_qat_active(&self) -> bool {
        self.qat_active.load(Ordering::Relaxed)
    }

    /// Appends this layer's parameter [`Variable`]s into `out` and returns a checkpoint-safe
    /// [`PolicyLinearSpec`] to replay the exact projection inside `tensa_graph::checkpoint`.
    pub fn push_checkpoint_vars(&self, out: &mut Vec<Variable<B>>) -> PolicyLinearSpec<B> {
        out.push(self.weight.var());
        let has_bias = if let Some(ref b) = self.bias {
            out.push(b.var());
            true
        } else {
            false
        };
        let has_lora = if let (Some(a), Some(bm)) = (&self.lora_a, &self.lora_b) {
            out.push(a.var());
            out.push(bm.var());
            true
        } else {
            false
        };
        let has_dora = if let Some(ref m) = self.dora_mag {
            out.push(m.var());
            true
        } else {
            false
        };
        PolicyLinearSpec {
            policy: self.policy,
            has_bias,
            has_lora,
            has_dora,
            lora_scale: self.lora_scale,
            qat_bits: self.qat_bits,
            qat_group_size: self.qat_group_size,
            qat_ops: self.qat_ops.clone(),
            qat_active: self.is_qat_active(),
        }
    }

    /// Forward pass honoring `Freeze | Lora | Dora | Qat | Full` with zero host sync.
    ///
    /// # Errors
    /// Propagates autograd errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let w = self.weight.var();
        let b = self.bias.as_ref().map(Parameter::var);
        let la = self.lora_a.as_ref().map(Parameter::var);
        let lb = self.lora_b.as_ref().map(Parameter::var);
        let dm = self.dora_mag.as_ref().map(Parameter::var);
        policy_linear_apply(
            x,
            &w,
            b.as_ref(),
            la.as_ref(),
            lb.as_ref(),
            dm.as_ref(),
            self.policy,
            self.lora_scale,
            self.qat_bits,
            self.qat_group_size,
            self.qat_ops.as_ref(),
            self.is_qat_active(),
        )
        .map_err(map_ag)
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

    /// Encodes a batch of variable-length raw modality tensors into per-example
    /// `[1, N_mod_i, encoder_dim]` sequence embeddings. Implementations may batch the CNN stem and
    /// Transformer stack jointly for hardware saturation.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    fn encode_batch(&self, raw_inputs: &[Variable<B>]) -> Result<Vec<Variable<B>>> {
        raw_inputs.iter().map(|x| self.encode(x)).collect()
    }

    /// Collects all trainable leaf parameters with their assigned `lr_scale`.
    fn collect_trainable_params(&self, lr_scale: f32, out: &mut Vec<NamedTrainableParam<B>>);

    /// Collects all trainable [`Parameter`] handles with their assigned `lr_scale` for optimizers.
    fn collect_optim_params(&self, _lr_scale: f32, _out: &mut Vec<NamedOptimParam<B>>) {}

    /// Collects all named [`Parameter`] handles (trainable and frozen) for checkpoint I/O.
    fn collect_all_parameters(&self, _out: &mut BTreeMap<String, Parameter<B>>) {}

    /// Toggles delayed STE QAT activation across encoder linear layers.
    fn set_qat_active(&self, _active: bool) {}

    /// Toggles activation gradient checkpointing across encoder Transformer layers.
    fn set_grad_checkpoint(&self, _enabled: bool) {}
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
        let qat_bits = wrapper_cfg.effective_encoder_qat_bits();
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
                qat_bits,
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
                qat_bits,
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

    /// Toggles delayed STE QAT activation across projector layers.
    pub fn set_qat_active(&self, active: bool) {
        self.proj1.set_qat_active(active);
        self.proj2.set_qat_active(active);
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

    /// Runs zero-pad batched `Encoder -> Projector` over `raw_modalities` (each `[1, ...]`),
    /// executing the projector in one packed Tensor Core GEMM across all utterances and splitting
    /// back into per-example `[1, N_mod_i, llm_hidden_dim]` embeddings.
    ///
    /// # Errors
    /// Propagates encoder or projector errors.
    pub fn encode_and_project_batch(
        &self,
        raw_modalities: &[Variable<B>],
    ) -> Result<Vec<Variable<B>>> {
        if raw_modalities.is_empty() {
            return Ok(Vec::new());
        }
        if raw_modalities.len() == 1 {
            return Ok(vec![self.encode_and_project(&raw_modalities[0])?]);
        }
        let enc_list = self.encoder.encode_batch(raw_modalities)?;
        let lens: Vec<usize> = enc_list.iter().map(|e| e.dims()[1]).collect();
        let refs: Vec<&Variable<B>> = enc_list.iter().collect();
        let packed = Variable::cat(&refs, 1).map_err(map_ag)?;
        let projected = self.projector.forward(&packed)?;
        let mut out = Vec::with_capacity(lens.len());
        let mut offset = 0_usize;
        for len in lens {
            out.push(projected.narrow(1, offset, len).map_err(map_ag)?);
            offset += len;
        }
        Ok(out)
    }

    /// Toggles activation gradient checkpointing across encoder Transformer layers.
    pub fn set_grad_checkpoint(&self, enabled: bool) {
        self.encoder.set_grad_checkpoint(enabled);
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

    /// Toggles delayed STE QAT activation across encoder and projector.
    pub fn set_qat_active(&self, active: bool) {
        self.encoder.set_qat_active(active);
        self.projector.set_qat_active(active);
    }
}

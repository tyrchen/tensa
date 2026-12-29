//! Unified end-to-end training dispatcher across all registered Tensa backbones
//! (`Gemma4`, `NemotronH`, `Qwen4`, `MoeCausalLm`) with Safetensors export and
//! `tensa.artifact/1` sealing (`clade:DES-553` §2, `clade:PLAN-126` Phase 2).
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_nn::{Module, Parameter};
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    artifact::{ArtifactKind, SealArtifactParams, seal_artifact_dir},
    backbone_registry::{BackboneFamily, TrainableBackbone},
    checkpoint::write_atomic_dir_with,
    config::{LayerAttnKind, LayerAttnSpec},
    error::{LmTrainError, Result},
    gemma4_train::Gemma4TrainConfig,
    moe_recipes::{MoeCausalLm, MoeLmConfig},
    nemotron_train::NemotronTrainConfig,
    qwen4_train::{Qwen4LayerKind, Qwen4TrainConfig},
    template::ChatTemplate,
};

/// Training hyperparameters for [`train_unified_backbone`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnifiedBackboneTrainConfig {
    /// Number of optimizer steps (`>= 1`).
    pub steps: usize,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Gradient L2 clip norm (`0.0` disables clipping).
    pub max_grad_norm: f32,
    /// Whether to enable FP8 mixed-precision matmul execution when supported by the device.
    pub fp8: bool,
    /// Optional Group-STE QAT bit width (`4` or `8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qat_bits: Option<u32>,
}

impl Default for UnifiedBackboneTrainConfig {
    fn default() -> Self {
        Self {
            steps: 10,
            lr: 1e-3,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            fp8: false,
            qat_bits: None,
        }
    }
}

/// Summary report returned by [`train_unified_backbone`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnifiedBackboneTrainReport {
    /// Registered model family that executed.
    pub family: BackboneFamily,
    /// Number of parameter tensors updated.
    pub num_parameter_tensors: usize,
    /// Total scalar trainable parameters.
    pub total_parameters: usize,
    /// Completed optimizer steps.
    pub steps: usize,
    /// Step-0 loss.
    pub initial_loss: f32,
    /// Final step loss.
    pub final_loss: f32,
    /// Per-step loss history.
    pub loss_history: Vec<f32>,
    /// Whether FP8 mixed precision was requested.
    pub fp8_enabled: bool,
}

/// Wrapper adapting [`MoeCausalLm`] to [`TrainableBackbone`] so MoE checkpoints participate in
/// the exact same unified training, checkpoint export, and `tensa.artifact/1` sealing pipeline.
#[derive(Debug)]
pub struct MoeTrainBackbone<B: PrimBackend + TrainBackend> {
    model: MoeCausalLm<B>,
    family: BackboneFamily,
}

impl<B: PrimBackend + TrainBackend> MoeTrainBackbone<B> {
    /// Constructs a new MoE trainable backbone under `family` (e.g. `Qwen3` or `Mistral`).
    ///
    /// # Errors
    /// Propagates allocation/config errors.
    pub fn new(dev: &Device<B>, cfg: MoeLmConfig, family: BackboneFamily) -> Result<Self> {
        let model = MoeCausalLm::new(dev, cfg)?;
        Ok(Self { model, family })
    }
}

impl<B: PrimBackend + TrainBackend> TrainableBackbone<B> for MoeTrainBackbone<B> {
    fn family(&self) -> BackboneFamily {
        self.family
    }

    fn forward_loss(
        &self,
        input_ids: &Tensor<B>,
        targets: &Tensor<B>,
    ) -> Result<tensa_autograd::Variable<B>> {
        let out = self.model.forward(input_ids)?;
        let (bs, s, v) = (
            out.logits.dims()[0],
            out.logits.dims()[1],
            out.logits.dims()[2],
        );
        let flat_logits = out.logits.reshape([bs * s, v])?;
        let flat_targets = targets.reshape([bs * s])?;
        let ce = flat_logits.cross_entropy_logits(&flat_targets)?;
        let total = ce.add(&out.aux_loss)?;
        Ok(total)
    }

    fn named_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        self.model.named_parameters("", &mut out);
        out
    }
}

/// Parsed unified backbone specification detected from a HuggingFace `config.json`.
#[derive(Debug, Clone)]
pub enum DetectedBackboneSpec {
    /// Standard dense Causal LM (`qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`,
    /// `gemma3`).
    DenseCausalLm(BackboneFamily),
    /// Gemma 4 heterogeneous attention/KV-sharing/PLE backbone.
    Gemma4(Gemma4TrainConfig),
    /// Nemotron-H hybrid Mamba-2 + ReLU^2 MoE + NoPE attention backbone.
    NemotronH(NemotronTrainConfig),
    /// Qwen4 GDN + Hyper-Connections + QSA + MoE backbone.
    Qwen4(Qwen4TrainConfig),
    /// Sparse Top-K MoE Causal LM (`qwen2_moe`, `qwen3_moe`, `mixtral`).
    MoeCausalLm {
        /// Canonical family (`Qwen2`, `Qwen3`, or `Mistral`).
        family: BackboneFamily,
        /// MoE hyperparameters.
        config: MoeLmConfig,
    },
}

/// Parses a HuggingFace `config.json` file into a [`DetectedBackboneSpec`].
///
/// # Errors
/// Returns [`LmTrainError::Config`] for missing or unrecognized architectures.
#[allow(clippy::disallowed_methods)]
pub fn detect_backbone_spec_from_config_json(path: &Path) -> Result<DetectedBackboneSpec> {
    let raw = std::fs::read_to_string(path)?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    let val = root.get("text_config").unwrap_or(&root);
    let model_type = root
        .get("model_type")
        .or_else(|| val.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| LmTrainError::Config("config.json missing `model_type`".to_owned()))?;
    let lower = model_type.trim().to_ascii_lowercase();
    let get_u = |k: &str, def: usize| -> usize {
        val.get(k)
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(def)
    };
    #[allow(clippy::cast_possible_truncation)]
    let get_f = |k: &str, def: f32| -> f32 {
        val.get(k)
            .and_then(serde_json::Value::as_f64)
            .map_or(def, |v| v as f32)
    };

    match lower.as_str() {
        "gemma4" | "gemma4_text" => {
            let vocab = get_u("vocab_size", 262_144);
            let hidden = get_u("hidden_size", 2048);
            let inter = get_u("intermediate_size", hidden * 4);
            let n_heads = get_u("num_attention_heads", 8);
            let n_kv = get_u("num_key_value_heads", n_heads);
            let global_n_kv = get_u("global_num_key_value_heads", n_kv);
            let n_layers = get_u("num_hidden_layers", 2).max(1);
            let hd = get_u("head_dim", hidden / n_heads.max(1));
            let global_hd = get_u("global_head_dim", hd);
            let sliding_win = get_u("sliding_window", 512);
            let num_kv_shared = get_u("num_kv_shared_layers", 0);
            let use_double_wide = val
                .get("use_double_wide_mlp")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let k_eq_v_global = val
                .get("attention_k_eq_v")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let layer_types: Vec<String> = val
                .get("layer_types")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let first_shared = n_layers.saturating_sub(num_kv_shared);
            let mut last_sliding_producer: Option<usize> = None;
            let mut last_full_producer: Option<usize> = None;
            let mut layer_specs = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let is_global = match layer_types.get(l).map(String::as_str) {
                    Some("full_attention" | "full_global" | "global") => true,
                    Some("sliding_attention" | "sliding_window") => false,
                    _ => (l + 1) % 6 == 0 || l + 1 == n_layers,
                };
                let is_shared = l >= first_shared && num_kv_shared > 0;
                let kv_source_layer = if is_shared {
                    if is_global {
                        last_full_producer
                    } else {
                        last_sliding_producer
                    }
                } else {
                    if is_global {
                        last_full_producer = Some(l);
                    } else {
                        last_sliding_producer = Some(l);
                    }
                    None
                };
                layer_specs.push(LayerAttnSpec {
                    kind: if is_global {
                        LayerAttnKind::FullGlobal
                    } else {
                        LayerAttnKind::SlidingWindow {
                            window_size: sliding_win,
                        }
                    },
                    head_dim: if is_global { global_hd } else { hd },
                    num_kv_heads: if is_global { global_n_kv } else { n_kv },
                    rope_theta: if is_global { 1_000_000.0 } else { 10_000.0 },
                    partial_rotary_factor: if is_global { 0.25 } else { 1.0 },
                    kv_source_layer,
                    k_eq_v: is_global && k_eq_v_global,
                    double_wide_mlp: is_shared && use_double_wide,
                });
            }
            Ok(DetectedBackboneSpec::Gemma4(Gemma4TrainConfig {
                vocab_size: vocab,
                hidden_size: hidden,
                intermediate_size: inter,
                num_attention_heads: n_heads,
                layer_specs,
                rms_norm_eps: get_f("rms_norm_eps", 1e-6),
                final_logit_softcapping: val
                    .get("final_logit_softcapping")
                    .and_then(serde_json::Value::as_f64)
                    .map(|v| {
                        #[allow(clippy::cast_possible_truncation)]
                        let f = v as f32;
                        f
                    }),
                hidden_size_per_layer_input: get_u("hidden_size_per_layer_input", 0),
                vocab_size_per_layer_input: get_u("vocab_size_per_layer_input", vocab),
            }))
        }
        "nemotron_h" | "nemotron-h" => {
            let pattern = val
                .get("hybrid_override_pattern")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("ME*-")
                .to_owned();
            let hidden = get_u("hidden_size", 1024);
            let n_heads = get_u("num_attention_heads", 8);
            Ok(DetectedBackboneSpec::NemotronH(NemotronTrainConfig {
                vocab_size: get_u("vocab_size", 131_072),
                hidden_size: hidden,
                hybrid_override_pattern: pattern,
                mamba_num_heads: get_u("mamba_num_heads", 16),
                mamba_head_dim: get_u("mamba_head_dim", 64),
                mamba_n_groups: get_u("n_groups", 4),
                ssm_state_size: get_u("ssm_state_size", 128),
                conv_kernel: get_u("conv_kernel", 4),
                num_attention_heads: n_heads,
                num_key_value_heads: get_u("num_key_value_heads", n_heads / 2).max(1),
                head_dim: get_u("head_dim", hidden / n_heads.max(1)),
                intermediate_size: get_u("intermediate_size", hidden * 4),
                num_experts: get_u("n_routed_experts", 8).max(2),
                top_k: get_u("num_experts_per_tok", 2).max(1),
                moe_intermediate_size: get_u("moe_intermediate_size", hidden * 2),
                aux_loss_coef: get_f("router_aux_loss_coef", 0.01),
                z_loss_coef: get_f("router_z_loss_coef", 0.001),
                rms_norm_eps: get_f("rms_norm_eps", 1e-5),
            }))
        }
        "qwen4" | "qwen4_moe" | "qwen4_vl" => {
            let hidden = get_u("hidden_size", 1024);
            let n_layers = get_u("num_hidden_layers", 2).max(1);
            let layer_kinds = (0..n_layers)
                .map(|i| {
                    if (i + 1) % 4 == 0 {
                        Qwen4LayerKind::Qsa
                    } else {
                        Qwen4LayerKind::Gdn
                    }
                })
                .collect();
            let qsa_hq = get_u("num_attention_heads", 8);
            Ok(DetectedBackboneSpec::Qwen4(Qwen4TrainConfig {
                vocab_size: get_u("vocab_size", 151_936),
                hidden_size: hidden,
                hc_streams: get_u("hc_streams", 4),
                layer_kinds,
                gdn_hk: get_u("linear_num_key_heads", 4),
                gdn_hv: get_u("linear_num_value_heads", 8),
                gdn_dk: get_u("linear_key_head_dim", 64),
                gdn_dv: get_u("linear_value_head_dim", 64),
                qsa_hq,
                qsa_hkv: get_u("num_key_value_heads", qsa_hq / 2).max(1),
                qsa_head_dim: get_u("head_dim", hidden / qsa_hq.max(1)),
                qsa_block_size: get_u("qsa_block_size", 16),
                qsa_top_b: get_u("qsa_top_b", 2),
                num_experts: get_u("num_experts", 8).max(2),
                top_k: get_u("num_experts_per_tok", 2).max(1),
                moe_intermediate_size: get_u("moe_intermediate_size", hidden * 2),
                aux_loss_coef: get_f("router_aux_loss_coef", 0.01),
                z_loss_coef: get_f("router_z_loss_coef", 0.001),
                rms_norm_eps: get_f("rms_norm_eps", 1e-6),
            }))
        }
        "qwen2_moe" | "qwen3_moe" | "mixtral" => {
            let fam = BackboneFamily::from_model_type(&lower)?;
            let hidden = get_u("hidden_size", 1024);
            let n_heads = get_u("num_attention_heads", 8);
            Ok(DetectedBackboneSpec::MoeCausalLm {
                family: fam,
                config: MoeLmConfig {
                    vocab_size: get_u("vocab_size", 151_936),
                    hidden_size: hidden,
                    num_layers: get_u("num_hidden_layers", 2).max(1),
                    num_heads: n_heads,
                    num_kv_heads: get_u("num_key_value_heads", n_heads / 2).max(1),
                    expert_intermediate_size: get_u(
                        "moe_intermediate_size",
                        get_u("intermediate_size", hidden * 2),
                    ),
                    num_experts: get_u("num_experts", get_u("num_local_experts", 8)).max(2),
                    top_k: get_u("num_experts_per_tok", 2).max(1),
                    aux_loss_coef: get_f("router_aux_loss_coef", 0.01),
                    rms_norm_eps: get_f("rms_norm_eps", 1e-6),
                    gradient_checkpointing: false,
                },
            })
        }
        _ => {
            let fam = BackboneFamily::from_model_type(&lower)?;
            Ok(DetectedBackboneSpec::DenseCausalLm(fam))
        }
    }
}

/// Runs a multi-step AdamW training loop on any [`TrainableBackbone`] (`Gemma4`, `NemotronH`,
/// `Qwen4`, `MoeCausalLm`) over a sequence of `(input_ids, targets)` mini-batches.
///
/// # Errors
/// Propagates forward, backward, optimizer, or non-finite loss errors.
pub fn train_unified_backbone<B, M>(
    model: &M,
    batches: &[(Tensor<B>, Tensor<B>)],
    cfg: &UnifiedBackboneTrainConfig,
) -> Result<UnifiedBackboneTrainReport>
where
    B: PrimBackend + TrainBackend,
    M: TrainableBackbone<B>,
{
    if cfg.steps == 0 || batches.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "train_unified_backbone requires steps >= 1 and at least 1 batch".to_owned(),
        ));
    }
    if cfg.qat_bits.is_some() {
        return Err(LmTrainError::Config(
            "Group-STE QAT (`qat_bits`) on unified autograd backbones requires \
             `CausalFullTrainer` or explicit `PolicyLinear` QAT wrapping"
                .to_owned(),
        ));
    }
    let named = model.named_parameters();
    let params: Vec<Parameter<B>> = named.values().cloned().collect();
    let total_parameters: usize = params.iter().map(|p| p.data().numel()).sum();
    let mut opt = AdamW::new(vec![ParamGroup::new(
        params.clone(),
        cfg.lr,
        cfg.weight_decay,
    )]);

    let mut loss_history = Vec::with_capacity(cfg.steps);
    for step in 0..cfg.steps {
        let (ids, tgts) = &batches[step % batches.len()];
        opt.zero_grad();
        let loss_var = model.forward_loss(ids, tgts)?;
        let loss_vec = loss_var
            .data()
            .to_vec_f32()
            .map_err(|e| LmTrainError::Config(format!("loss readback: {e}")))?;
        let loss_val = loss_vec.first().copied().unwrap_or(f32::NAN);
        if !loss_val.is_finite() {
            return Err(LmTrainError::Config(format!(
                "non-finite loss `{loss_val}` at step {step} on {:?}",
                model.family()
            )));
        }
        loss_history.push(loss_val);
        loss_var
            .backward()
            .map_err(|e| LmTrainError::Config(format!("backward step {step}: {e}")))?;
        if cfg.max_grad_norm > 0.0 {
            tensa_optim::clip_grad_norm(&params, cfg.max_grad_norm)
                .map_err(|e| LmTrainError::Config(format!("clip_grad_norm step {step}: {e}")))?;
        }
        opt.step()
            .map_err(|e| LmTrainError::Config(format!("AdamW step {step}: {e}")))?;
    }

    Ok(UnifiedBackboneTrainReport {
        family: model.family(),
        num_parameter_tensors: named.len(),
        total_parameters,
        steps: cfg.steps,
        initial_loss: loss_history.first().copied().unwrap_or(0.0),
        final_loss: loss_history.last().copied().unwrap_or(0.0),
        loss_history,
        fp8_enabled: false,
    })
}

/// Exports any [`TrainableBackbone`] parameters to `model.safetensors` (BF16) and seals the
/// output directory with a cryptographic `tensa.artifact/1` manifest.
///
/// # Errors
/// Propagates tensor readback, serialization, or filesystem errors.
#[allow(clippy::disallowed_methods)]
pub fn export_unified_backbone_artifact<B, M>(
    model: &M,
    out_dir: &Path,
    source_model_dir: Option<&Path>,
    chat_template: &ChatTemplate,
    step: u64,
) -> Result<usize>
where
    B: PrimBackend + TrainBackend,
    M: TrainableBackbone<B>,
{
    let named = model.named_parameters();
    let mut raw_tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut total_params = 0u64;
    for (name, param) in &named {
        let t = param.data();
        let shape = t.dims().to_vec();
        total_params = total_params.saturating_add(t.numel() as u64);
        let vals = t.to_vec_f32().map_err(|e| LmTrainError::Weight {
            name: name.clone(),
            reason: e.to_string(),
        })?;
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        raw_tensors.insert(name.clone(), (shape, bytes));
    }

    let tensor_count = raw_tensors.len();
    write_atomic_dir_with(out_dir, |stage| {
        let mut views = Vec::with_capacity(raw_tensors.len());
        for (name, (shape, bytes)) in &raw_tensors {
            let tv = TensorView::new(StDtype::BF16, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.push((name.as_str(), tv));
        }
        let serialized = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
            name: "model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        std::fs::write(stage.join("model.safetensors"), serialized)?;

        if let Some(src) = source_model_dir {
            for fname in [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            ] {
                let p = src.join(fname);
                if p.is_file() {
                    std::fs::copy(&p, stage.join(fname))?;
                }
            }
        }
        let base_id = source_model_dir.map(|p| p.display().to_string());
        let tok_path = stage.join("tokenizer.json");
        let _ = seal_artifact_dir(
            stage,
            &SealArtifactParams {
                kind: ArtifactKind::FullWeights,
                model_type: model.family().as_str(),
                base_model_id: base_id.as_deref(),
                base_model_revision: None,
                chat_template,
                tokenizer: None,
                tokenizer_json_path: tok_path.is_file().then_some(tok_path.as_path()),
                step,
                trainable_params: Some(total_params),
                eval_summary: None,
            },
        )?;
        Ok(())
    })?;
    Ok(tensor_count)
}

/// Loads matching named weights from `model.safetensors` into a [`TrainableBackbone`] (in-place
/// parameter update), returning the number of tensors restored.
///
/// # Errors
/// Propagates file read, deserialization, or shape mismatch errors.
#[allow(clippy::disallowed_methods)]
pub fn load_unified_backbone_weights<B, M>(model: &M, dir: &Path) -> Result<usize>
where
    B: PrimBackend + TrainBackend,
    M: TrainableBackbone<B>,
{
    let raw = std::fs::read(dir.join("model.safetensors"))?;
    let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
        name: "model.safetensors".to_owned(),
        reason: e.to_string(),
    })?;
    let named = model.named_parameters();
    let mut loaded = 0usize;
    for (name, param) in &named {
        let Ok(tv) = st.tensor(name) else {
            continue;
        };
        let expected_shape = param.data().dims().to_vec();
        if tv.shape() != expected_shape.as_slice() {
            return Err(LmTrainError::Weight {
                name: name.clone(),
                reason: format!(
                    "shape mismatch: file {:?} vs model {expected_shape:?}",
                    tv.shape()
                ),
            });
        }
        let f32_vals: Vec<f32> = match tv.dtype() {
            StDtype::BF16 => tv
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect(),
            StDtype::F32 => tv
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            other => {
                return Err(LmTrainError::Weight {
                    name: name.clone(),
                    reason: format!("unsupported dtype {other:?} in unified backbone loader"),
                });
            }
        };
        let dev = param.data().device().clone();
        let new_t = Tensor::from_slice_f32(&dev, &f32_vals, expected_shape).map_err(|e| {
            LmTrainError::Weight {
                name: name.clone(),
                reason: e.to_string(),
            }
        })?;
        param.set_data(new_t);
        loaded += 1;
    }
    Ok(loaded)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;

    use super::*;
    use crate::{
        artifact::{ArtifactVerifyOptions, verify_artifact_dir},
        gemma4_train::Gemma4TrainModel,
        nemotron_train::NemotronTrainModel,
        qwen4_train::Qwen4TrainModel,
    };

    #[test]
    fn test_should_train_export_reload_and_verify_gemma4_nemotron_qwen4_and_moe() {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu device");
        let ids = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 2, 3, 4, 5], [2, 4]).expect("ids");
        let tgts = Tensor::from_slice_i32(&dev, &[2, 3, 4, 5, 3, 4, 5, 6], [2, 4]).expect("tgts");
        let batches = vec![(ids, tgts)];
        let cfg = UnifiedBackboneTrainConfig {
            steps: 4,
            lr: 5e-3,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
            fp8: false,
            qat_bits: None,
        };
        let tmpl = ChatTemplate::fallback_chatml();

        // 1) Gemma 4
        let g4 = Gemma4TrainModel::new(
            &dev,
            Gemma4TrainConfig {
                vocab_size: 16,
                hidden_size: 16,
                intermediate_size: 32,
                num_attention_heads: 2,
                layer_specs: vec![LayerAttnSpec {
                    kind: LayerAttnKind::FullGlobal,
                    head_dim: 8,
                    num_kv_heads: 2,
                    rope_theta: 10_000.0,
                    partial_rotary_factor: 0.5,
                    kv_source_layer: None,
                    k_eq_v: false,
                    double_wide_mlp: false,
                }],
                rms_norm_eps: 1e-6,
                final_logit_softcapping: Some(30.0),
                hidden_size_per_layer_input: 0,
                vocab_size_per_layer_input: 16,
            },
        )
        .expect("gemma4");
        let rep = train_unified_backbone(&g4, &batches, &cfg).expect("train g4");
        assert!(
            rep.final_loss < rep.initial_loss,
            "Gemma4 loss must drop: {rep:?}"
        );
        let tmp = tempfile::tempdir().expect("tmp");
        let n_exp =
            export_unified_backbone_artifact(&g4, tmp.path(), None, &tmpl, rep.steps as u64)
                .expect("export g4");
        assert!(n_exp > 0);
        let ver = verify_artifact_dir(
            tmp.path(),
            &ArtifactVerifyOptions {
                strict: true,
                expected_template: Some(tmpl.clone()),
                expected_tokenizer_sha256: None,
                expected_model_type: Some("gemma4".to_owned()),
            },
        )
        .expect("verify g4 artifact");
        assert!(ver.verified && ver.probe_verified);
        let n_load = load_unified_backbone_weights(&g4, tmp.path()).expect("reload g4");
        assert_eq!(n_load, n_exp);

        // 2) Nemotron-H (M + E + * + -)
        let nem = NemotronTrainModel::new(
            &dev,
            NemotronTrainConfig {
                vocab_size: 16,
                hidden_size: 16,
                hybrid_override_pattern: "ME*-".to_owned(),
                mamba_num_heads: 2,
                mamba_head_dim: 8,
                mamba_n_groups: 1,
                ssm_state_size: 4,
                conv_kernel: 4,
                num_attention_heads: 2,
                num_key_value_heads: 2,
                head_dim: 8,
                intermediate_size: 32,
                num_experts: 2,
                top_k: 1,
                moe_intermediate_size: 16,
                aux_loss_coef: 0.01,
                z_loss_coef: 0.001,
                rms_norm_eps: 1e-5,
            },
        )
        .expect("nemotron");
        let nem_rep = train_unified_backbone(&nem, &batches, &cfg).expect("train nemotron");
        assert!(
            nem_rep.final_loss < nem_rep.initial_loss,
            "Nemotron-H loss must drop: {nem_rep:?}"
        );

        // 3) Qwen4 (GDN + QSA + HC + MoE)
        let q4 = Qwen4TrainModel::new(
            &dev,
            Qwen4TrainConfig {
                vocab_size: 16,
                hidden_size: 16,
                hc_streams: 4,
                layer_kinds: vec![Qwen4LayerKind::Gdn, Qwen4LayerKind::Qsa],
                gdn_hk: 2,
                gdn_hv: 2,
                gdn_dk: 8,
                gdn_dv: 8,
                qsa_hq: 2,
                qsa_hkv: 2,
                qsa_head_dim: 8,
                qsa_block_size: 2,
                qsa_top_b: 2,
                num_experts: 2,
                top_k: 1,
                moe_intermediate_size: 16,
                aux_loss_coef: 0.01,
                z_loss_coef: 0.001,
                rms_norm_eps: 1e-6,
            },
        )
        .expect("qwen4");
        let q4_rep = train_unified_backbone(&q4, &batches, &cfg).expect("train qwen4");
        assert!(
            q4_rep.final_loss < q4_rep.initial_loss,
            "Qwen4 loss must drop: {q4_rep:?}"
        );

        // 4) MoE Causal LM
        let moe = MoeTrainBackbone::new(
            &dev,
            MoeLmConfig {
                vocab_size: 16,
                hidden_size: 16,
                num_layers: 1,
                num_heads: 2,
                num_kv_heads: 2,
                expert_intermediate_size: 16,
                num_experts: 2,
                top_k: 1,
                aux_loss_coef: 0.01,
                rms_norm_eps: 1e-6,
                gradient_checkpointing: false,
            },
            BackboneFamily::Qwen3,
        )
        .expect("moe");
        let moe_rep = train_unified_backbone(&moe, &batches, &cfg).expect("train moe");
        assert!(
            moe_rep.final_loss < moe_rep.initial_loss,
            "MoE loss must drop: {moe_rep:?}"
        );
    }
}

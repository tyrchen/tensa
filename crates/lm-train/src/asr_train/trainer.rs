use std::{collections::BTreeMap, path::Path};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_autograd::{Variable, no_grad};
use tensa_core::{
    DeviceKind,
    amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch},
};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    audio::AutAsrSample,
    map_ag, map_opt, map_t,
    plan::{AutAsrEpochMetrics, AutAsrExportReport, AutAsrTrainConfig},
    spec::AutAsrModelSpec,
};
use crate::{
    checkpoint::write_atomic_dir_with,
    error::{LmTrainError, Result},
    multimodal::{
        AuTAudioTower, MultimodalProjector, MultimodalWrapper, NamedOptimParam, PolicyLinear,
    },
    recipe_v2::SubmodulePolicy,
};

/// End-to-end differentiable `AuT` Multimodal ASR Trainer (`AudioTower + Projector + LLM Head`).
#[derive(Debug)]
pub struct AutAsrTrainer<B: PrimBackend + TrainBackend> {
    spec: AutAsrModelSpec,
    wrapper: MultimodalWrapper<B, AuTAudioTower<B>>,
    llm_head: PolicyLinear<B>,
    config: AutAsrTrainConfig,
}

impl<B: PrimBackend + TrainBackend> AutAsrTrainer<B> {
    /// Initializes an [`AutAsrTrainer`] on `dev` with independent `(encoder, projector, llm)`
    /// submodule policies.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if hyperparameters or dimensions are invalid.
    pub fn new(dev: &Device<B>, spec: AutAsrModelSpec, config: AutAsrTrainConfig) -> Result<Self> {
        if !config.lr.is_finite() || config.lr <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "ASR lr must be positive finite, got {}",
                config.lr
            )));
        }
        if !config.kl_coef.is_finite() || config.kl_coef < 0.0 {
            return Err(LmTrainError::Config(format!(
                "ASR kl_coef must be finite >= 0, got {}",
                config.kl_coef
            )));
        }
        let tower = AuTAudioTower::new(dev, spec.audio.clone(), &config.wrapper)?;
        let projector = MultimodalProjector::new(
            dev,
            spec.audio.d_model,
            spec.llm_hidden_size,
            &config.wrapper,
        )?;
        let wrapper = MultimodalWrapper::new(tower, projector, config.wrapper.clone());
        let llm_head = PolicyLinear::new(
            dev,
            "llm.lm_head",
            spec.llm_hidden_size,
            spec.llm_vocab_size,
            false,
            config.wrapper.llm_policy,
            config.wrapper.adapter_rank,
            config.wrapper.adapter_alpha,
            config.wrapper.qat_bits,
            config.wrapper.qat_group_size,
        )?;
        let trainer = Self {
            spec,
            wrapper,
            llm_head,
            config,
        };
        if let Some(ref init_dir) = trainer.config.init_adapter {
            trainer.load_safetensors_dir(init_dir, true)?;
        }
        Ok(trainer)
    }

    /// Returns the underlying [`AutAsrModelSpec`].
    #[must_use]
    pub const fn spec(&self) -> &AutAsrModelSpec {
        &self.spec
    }

    /// Collects all trainable [`NamedOptimParam`] entries across encoder, projector, and LLM head.
    #[must_use]
    pub fn optim_params(&self) -> Vec<NamedOptimParam<B>> {
        let mut out = self.wrapper.optim_params();
        self.llm_head
            .collect_optim_params(self.config.wrapper.llm_lr_scale, &mut out);
        out
    }

    /// Collects all named [`Parameter`] handles (trainable and frozen) for checkpoint I/O.
    #[must_use]
    pub fn all_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = self.wrapper.all_parameters();
        self.llm_head.collect_all_parameters(&mut out);
        out
    }

    /// Loads matching base or adapter tensors from `dir` (`adapter_model.safetensors`,
    /// `model.safetensors`, or sharded `*.safetensors`), returning the number of matched tensors.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] on shape mismatch or when `strict` is true and no tensors
    /// matched.
    #[allow(clippy::disallowed_methods)]
    pub fn load_safetensors_dir(&self, dir: &Path, strict: bool) -> Result<usize> {
        let mut files = Vec::new();
        for name in ["adapter_model.safetensors", "model.safetensors"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                files.push(candidate);
                break;
            }
        }
        if files.is_empty() && dir.is_dir() {
            for entry in std::fs::read_dir(dir)?.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
                {
                    files.push(p);
                }
            }
            files.sort();
        }
        if files.is_empty() {
            if strict {
                return Err(LmTrainError::Weight {
                    name: dir.display().to_string(),
                    reason: "no .safetensors file found in directory".to_owned(),
                });
            }
            return Ok(0);
        }

        let params = self.all_parameters();
        let mut loaded = 0_usize;
        for file_path in files {
            let raw = std::fs::read(&file_path)?;
            let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
                name: file_path.display().to_string(),
                reason: e.to_string(),
            })?;
            for (name, param) in &params {
                let candidate_keys = [
                    name.as_str(),
                    name.strip_prefix("audio_tower.").unwrap_or(name.as_str()),
                ];
                let thinker_key = format!("thinker.{name}");
                let tv_opt = candidate_keys
                    .iter()
                    .find_map(|k| st.tensor(k).ok())
                    .or_else(|| st.tensor(&thinker_key).ok());
                let Some(tv) = tv_opt else {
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
                let f32_vals = decode_safetensor_to_f32(name, &tv)?;
                let dev = param.data().device().clone();
                let new_t =
                    Tensor::from_slice_f32(&dev, &f32_vals, expected_shape).map_err(map_t)?;
                param.set_data(new_t);
                loaded += 1;
            }
        }
        if strict && loaded == 0 {
            return Err(LmTrainError::Weight {
                name: dir.display().to_string(),
                reason: "strict load matched 0 tensors in adapter/checkpoint".to_owned(),
            });
        }
        Ok(loaded)
    }

    /// Runs `mel -> AudioTower -> Projector -> LLM Head`, returning `[T_out, V]` logits.
    ///
    /// # Errors
    /// Propagates autograd or shape errors.
    pub fn forward_logits(&self, mel: &Tensor<B>) -> Result<Variable<B>> {
        let proj = self
            .wrapper
            .encode_and_project(&Variable::constant(mel.clone()))?;
        let logits_3d = self.llm_head.forward(&proj)?; // [1, T_out, V]
        let dims = logits_3d.dims();
        logits_3d.reshape([dims[1], dims[2]]).map_err(map_ag)
    }

    /// Trains over `samples` using multi-group `AdamW` (respecting per-submodule `lr_scale` and
    /// `apply_weight_decay`) and optional KL-to-base anchor regularization (`kl_coef`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if `samples` is empty or no parameters are trainable.
    #[allow(clippy::cast_precision_loss)]
    pub fn fit<F>(
        &self,
        samples: &[AutAsrSample<B>],
        mut on_epoch: F,
    ) -> Result<Vec<AutAsrEpochMetrics>>
    where
        F: FnMut(&AutAsrEpochMetrics),
    {
        if samples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "AutAsrTrainer::fit requires at least 1 sample".to_owned(),
            ));
        }
        let optim_entries = self.optim_params();
        if optim_entries.is_empty() {
            return Err(LmTrainError::Config(
                "all ASR submodules are frozen (0 trainable parameters)".to_owned(),
            ));
        }

        // Snapshot frozen step-0 reference logits when KL anchor is enabled.
        let ref_probs: Vec<Option<Tensor<B>>> = if self.config.kl_coef > 0.0 {
            let mut refs = Vec::with_capacity(samples.len());
            for s in samples {
                let p = no_grad(|| -> Result<Tensor<B>> {
                    let logits = self.forward_logits(&s.mel)?;
                    let t_out = logits.dims()[0];
                    let aligned_len = t_out.min(s.target_ids.len()).max(1);
                    let sliced = logits.narrow(0, 0, aligned_len).map_err(map_ag)?;
                    let probs = sliced.softmax(-1).map_err(map_ag)?;
                    Ok(probs.data().clone())
                })?;
                refs.push(Some(p));
            }
            refs
        } else {
            vec![None; samples.len()]
        };

        // Group parameters by `(lr_scale_bits, apply_weight_decay)` for `AdamW`.
        type BucketEntry<B> = (f32, bool, Vec<Parameter<B>>);
        let mut group_buckets: BTreeMap<(u32, bool), BucketEntry<B>> = BTreeMap::new();
        for entry in &optim_entries {
            let key = (entry.lr_scale.to_bits(), entry.apply_weight_decay);
            let bucket = group_buckets
                .entry(key)
                .or_insert_with(|| (entry.lr_scale, entry.apply_weight_decay, Vec::new()));
            bucket.2.push(entry.param.clone());
        }
        let param_groups: Vec<ParamGroup<B>> = group_buckets
            .into_values()
            .map(|(lr_scale, wd, params)| {
                let wd_val = if wd { self.config.weight_decay } else { 0.0 };
                ParamGroup::new(params, self.config.lr, wd_val).with_lr_scale(lr_scale)
            })
            .collect();
        let all_trainable_params: Vec<Parameter<B>> =
            optim_entries.iter().map(|e| e.param.clone()).collect();

        let mut opt = AdamW::new(param_groups);
        let epochs = self.config.epochs.max(1);
        let mut history = Vec::with_capacity(epochs);
        let use_bf16 = samples
            .first()
            .is_some_and(|s| s.mel.device().backend().caps().kind != DeviceKind::Cpu);

        for ep in 0..epochs {
            let lr_now = cosine_epoch_lr(ep, epochs, self.config.lr);
            opt.set_lr(lr_now);
            let mut ep_total = 0.0_f64;
            let mut ep_ce = 0.0_f64;
            let mut ep_kl = 0.0_f64;
            let mut ep_correct = 0_usize;
            let mut ep_tokens = 0_usize;

            struct DetachedAsrStepMetrics<B: PrimBackend> {
                total: Tensor<B>,
                ce: Tensor<B>,
                kl: Option<Tensor<B>>,
                pred_ids: Tensor<B>,
                tgt_i32: Vec<i32>,
            }
            // Defer host readbacks until epoch end and compute token argmax on device so zero
            // mid-step D2H syncs or full `[T_out, V]` logit downloads stall GPU execution.
            let mut detached_metrics: Vec<DetachedAsrStepMetrics<B>> =
                Vec::with_capacity(samples.len());

            for (sample, ref_p_opt) in samples.iter().zip(&ref_probs) {
                opt.zero_grad();
                let (aligned_logits, ce, kl_opt, loss, tgt_i32) = {
                    let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
                    let logits = self.forward_logits(&sample.mel)?;
                    let logits_f32 = if logits.dtype() != tensa_core::DType::F32 {
                        logits.to_dtype(tensa_core::DType::F32).map_err(map_ag)?
                    } else {
                        logits
                    };
                    let t_out = logits_f32.dims()[0];
                    let vocab = logits_f32.dims()[1];
                    let aligned_len = t_out.min(sample.target_ids.len()).max(1);
                    let aligned_logits = logits_f32.narrow(0, 0, aligned_len).map_err(map_ag)?;
                    let tgt_i32: Vec<i32> = (0..aligned_len)
                        .map(|i| {
                            let id = sample
                                .target_ids
                                .get(i)
                                .copied()
                                .unwrap_or(0)
                                .min((vocab - 1) as u32);
                            id as i32
                        })
                        .collect();
                    let dev = sample.mel.device().clone();
                    let tgt_t =
                        Tensor::from_slice_i32(&dev, &tgt_i32, [aligned_len]).map_err(map_t)?;
                    let ce = aligned_logits
                        .cross_entropy_logits(&tgt_t)
                        .map_err(map_ag)?;

                    let (loss, kl_opt) = if let Some(ref_p) = ref_p_opt
                        && self.config.kl_coef > 0.0
                    {
                        let log_p = aligned_logits.log_softmax(-1).map_err(map_ag)?;
                        let ref_v = Variable::constant(ref_p.clone());
                        let ref_log = ref_v
                            .clamp(1e-7, 1.0)
                            .map_err(map_ag)?
                            .log()
                            .map_err(map_ag)?;
                        let kl = ref_v
                            .mul(&ref_log.sub(&log_p).map_err(map_ag)?)
                            .map_err(map_ag)?
                            .sum_dim(-1, false)
                            .map_err(map_ag)?
                            .mean_all()
                            .map_err(map_ag)?;
                        let total = ce
                            .add(&kl.mul_scalar(self.config.kl_coef).map_err(map_ag)?)
                            .map_err(map_ag)?;
                        (total, Some(kl.data().clone()))
                    } else {
                        (ce.clone(), None)
                    };

                    loss.backward().map_err(map_ag)?;
                    (aligned_logits, ce, kl_opt, loss, tgt_i32)
                };

                if self.config.max_grad_norm > 0.0 {
                    let _ = clip_grad_norm(&all_trainable_params, self.config.max_grad_norm)
                        .map_err(map_opt)?;
                }
                opt.step().map_err(map_opt)?;
                bump_autocast_epoch();

                // Compute predicted token IDs on device (`[aligned_len]` I32 instead of copying
                // `[aligned_len, vocab_size]` F32 to host!).
                let pred_ids = aligned_logits.data().argmax(-1, false).map_err(map_t)?;
                detached_metrics.push(DetachedAsrStepMetrics {
                    total: loss.data().clone(),
                    ce: ce.data().clone(),
                    kl: kl_opt,
                    pred_ids,
                    tgt_i32,
                });
            }

            for m in detached_metrics {
                let total_val = m.total.to_vec_f32().map_err(map_t)?[0];
                let ce_val = m.ce.to_vec_f32().map_err(map_t)?[0];
                let kl_val = match m.kl {
                    Some(kt) => kt.to_vec_f32().map_err(map_t)?[0].max(0.0),
                    None => 0.0_f32,
                };
                let preds = m.pred_ids.to_vec_i32().map_err(map_t)?;
                for (&pred, &tgt) in preds.iter().zip(&m.tgt_i32) {
                    if pred == tgt {
                        ep_correct += 1;
                    }
                    ep_tokens += 1;
                }
                ep_total += f64::from(total_val);
                ep_ce += f64::from(ce_val);
                ep_kl += f64::from(kl_val);
            }

            let denom = samples.len() as f64;
            let metrics = AutAsrEpochMetrics {
                epoch: ep + 1,
                total_epochs: epochs,
                total_loss: (ep_total / denom) as f32,
                ce_loss: (ep_ce / denom) as f32,
                kl_loss: (ep_kl / denom) as f32,
                token_accuracy: (ep_correct as f32) / (ep_tokens.max(1) as f32),
                lr: lr_now,
            };
            on_epoch(&metrics);
            history.push(metrics);
        }

        Ok(history)
    }

    /// Exports trained weights to `out_dir` as standard Safetensors (`adapter_model.safetensors`
    /// when any submodule uses LoRA/DoRA/Freeze, or `model.safetensors` for all-Full/QAT) along
    /// with `adapter_config.json`.
    ///
    /// # Errors
    /// Propagates filesystem or serialization errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_safetensors(&self, out_dir: &Path) -> Result<AutAsrExportReport> {
        let is_full_model = matches!(
            (
                self.config.wrapper.encoder_policy,
                self.config.wrapper.projector_policy,
                self.config.wrapper.llm_policy,
            ),
            (
                SubmodulePolicy::Full | SubmodulePolicy::Qat,
                SubmodulePolicy::Full | SubmodulePolicy::Qat,
                SubmodulePolicy::Full | SubmodulePolicy::Qat,
            )
        );
        let weights_file = if is_full_model {
            "model.safetensors".to_owned()
        } else {
            "adapter_model.safetensors".to_owned()
        };

        let mut export_map: BTreeMap<String, Parameter<B>> = BTreeMap::new();
        if is_full_model {
            export_map = self.all_parameters();
        } else {
            for entry in self.optim_params() {
                export_map.insert(entry.name, entry.param);
            }
        }

        let mut raw_bufs: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(export_map.len());
        let mut total_params = 0_usize;
        for (name, param) in &export_map {
            let t = param.data();
            let shape = t.dims().to_vec();
            let vals = t.to_vec_f32().map_err(map_t)?;
            total_params += vals.len();
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            raw_bufs.push((name.clone(), shape, bytes));
        }

        let mut views = Vec::with_capacity(raw_bufs.len());
        for (name, shape, bytes) in &raw_bufs {
            let tv = TensorView::new(StDtype::F32, shape.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.push((name.as_str(), tv));
        }
        let st_bytes = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
            name: weights_file.clone(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        let tensor_count = raw_bufs.len();

        let meta_json = serde_json::json!({
            "arch": "aut-asr",
            "model_type": self.spec.model_type,
            "weights_file": weights_file,
            "rank": self.config.wrapper.adapter_rank,
            "alpha": self.config.wrapper.adapter_alpha,
            "encoder_policy": self.config.wrapper.encoder_policy,
            "projector_policy": self.config.wrapper.projector_policy,
            "llm_policy": self.config.wrapper.llm_policy,
            "spec": self.spec,
            "tensor_count": tensor_count,
            "total_params": total_params,
            "blake3": blake3_hex,
        });
        let meta_bytes = serde_json::to_vec_pretty(&meta_json)?;
        let weights_file_clone = weights_file.clone();

        write_atomic_dir_with(out_dir, |staging| {
            std::fs::write(staging.join(&weights_file_clone), &st_bytes)?;
            std::fs::write(staging.join("adapter_config.json"), &meta_bytes)?;
            Ok(())
        })?;

        Ok(AutAsrExportReport {
            weights_file,
            tensor_count,
            total_params,
            blake3_hex,
        })
    }
}

pub(crate) fn decode_safetensor_to_f32(name: &str, tv: &TensorView<'_>) -> Result<Vec<f32>> {
    match tv.dtype() {
        StDtype::F32 => Ok(tv
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        StDtype::BF16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect()),
        StDtype::F16 => Ok(tv
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported safetensors dtype {other:?} (expected F32/BF16/F16)"),
        }),
    }
}

#[allow(clippy::cast_precision_loss)]
fn cosine_epoch_lr(epoch: usize, total_epochs: usize, peak_lr: f32) -> f32 {
    if total_epochs <= 1 {
        return peak_lr;
    }
    let progress = (epoch as f32) / ((total_epochs - 1) as f32);
    let min_lr = peak_lr * 0.1;
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

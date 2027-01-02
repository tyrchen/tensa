use std::{
    collections::BTreeMap,
    path::Path,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

use tensa_autograd::{Variable, no_grad};
use tensa_core::{
    DType, DeviceKind,
    amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch},
};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    audio::{AutAsrSample, MultimodalSequence, build_multimodal_sequence},
    decoder::AutAsrTextDecoder,
    distill::{AutAsrTeacher, compute_response_topk_kl},
    io::{export_aut_asr_safetensors, load_aut_asr_safetensors_dir},
    map_ag, map_opt, map_t,
    plan::{AutAsrEpochMetrics, AutAsrExportReport, AutAsrStepMetrics, AutAsrTrainConfig},
    spec::AutAsrModelSpec,
};
use crate::{
    error::{LmTrainError, Result},
    multimodal::{AuTAudioTower, MultimodalProjector, MultimodalWrapper, NamedOptimParam},
};

/// End-to-end differentiable multimodal `AuT` (`Qwen3-ASR`) Trainer combining `AuTAudioTower`,
/// `MultimodalProjector`, `<|audio_pad|>` feature injection, full-depth causal Qwen3 decoder with
/// tied `embed_tokens`/`lm_head`, per-submodule delayed STE-QAT, gradient accumulation, lazy
/// CPU-to-GPU Mel streaming, and cross-model Teacher→Student Top-K logit KL distillation.
#[derive(Debug)]
pub struct AutAsrTrainer<B: PrimBackend + TrainBackend> {
    dev: Device<B>,
    spec: AutAsrModelSpec,
    wrapper: MultimodalWrapper<B, AuTAudioTower<B>>,
    decoder: AutAsrTextDecoder<B>,
    teacher: Option<AutAsrTeacher<B>>,
    config: AutAsrTrainConfig,
    qat_active: AtomicBool,
    global_step: AtomicU64,
}

impl<B: PrimBackend + TrainBackend> AutAsrTrainer<B> {
    /// Initializes an [`AutAsrTrainer`] on `dev` with independent `(encoder, projector, llm)`
    /// submodule policies, optional delayed mixed-precision QAT, and optional frozen multimodal
    /// teacher distillation.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if hyperparameters, dimensions, or teacher/adapter files
    /// are invalid.
    pub fn new(dev: &Device<B>, spec: AutAsrModelSpec, config: AutAsrTrainConfig) -> Result<Self> {
        spec.validate()?;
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
        if !config.kd_kl_coef.is_finite() || !(0.0..=1.0).contains(&config.kd_kl_coef) {
            return Err(LmTrainError::Config(format!(
                "ASR kd_kl_coef must be in [0.0, 1.0], got {}",
                config.kd_kl_coef
            )));
        }
        if !config.kd_temp.is_finite() || config.kd_temp <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "ASR kd_temp must be positive finite, got {}",
                config.kd_temp
            )));
        }
        if config.kd_topk == 0 {
            return Err(LmTrainError::Config("ASR kd_topk must be >= 1".to_owned()));
        }
        if config.teacher_lora.is_some() && config.teacher_model.is_none() {
            return Err(LmTrainError::Config(
                "ASR teacher_lora requires teacher_model".to_owned(),
            ));
        }

        let tower = AuTAudioTower::new(dev, spec.audio.clone(), &config.wrapper)?;
        let projector = MultimodalProjector::new(
            dev,
            spec.audio.d_model,
            spec.llm_hidden_size,
            &config.wrapper,
        )?;
        let wrapper = MultimodalWrapper::new(tower, projector, config.wrapper.clone());
        let decoder = AutAsrTextDecoder::new(dev, spec.clone(), &config.wrapper)?;

        let teacher = if let Some(ref teacher_dir) = config.teacher_model {
            let t = AutAsrTeacher::from_dir(dev, teacher_dir, config.teacher_lora.as_deref())?;
            if t.spec().llm_vocab_size != spec.llm_vocab_size {
                return Err(LmTrainError::Config(format!(
                    "teacher vocab_size ({}) != student vocab_size ({})",
                    t.spec().llm_vocab_size,
                    spec.llm_vocab_size
                )));
            }
            Some(t)
        } else {
            None
        };

        let init_qat_active = config.wrapper.qat_start_step == 0;
        let trainer = Self {
            dev: dev.clone(),
            spec,
            wrapper,
            decoder,
            teacher,
            config,
            qat_active: AtomicBool::new(init_qat_active),
            global_step: AtomicU64::new(0),
        };
        trainer.set_qat_active(init_qat_active);
        if let Some(ref init_dir) = trainer.config.init_adapter {
            trainer.load_safetensors_dir(init_dir, true)?;
        }
        Ok(trainer)
    }

    /// Returns the compute [`Device`] backing this trainer.
    #[must_use]
    pub const fn device(&self) -> &Device<B> {
        &self.dev
    }

    /// Returns the underlying [`AutAsrModelSpec`].
    #[must_use]
    pub const fn spec(&self) -> &AutAsrModelSpec {
        &self.spec
    }

    /// Returns the active [`AutAsrTrainConfig`].
    #[must_use]
    pub const fn config(&self) -> &AutAsrTrainConfig {
        &self.config
    }

    /// Returns the underlying [`AutAsrTextDecoder`].
    #[must_use]
    pub const fn decoder(&self) -> &AutAsrTextDecoder<B> {
        &self.decoder
    }

    /// Returns the attached frozen [`AutAsrTeacher`], if any.
    #[must_use]
    pub const fn teacher(&self) -> Option<&AutAsrTeacher<B>> {
        self.teacher.as_ref()
    }

    /// Attaches an in-memory frozen [`AutAsrTeacher`] for cross-model online distillation.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if teacher and student vocabulary sizes differ.
    pub fn attach_teacher(&mut self, teacher: AutAsrTeacher<B>) -> Result<()> {
        if teacher.spec().llm_vocab_size != self.spec.llm_vocab_size {
            return Err(LmTrainError::Config(format!(
                "teacher vocab_size ({}) != student vocab_size ({})",
                teacher.spec().llm_vocab_size,
                self.spec.llm_vocab_size
            )));
        }
        self.teacher = Some(teacher);
        Ok(())
    }

    /// Toggles delayed STE QAT activation across encoder, projector, tied embeddings, and decoder.
    pub fn set_qat_active(&self, active: bool) {
        self.qat_active.store(active, Ordering::Relaxed);
        self.wrapper.set_qat_active(active);
        self.decoder.set_qat_active(active);
    }

    /// Returns whether delayed STE QAT is currently active.
    #[must_use]
    pub fn is_qat_active(&self) -> bool {
        self.qat_active.load(Ordering::Relaxed)
    }

    /// Returns the number of completed optimizer steps.
    #[must_use]
    pub fn global_step(&self) -> u64 {
        self.global_step.load(Ordering::Relaxed)
    }

    /// Collects all trainable [`NamedOptimParam`] entries across encoder, projector, and full
    /// decoder (with tied `embed_tokens` registered at most once).
    #[must_use]
    pub fn optim_params(&self) -> Vec<NamedOptimParam<B>> {
        let mut out = self.wrapper.optim_params();
        self.decoder
            .collect_optim_params(self.config.wrapper.llm_lr_scale, &mut out);
        out
    }

    /// Collects all named [`Parameter`] handles (trainable and frozen) for checkpoint I/O.
    #[must_use]
    pub fn all_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = self.wrapper.all_parameters();
        self.decoder.collect_all_parameters(&mut out);
        out
    }

    /// Loads matching base or adapter tensors from `dir` (`adapter_model.safetensors`,
    /// `model.safetensors`, or sharded `*.safetensors`), supporting real HuggingFace `thinker.*`
    /// and `tensa-qwen3-asr` adapter key conventions.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] on shape mismatch or when `strict` is true and required
    /// tensors are missing.
    pub fn load_safetensors_dir(&self, dir: &Path, strict: bool) -> Result<usize> {
        let params = self.all_parameters();
        load_aut_asr_safetensors_dir(&params, dir, strict)
    }

    /// Runs the full multimodal autoregressive forward pass:
    /// `mel -> AuTAudioTower -> MultimodalProjector -> <|audio_pad|> splice -> N-layer Qwen3
    /// causal decoder -> tied lm_head`, returning `(full_logits [S, V], MultimodalSequence)`.
    ///
    /// # Errors
    /// Propagates autograd, WAV/Mel materialization, sequence framing, or shape errors.
    pub fn forward_multimodal(
        &self,
        sample: &AutAsrSample<B>,
    ) -> Result<(Variable<B>, MultimodalSequence)> {
        let mel = sample.materialize_mel(&self.dev)?;
        self.forward_multimodal_with_mel(sample, &mel)
    }

    /// Runs the full multimodal forward pass using an already-materialized device `mel` tensor.
    ///
    /// # Errors
    /// Propagates autograd, sequence framing, or shape errors.
    pub fn forward_multimodal_with_mel(
        &self,
        sample: &AutAsrSample<B>,
        mel: &Tensor<B>,
    ) -> Result<(Variable<B>, MultimodalSequence)> {
        let audio_embeds = self
            .wrapper
            .encode_and_project(&Variable::constant(mel.clone()))?;
        let audio_len = audio_embeds.dims()[1];
        let seq = build_multimodal_sequence(&self.spec, sample, audio_len)?;
        let logits =
            self.decoder
                .forward_with_audio(&seq.input_ids, &audio_embeds, seq.audio_token_id)?;
        Ok((logits, seq))
    }

    /// Convenience helper running `mel -> AudioTower -> Projector -> Decoder` over a single audio
    /// sequence with default placeholder framing, returning `[S, V]` logits.
    ///
    /// # Errors
    /// Propagates autograd or shape errors.
    pub fn forward_logits(&self, mel: &Tensor<B>) -> Result<Variable<B>> {
        let dummy_sample = AutAsrSample::new(mel.clone(), vec![1]);
        let (logits, _) = self.forward_multimodal_with_mel(&dummy_sample, mel)?;
        Ok(logits)
    }

    /// Trains over `samples`, invoking `on_epoch` at the end of every epoch.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if `samples` is empty or no parameters are trainable.
    pub fn fit<F>(
        &self,
        samples: &[AutAsrSample<B>],
        on_epoch: F,
    ) -> Result<Vec<AutAsrEpochMetrics>>
    where
        F: FnMut(&AutAsrEpochMetrics),
    {
        self.fit_with_callbacks(samples, |_| {}, on_epoch)
    }

    /// Trains over `samples` using multi-group `AdamW` (respecting per-submodule `lr_scale` and
    /// `apply_weight_decay`), gradient accumulation (`grad_accum`), optional step cap
    /// (`max_steps`), step-level linear warmup + cosine LR decay (`warmup_steps`), delayed
    /// mixed-precision STE-QAT (`qat_start_step`), lazy CPU-to-GPU Mel streaming, strict
    /// response-only shifted causal CE loss, and optional cross-model Teacher→Student online Top-K
    /// KL distillation or self-KL anchor regularization.
    ///
    /// Invokes `on_step` on step 1, every `config.log_every` optimizer steps, and the final step;
    /// invokes `on_epoch` at the end of each epoch.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] if `samples` is empty or no parameters are trainable.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn fit_with_callbacks<FS, FE>(
        &self,
        samples: &[AutAsrSample<B>],
        mut on_step: FS,
        mut on_epoch: FE,
    ) -> Result<Vec<AutAsrEpochMetrics>>
    where
        FS: FnMut(&AutAsrStepMetrics),
        FE: FnMut(&AutAsrEpochMetrics),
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

        let use_teacher_kd = self.teacher.is_some() && self.config.kd_kl_coef > 0.0;
        let ref_probs: Vec<Option<Tensor<B>>> = if !use_teacher_kd && self.config.kl_coef > 0.0 {
            let mut refs = Vec::with_capacity(samples.len());
            for s in samples {
                let p = if s.skip_kd {
                    None
                } else {
                    Some(no_grad(|| -> Result<Tensor<B>> {
                        let (logits, seq) = self.forward_multimodal(s)?;
                        let resp = logits
                            .narrow(0, seq.pred_start, seq.response_targets.len())
                            .map_err(map_ag)?;
                        let resp_f32 = if resp.dtype() != DType::F32 {
                            resp.to_dtype(DType::F32).map_err(map_ag)?
                        } else {
                            resp
                        };
                        let probs = resp_f32.softmax(-1).map_err(map_ag)?;
                        Ok(probs.data().clone())
                    })?)
                };
                refs.push(p);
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
        let grad_accum = self.config.grad_accum.max(1);
        let steps_per_epoch = samples.len().div_ceil(grad_accum);
        let raw_total_steps = epochs.saturating_mul(steps_per_epoch);
        let total_steps = self
            .config
            .max_steps
            .filter(|&m| m > 0)
            .map_or(raw_total_steps, |m| m.min(raw_total_steps));
        let log_every = self.config.log_every.max(1);
        let use_bf16 = self.dev.backend().caps().kind != DeviceKind::Cpu;
        let mut history = Vec::with_capacity(epochs);
        let mut fit_step = 0_usize;

        struct DetachedMicroMetrics<B: PrimBackend> {
            total: Tensor<B>,
            ce: Tensor<B>,
            kl: Option<Tensor<B>>,
            pred_ids: Tensor<B>,
            tgt_i32: Vec<i32>,
        }

        for ep in 0..epochs {
            if fit_step >= total_steps {
                break;
            }
            let mut ep_total = 0.0_f64;
            let mut ep_ce = 0.0_f64;
            let mut ep_kl = 0.0_f64;
            let mut ep_correct = 0_usize;
            let mut ep_tokens = 0_usize;
            let mut ep_samples = 0_usize;
            let mut last_lr = self.config.lr;

            for (sample_chunk, ref_chunk) in
                samples.chunks(grad_accum).zip(ref_probs.chunks(grad_accum))
            {
                if fit_step >= total_steps {
                    break;
                }
                let step_idx = self.global_step.load(Ordering::Relaxed);
                let qat_now = step_idx >= self.config.wrapper.qat_start_step;
                self.set_qat_active(qat_now);

                let lr_now = step_warmup_cosine_lr(
                    fit_step,
                    total_steps,
                    self.config.warmup_steps,
                    self.config.lr,
                );
                opt.set_lr(lr_now);
                last_lr = lr_now;
                opt.zero_grad();

                let micro_count = sample_chunk.len();
                let inv_micro = 1.0_f32 / (micro_count as f32);
                let mut window_metrics: Vec<DetachedMicroMetrics<B>> =
                    Vec::with_capacity(micro_count);

                for (sample, ref_p_opt) in sample_chunk.iter().zip(ref_chunk) {
                    // Lazy CPU->GPU Mel upload strictly scoped to this micro-step so large
                    // datasets consume ~0 persistent GPU VRAM.
                    let mel_gpu = sample.materialize_mel(&self.dev)?;

                    let teacher_topk = if use_teacher_kd && !sample.skip_kd {
                        if let Some(ref teacher) = self.teacher {
                            Some(teacher.forward_response_topk_with_mel(
                                sample,
                                &mel_gpu,
                                self.config.kd_temp,
                                self.config.kd_topk,
                            )?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let (resp_logits, ce, kl_opt, loss, tgt_i32) = {
                        let _amp_guard =
                            use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
                        let (full_logits, seq) =
                            self.forward_multimodal_with_mel(sample, &mel_gpu)?;
                        let full_f32 = if full_logits.dtype() != DType::F32 {
                            full_logits.to_dtype(DType::F32).map_err(map_ag)?
                        } else {
                            full_logits
                        };
                        let resp_len = seq.response_targets.len();
                        let resp_logits = full_f32
                            .narrow(0, seq.pred_start, resp_len)
                            .map_err(map_ag)?;
                        let tgt_i32: Vec<i32> =
                            seq.response_targets.iter().map(|&id| id as i32).collect();
                        let tgt_t = Tensor::from_slice_i32(&self.dev, &tgt_i32, [resp_len])
                            .map_err(map_t)?;
                        let ce = resp_logits.cross_entropy_logits(&tgt_t).map_err(map_ag)?;

                        let (loss, kl_opt) = if let Some((ref tids, ref tprobs)) = teacher_topk {
                            let kl = compute_response_topk_kl(
                                &resp_logits,
                                tids,
                                tprobs,
                                self.config.kd_temp,
                            )?;
                            let alpha = self.config.kd_kl_coef;
                            let ce_part = ce.mul_scalar(1.0 - alpha).map_err(map_ag)?;
                            let kl_part = kl.mul_scalar(alpha).map_err(map_ag)?;
                            let total = ce_part.add(&kl_part).map_err(map_ag)?;
                            (total, Some(kl.data().clone()))
                        } else if let Some(ref_p) = ref_p_opt
                            && self.config.kl_coef > 0.0
                            && !sample.skip_kd
                        {
                            let log_p = resp_logits.log_softmax(-1).map_err(map_ag)?;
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

                        let scaled_loss = if micro_count > 1 {
                            loss.mul_scalar(inv_micro).map_err(map_ag)?
                        } else {
                            loss.clone()
                        };
                        scaled_loss.backward().map_err(map_ag)?;
                        (resp_logits, ce, kl_opt, loss, tgt_i32)
                    };

                    let pred_ids = resp_logits.data().argmax(-1, false).map_err(map_t)?;
                    window_metrics.push(DetachedMicroMetrics {
                        total: loss.data().clone(),
                        ce: ce.data().clone(),
                        kl: kl_opt,
                        pred_ids,
                        tgt_i32,
                    });
                }

                if self.config.max_grad_norm > 0.0 {
                    let _ = clip_grad_norm(&all_trainable_params, self.config.max_grad_norm)
                        .map_err(map_opt)?;
                }
                opt.step().map_err(map_opt)?;
                self.global_step.fetch_add(1, Ordering::Relaxed);
                bump_autocast_epoch();
                fit_step += 1;

                // Read back scalar metrics once per optimizer step (bounding live GPU buffers to
                // O(grad_accum) rather than O(dataset_size)).
                let mut win_total = 0.0_f64;
                let mut win_ce = 0.0_f64;
                let mut win_kl = 0.0_f64;
                let mut win_correct = 0_usize;
                let mut win_tokens = 0_usize;
                for m in window_metrics {
                    let total_val = m.total.to_vec_f32().map_err(map_t)?[0];
                    let ce_val = m.ce.to_vec_f32().map_err(map_t)?[0];
                    let kl_val = match m.kl {
                        Some(kt) => kt.to_vec_f32().map_err(map_t)?[0].max(0.0),
                        None => 0.0_f32,
                    };
                    let preds = m.pred_ids.to_vec_i32().map_err(map_t)?;
                    for (&pred, &tgt) in preds.iter().zip(&m.tgt_i32) {
                        if pred == tgt {
                            win_correct += 1;
                        }
                        win_tokens += 1;
                    }
                    win_total += f64::from(total_val);
                    win_ce += f64::from(ce_val);
                    win_kl += f64::from(kl_val);
                }

                ep_total += win_total;
                ep_ce += win_ce;
                ep_kl += win_kl;
                ep_correct += win_correct;
                ep_tokens += win_tokens;
                ep_samples += micro_count;

                if fit_step == 1 || fit_step == total_steps || fit_step.is_multiple_of(log_every) {
                    let w_denom = micro_count as f64;
                    let step_metrics = AutAsrStepMetrics {
                        epoch: ep + 1,
                        total_epochs: epochs,
                        step: fit_step,
                        total_steps,
                        total_loss: (win_total / w_denom) as f32,
                        ce_loss: (win_ce / w_denom) as f32,
                        kl_loss: (win_kl / w_denom) as f32,
                        token_accuracy: (win_correct as f32) / (win_tokens.max(1) as f32),
                        lr: lr_now,
                        qat_active: self.is_qat_active(),
                    };
                    on_step(&step_metrics);
                }
            }

            if ep_samples > 0 {
                let denom = ep_samples as f64;
                let completed_step = self.global_step.load(Ordering::Relaxed) as usize;
                let metrics = AutAsrEpochMetrics {
                    epoch: ep + 1,
                    total_epochs: epochs,
                    step: completed_step,
                    total_steps,
                    total_loss: (ep_total / denom) as f32,
                    ce_loss: (ep_ce / denom) as f32,
                    kl_loss: (ep_kl / denom) as f32,
                    token_accuracy: (ep_correct as f32) / (ep_tokens.max(1) as f32),
                    lr: last_lr,
                    qat_active: self.is_qat_active(),
                };
                on_epoch(&metrics);
                history.push(metrics);
            }
        }

        Ok(history)
    }

    /// Exports trained weights to `out_dir` as clean unwrapped FP16/BF16 `model.safetensors`
    /// (for all-Full/QAT policies, zero wrapper keys, zero duplicate tied `lm_head.weight`) or
    /// `tensa-qwen3-asr`-compatible `adapter_model.safetensors` (for LoRA/DoRA/mixed policies).
    ///
    /// # Errors
    /// Propagates filesystem or serialization errors.
    pub fn export_safetensors(&self, out_dir: &Path) -> Result<AutAsrExportReport> {
        let all_params = self.all_parameters();
        let optim_params = self.optim_params();
        export_aut_asr_safetensors(
            &self.spec,
            &self.config,
            &all_params,
            &optim_params,
            out_dir,
        )
    }
}

/// Computes step-level linear warmup followed by cosine annealing down to `0.1 * peak_lr`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn step_warmup_cosine_lr(
    step_idx: usize,
    total_steps: usize,
    warmup_steps: usize,
    peak_lr: f32,
) -> f32 {
    if total_steps <= 1 {
        return peak_lr;
    }
    let wu = warmup_steps.min(total_steps.saturating_sub(1));
    if wu > 0 && step_idx < wu {
        return peak_lr * ((step_idx + 1) as f32) / (wu as f32);
    }
    let decay_steps = total_steps.saturating_sub(wu);
    if decay_steps <= 1 {
        return peak_lr;
    }
    let progress = (((step_idx - wu) as f32) / ((decay_steps - 1) as f32)).clamp(0.0, 1.0);
    let min_lr = peak_lr * 0.1;
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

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
    audio::{AutAsrAudioSource, AutAsrSample, MultimodalSequence, build_multimodal_sequence},
    decoder::AutAsrTextDecoder,
    distill::{AutAsrTeacher, compute_response_topk_kl, compute_weighted_response_topk_kl},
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
        let grad_ckpt = config.grad_checkpoint;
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
        trainer.set_grad_checkpoint(grad_ckpt);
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

    /// Enables or disables per-layer activation gradient checkpointing across AudioTower and
    /// Decoder layers.
    pub fn set_grad_checkpoint(&self, enabled: bool) {
        self.wrapper.set_grad_checkpoint(enabled);
        self.decoder.set_grad_checkpoint(enabled);
    }

    /// Returns whether per-layer activation gradient checkpointing is enabled.
    #[must_use]
    pub fn is_grad_checkpoint(&self) -> bool {
        self.decoder.is_grad_checkpoint()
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
        let loaded = load_aut_asr_safetensors_dir(&params, dir, strict)?;
        // Evict replaced random-init buffers so idle load scratch does not consume VRAM headroom.
        self.dev.trim_cache();
        Ok(loaded)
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

    /// Runs the multimodal forward pass projecting **ONLY** the supervised response positions
    /// through `lm_head`, returning `(resp_logits [L_resp, V], MultimodalSequence)`.
    ///
    /// # Errors
    /// Propagates autograd, sequence framing, or shape errors.
    pub fn forward_multimodal_response_with_mel(
        &self,
        sample: &AutAsrSample<B>,
        mel: &Tensor<B>,
    ) -> Result<(Variable<B>, MultimodalSequence)> {
        let audio_embeds = self
            .wrapper
            .encode_and_project(&Variable::constant(mel.clone()))?;
        let audio_len = audio_embeds.dims()[1];
        let seq = build_multimodal_sequence(&self.spec, sample, audio_len)?;
        let resp_logits = self.decoder.forward_response_logits_with_audio(
            &seq.input_ids,
            &audio_embeds,
            seq.audio_token_id,
            seq.pred_start,
            seq.response_targets.len(),
        )?;
        Ok((resp_logits, seq))
    }

    /// Runs the batched multimodal forward pass over `samples` and their materialized `mels`:
    /// zero-pad chunk-batched `AudioTower` -> packed `Projector` -> batched causal decoder ->
    /// gathered response-only `lm_head`, returning `(resp_logits [N_resp_total, V], seqs)`.
    ///
    /// # Errors
    /// Propagates autograd, sequence framing, or shape errors.
    pub fn forward_batch_response_with_mels(
        &self,
        samples: &[&AutAsrSample<B>],
        mels: &[Tensor<B>],
    ) -> Result<(Variable<B>, Vec<MultimodalSequence>)> {
        if samples.len() == 1 {
            let (logits, seq) = self.forward_multimodal_response_with_mel(samples[0], &mels[0])?;
            return Ok((logits, vec![seq]));
        }
        let mel_vars: Vec<Variable<B>> =
            mels.iter().map(|m| Variable::constant(m.clone())).collect();
        let audio_embeds = self.wrapper.encode_and_project_batch(&mel_vars)?;
        let mut seqs = Vec::with_capacity(samples.len());
        for (sample, a_emb) in samples.iter().zip(&audio_embeds) {
            seqs.push(build_multimodal_sequence(
                &self.spec,
                sample,
                a_emb.dims()[1],
            )?);
        }
        let seq_refs: Vec<&MultimodalSequence> = seqs.iter().collect();
        let resp_logits = self
            .decoder
            .forward_batch_response_logits(&seq_refs, &audio_embeds)?;
        Ok((resp_logits, seqs))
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
        let use_bf16 = self.dev.backend().caps().kind != DeviceKind::Cpu;
        let ref_probs: Vec<Option<Tensor<B>>> = if !use_teacher_kd && self.config.kl_coef > 0.0 {
            let mut refs = Vec::with_capacity(samples.len());
            for s in samples {
                let p = if s.skip_kd {
                    None
                } else {
                    Some(no_grad(|| -> Result<Tensor<B>> {
                        let _amp_guard =
                            use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
                        let mel = s.materialize_mel(&self.dev)?;
                        let (resp, _) = self.forward_multimodal_response_with_mel(s, &mel)?;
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

        let mut opt = AdamW::new(param_groups).with_8bit_state(self.config.adamw_8bit);
        let epochs = self.config.epochs.max(1);
        let batch_size = self.config.batch_size.max(1);
        let grad_accum = self.config.grad_accum.max(1);
        let micro_per_epoch = samples.len().div_ceil(batch_size);
        let steps_per_epoch = micro_per_epoch.div_ceil(grad_accum);
        let raw_total_steps = epochs.saturating_mul(steps_per_epoch);
        let total_steps = self
            .config
            .max_steps
            .filter(|&m| m > 0)
            .map_or(raw_total_steps, |m| m.min(raw_total_steps));
        let log_every = self.config.log_every.max(1);
        let mut history = Vec::with_capacity(epochs);
        let mut fit_step = 0_usize;

        // Precompute lightweight length estimates once for deterministic length-bucketed batching.
        let sample_est_lens: Vec<usize> = if batch_size > 1 {
            samples.iter().map(estimate_sample_length_key).collect()
        } else {
            Vec::new()
        };

        struct DetachedMicroMetrics<B: PrimBackend> {
            total: Tensor<B>,
            ce: Tensor<B>,
            kl: Option<Tensor<B>>,
            pred_ids: Tensor<B>,
            tgt_i32: Vec<i32>,
            sample_count: usize,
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

            let micro_batches = build_epoch_micro_batches(
                samples.len(),
                batch_size,
                &sample_est_lens,
                self.config.seed,
                ep,
            );

            for window in micro_batches.chunks(grad_accum) {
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

                let window_samples: usize = window.iter().map(Vec::len).sum();
                let mut window_metrics: Vec<DetachedMicroMetrics<B>> =
                    Vec::with_capacity(window.len());

                // Hold one `AutocastGuard` across the ENTIRE `grad_accum` window so the step-scoped
                // BF16 student weight-cast cache is reused across all micro-batches AND checkpoint
                // recomputations, clearing once right before `opt.step()` +
                // `bump_autocast_epoch()`.
                {
                    let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
                    for batch_indices in window {
                        let b_count = batch_indices.len();
                        let batch_samples: Vec<&AutAsrSample<B>> =
                            batch_indices.iter().map(|&idx| &samples[idx]).collect();
                        let mels_gpu: Vec<Tensor<B>> = batch_samples
                            .iter()
                            .map(|s| s.materialize_mel(&self.dev))
                            .collect::<Result<Vec<_>>>()?;

                        let micro_scale = (b_count as f32) / (window_samples.max(1) as f32);
                        let detached = self.run_micro_batch(
                            &batch_samples,
                            batch_indices,
                            &mels_gpu,
                            &ref_probs,
                            use_teacher_kd,
                            micro_scale,
                        )?;
                        window_metrics.push(DetachedMicroMetrics {
                            total: detached.0,
                            ce: detached.1,
                            kl: detached.2,
                            pred_ids: detached.3,
                            tgt_i32: detached.4,
                            sample_count: b_count,
                        });
                    }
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
                let mut win_samples = 0_usize;
                for m in window_metrics {
                    let w = m.sample_count as f64;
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
                    win_total += f64::from(total_val) * w;
                    win_ce += f64::from(ce_val) * w;
                    win_kl += f64::from(kl_val) * w;
                    win_samples += m.sample_count;
                }

                ep_total += win_total;
                ep_ce += win_ce;
                ep_kl += win_kl;
                ep_correct += win_correct;
                ep_tokens += win_tokens;
                ep_samples += win_samples;

                if fit_step == 1 || fit_step == total_steps || fit_step.is_multiple_of(log_every) {
                    if fit_step == 1 {
                        let a = self.dev.allocator_stats();
                        let tel = self.dev.backend().memory_telemetry();
                        tracing::info!(
                            step = fit_step,
                            adamw_8bit = self.config.adamw_8bit,
                            grad_checkpoint = self.config.grad_checkpoint,
                            alloc_live_mib = (a.live_bytes as f64) / (1024.0 * 1024.0),
                            alloc_peak_mib = (a.peak_live_bytes as f64) / (1024.0 * 1024.0),
                            alloc_cached_mib = (a.cached_bytes as f64) / (1024.0 * 1024.0),
                            device_free_mib = tel
                                .map(|t| (t.available_bytes as f64) / (1024.0 * 1024.0))
                                .unwrap_or(0.0),
                            device_total_mib = tel
                                .map(|t| (t.total_bytes as f64) / (1024.0 * 1024.0))
                                .unwrap_or(0.0),
                            "aut-asr step 1 VRAM snapshot"
                        );
                    }
                    let w_denom = win_samples.max(1) as f64;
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

    /// Executes one forward + backward micro-batch (batch size `>= 1`), returning strictly
    /// detached scalar metrics `(total_loss, ce_loss, kl_loss_opt, pred_ids, target_ids)` so no
    /// intermediate logits or autograd graphs are retained across micro-steps.
    #[allow(clippy::cast_precision_loss, clippy::type_complexity)]
    fn run_micro_batch(
        &self,
        batch_samples: &[&AutAsrSample<B>],
        batch_indices: &[usize],
        mels_gpu: &[Tensor<B>],
        ref_probs: &[Option<Tensor<B>>],
        use_teacher_kd: bool,
        micro_scale: f32,
    ) -> Result<(Tensor<B>, Tensor<B>, Option<Tensor<B>>, Tensor<B>, Vec<i32>)> {
        let b_count = batch_samples.len();
        let inv_b = 1.0_f32 / (b_count as f32);

        // Run batched BF16 Teacher strictly over non-`skip_kd` rows (0 FLOPs if all silence!).
        let kd_positions: Vec<usize> = if use_teacher_kd {
            batch_samples
                .iter()
                .enumerate()
                .filter_map(|(pos, s)| (!s.skip_kd).then_some(pos))
                .collect()
        } else {
            Vec::new()
        };
        let teacher_topk = if !kd_positions.is_empty()
            && let Some(ref teacher) = self.teacher
        {
            let kd_samples: Vec<&AutAsrSample<B>> =
                kd_positions.iter().map(|&p| batch_samples[p]).collect();
            let kd_mels: Vec<Tensor<B>> =
                kd_positions.iter().map(|&p| mels_gpu[p].clone()).collect();
            Some(teacher.forward_batch_response_topk_with_mels(
                &kd_samples,
                &kd_mels,
                self.config.kd_temp,
                self.config.kd_topk,
            )?)
        } else {
            None
        };

        let (resp_raw, seqs) = self.forward_batch_response_with_mels(batch_samples, mels_gpu)?;
        let resp_f32 = if resp_raw.dtype() != DType::F32 {
            resp_raw.to_dtype(DType::F32).map_err(map_ag)?
        } else {
            resp_raw
        };

        let mut all_tgt_i32 = Vec::new();
        let mut slice_ranges: Vec<(usize, usize)> = Vec::with_capacity(b_count);
        let mut off = 0_usize;
        for seq in &seqs {
            let rlen = seq.response_targets.len();
            slice_ranges.push((off, rlen));
            off += rlen;
            all_tgt_i32.extend(seq.response_targets.iter().map(|&id| id as i32));
        }

        // Exact sample-mean CE and per-sample `skip_kd` weighting matching `batch_size = 1`
        // + `grad_accum = B` algebraically even for unequal response lengths.
        let alpha = self.config.kd_kl_coef;
        let mut ce_sum: Option<Variable<B>> = None;
        let mut weighted_ce_sum: Option<Variable<B>> = None;
        let mut self_kl_sum: Option<Variable<B>> = None;

        for (b_pos, (&(start, rlen), &orig_idx)) in
            slice_ranges.iter().zip(batch_indices).enumerate()
        {
            let slice_logits = if b_count == 1 {
                resp_f32.clone()
            } else {
                resp_f32.narrow(0, start, rlen).map_err(map_ag)?
            };
            let tgt_slice = &all_tgt_i32[start..start + rlen];
            let tgt_t = Tensor::from_slice_i32(&self.dev, tgt_slice, [rlen]).map_err(map_t)?;
            let ce_b = slice_logits.cross_entropy_logits(&tgt_t).map_err(map_ag)?;
            ce_sum = Some(match ce_sum {
                Some(acc) => acc.add(&ce_b).map_err(map_ag)?,
                None => ce_b.clone(),
            });
            let ce_w = if use_teacher_kd && !batch_samples[b_pos].skip_kd {
                1.0 - alpha
            } else {
                1.0
            };
            let ce_weighted = if (ce_w - 1.0).abs() > f32::EPSILON {
                ce_b.mul_scalar(ce_w).map_err(map_ag)?
            } else {
                ce_b
            };
            weighted_ce_sum = Some(match weighted_ce_sum {
                Some(acc) => acc.add(&ce_weighted).map_err(map_ag)?,
                None => ce_weighted,
            });

            if !use_teacher_kd
                && self.config.kl_coef > 0.0
                && !batch_samples[b_pos].skip_kd
                && let Some(ref ref_p) = ref_probs[orig_idx]
            {
                let log_p = slice_logits.log_softmax(-1).map_err(map_ag)?;
                let ref_v = Variable::constant(ref_p.clone());
                let ref_log = ref_v
                    .clamp(1e-7, 1.0)
                    .map_err(map_ag)?
                    .log()
                    .map_err(map_ag)?;
                let kl_b = ref_v
                    .mul(&ref_log.sub(&log_p).map_err(map_ag)?)
                    .map_err(map_ag)?
                    .sum_dim(-1, false)
                    .map_err(map_ag)?
                    .mean_all()
                    .map_err(map_ag)?;
                self_kl_sum = Some(match self_kl_sum {
                    Some(acc) => acc.add(&kl_b).map_err(map_ag)?,
                    None => kl_b,
                });
            }
        }

        let ce_mean = ce_sum
            .ok_or_else(|| LmTrainError::InvalidInput("empty micro-batch".to_owned()))?
            .mul_scalar(inv_b)
            .map_err(map_ag)?;
        let weighted_ce_mean = weighted_ce_sum
            .ok_or_else(|| LmTrainError::InvalidInput("empty micro-batch".to_owned()))?
            .mul_scalar(inv_b)
            .map_err(map_ag)?;

        let (total_loss, kl_opt) = if let Some((ref tids, ref tprobs)) = teacher_topk {
            let m_kd = kd_positions.len();
            let (kd_logits, kl_var) = if m_kd == b_count && b_count == 1 {
                let kl = compute_response_topk_kl(&resp_f32, tids, tprobs, self.config.kd_temp)?;
                (resp_f32.clone(), kl)
            } else {
                let kd_logits = if m_kd == b_count {
                    resp_f32.clone()
                } else {
                    let slices: Vec<Variable<B>> = kd_positions
                        .iter()
                        .map(|&p| {
                            let (st, rl) = slice_ranges[p];
                            resp_f32.narrow(0, st, rl).map_err(map_ag)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if slices.len() == 1 {
                        slices.into_iter().next().ok_or_else(|| {
                            LmTrainError::InvalidInput("empty KD slices".to_owned())
                        })?
                    } else {
                        let refs: Vec<&Variable<B>> = slices.iter().collect();
                        Variable::cat(&refs, 0).map_err(map_ag)?
                    }
                };
                // Weight each token in KD sample `p` by `1 / L_p` so `ChunkedTopkKdLoss` computes
                // exact sample-mean `(1 / m_kd) * sum_{p in KD} kl_p` in ONE vectorized pass!
                let mut sw_vals = Vec::with_capacity(kd_logits.dims()[0]);
                for &p in &kd_positions {
                    let rlen = slice_ranges[p].1;
                    sw_vals.extend(std::iter::repeat_n(1.0_f32 / (rlen as f32), rlen));
                }
                let sw_t =
                    Tensor::from_slice_f32(&self.dev, &sw_vals, [sw_vals.len()]).map_err(map_t)?;
                let kl = compute_weighted_response_topk_kl(
                    &kd_logits,
                    tids,
                    tprobs,
                    self.config.kd_temp,
                    Some(&sw_t),
                )?;
                (kd_logits, kl)
            };
            let _ = kd_logits;
            let kd_frac = (m_kd as f32) * inv_b;
            let kl_for_log = if m_kd == b_count {
                kl_var.clone()
            } else {
                kl_var.mul_scalar(kd_frac).map_err(map_ag)?
            };
            let total = weighted_ce_mean
                .add(&kl_var.mul_scalar(alpha * kd_frac).map_err(map_ag)?)
                .map_err(map_ag)?;
            (total, Some(kl_for_log.data().clone()))
        } else if let Some(skl) = self_kl_sum {
            let kl_mean = skl.mul_scalar(inv_b).map_err(map_ag)?;
            let total = weighted_ce_mean
                .add(&kl_mean.mul_scalar(self.config.kl_coef).map_err(map_ag)?)
                .map_err(map_ag)?;
            (total, Some(kl_mean.data().clone()))
        } else {
            (weighted_ce_mean, None)
        };

        let scaled_loss = if (micro_scale - 1.0).abs() > f32::EPSILON {
            total_loss.mul_scalar(micro_scale).map_err(map_ag)?
        } else {
            total_loss.clone()
        };
        scaled_loss.backward().map_err(map_ag)?;

        let pred_ids = resp_f32.data().argmax(-1, false).map_err(map_t)?;
        Ok((
            total_loss.data().clone(),
            ce_mean.data().clone(),
            kl_opt,
            pred_ids,
            all_tgt_i32,
        ))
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

#[allow(clippy::disallowed_methods)]
fn estimate_sample_length_key<B: PrimBackend>(sample: &AutAsrSample<B>) -> usize {
    let audio_frames = match &sample.audio {
        AutAsrAudioSource::Tensor(t) => t.dims().get(3).copied().unwrap_or(0),
        AutAsrAudioSource::CpuMel { num_frames, .. } => *num_frames,
        AutAsrAudioSource::WavPath { path, .. } => std::fs::metadata(path)
            .map(|m| (m.len().saturating_sub(44) / 320) as usize)
            .unwrap_or(0),
    };
    audio_frames.saturating_add(sample.target_ids.len().saturating_mul(8))
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Builds per-epoch micro-batch index lists. For `batch_size == 1`, preserves exact dataset order;
/// for `batch_size > 1`, sorts samples by estimated length into compact buckets so padding is
/// minimal, then shuffles bucket order deterministically via `seed ^ epoch`.
fn build_epoch_micro_batches(
    num_samples: usize,
    batch_size: usize,
    est_lens: &[usize],
    seed: u64,
    epoch: usize,
) -> Vec<Vec<usize>> {
    let b = batch_size.max(1);
    if b == 1 {
        return (0..num_samples).map(|i| vec![i]).collect();
    }
    let mut order: Vec<usize> = (0..num_samples).collect();
    order.sort_by_key(|&i| (est_lens.get(i).copied().unwrap_or(0), i));
    let mut buckets: Vec<Vec<usize>> = order.chunks(b).map(<[usize]>::to_vec).collect();
    if buckets.len() > 1 {
        let mut rng = seed ^ ((epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for i in (1..buckets.len()).rev() {
            let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
            buckets.swap(i, j);
        }
    }
    buckets
}

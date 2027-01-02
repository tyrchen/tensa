//! End-to-End Generic Vision-Language Model (VLM) SFT Trainer (`VlmSftTrainer<B>`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::Instant,
};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_autograd::{Fp8LinearStats, Variable};
use tensa_core::{
    DType, DeviceKind,
    amp::{AutocastGuard, AutocastPolicy, bump_autocast_epoch},
};
use tensa_nn::Parameter;
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tensa_optim::{AdamW, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    MultimodalProjector, MultimodalWrapper, NamedOptimParam, map_ag, map_t,
    vision_tower::VisionTowerEncoder,
    vlm_data::VlmSftExample,
    vlm_decoder::VlmTextDecoder,
    vlm_policy::{LlmTrainPolicy, ProjectorTrainPolicy, VisionTrainPolicy},
    vlm_spec::{
        VlmEpochMetrics, VlmExportReport, VlmModelSpec, VlmSftConfig, VlmStepMetrics,
        VlmTrainReport,
    },
};
use crate::{
    artifact::{
        ARTIFACT_SCHEMA_V1, ArtifactEvalSummary, ArtifactKind, SealArtifactParams,
        seal_artifact_dir,
    },
    asr_train::step_warmup_cosine_lr,
    checkpoint::write_atomic_dir_with,
    error::{LmTrainError, Result},
    fp8_delayed::TrainPrecision,
    template::ChatTemplate,
};

/// End-to-End Generic VLM Multimodal SFT Trainer combining `MultimodalWrapper<B,
/// VisionTowerEncoder<B>>` and `VlmTextDecoder<B>`.
#[derive(Debug)]
pub struct VlmSftTrainer<B: PrimBackend + TrainBackend> {
    dev: Device<B>,
    spec: VlmModelSpec,
    wrapper: MultimodalWrapper<B, VisionTowerEncoder<B>>,
    decoder: VlmTextDecoder<B>,
    config: VlmSftConfig,
    qat_active: AtomicBool,
    global_step: AtomicU64,
}

impl<B: PrimBackend + TrainBackend> VlmSftTrainer<B> {
    /// Constructs a new [`VlmSftTrainer`] on `dev`.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid model spec, hyperparameters, or allocation
    /// errors.
    pub fn new(dev: &Device<B>, spec: VlmModelSpec, config: VlmSftConfig) -> Result<Self> {
        spec.validate()?;
        config.validate()?;

        let wrapper_cfg = config.submodules.to_wrapper_config();
        let encoder = VisionTowerEncoder::new(dev, spec.vision.clone(), &wrapper_cfg)?;
        let projector = MultimodalProjector::new(
            dev,
            encoder.output_dim(),
            spec.llm.hidden_size,
            &wrapper_cfg,
        )?;
        let wrapper = MultimodalWrapper::new(encoder, projector, wrapper_cfg);
        let decoder =
            VlmTextDecoder::new(dev, spec.llm.clone(), &config.submodules, config.precision)?;

        let init_qat =
            config.submodules.qat_bits.is_some() && config.submodules.qat_start_step == 0;
        wrapper.set_qat_active(init_qat);
        decoder.set_qat_active(init_qat);
        wrapper.set_grad_checkpoint(config.grad_checkpoint);
        decoder.set_grad_checkpoint(config.grad_checkpoint);

        Ok(Self {
            dev: dev.clone(),
            spec,
            wrapper,
            decoder,
            config,
            qat_active: AtomicBool::new(init_qat),
            global_step: AtomicU64::new(0),
        })
    }

    /// Returns the compute [`Device`].
    #[must_use]
    pub const fn device(&self) -> &Device<B> {
        &self.dev
    }

    /// Returns the [`VlmModelSpec`].
    #[must_use]
    pub const fn spec(&self) -> &VlmModelSpec {
        &self.spec
    }

    /// Returns the active [`VlmSftConfig`].
    #[must_use]
    pub const fn config(&self) -> &VlmSftConfig {
        &self.config
    }

    /// Returns the underlying [`MultimodalWrapper`].
    #[must_use]
    pub const fn wrapper(&self) -> &MultimodalWrapper<B, VisionTowerEncoder<B>> {
        &self.wrapper
    }

    /// Returns the completed optimizer step count.
    #[must_use]
    pub fn global_step(&self) -> u64 {
        self.global_step.load(Ordering::Relaxed)
    }

    /// Returns cumulative FP8 linear GEMM statistics across the decoder.
    #[must_use]
    pub fn fp8_stats(&self) -> Fp8LinearStats {
        self.decoder.fp8_stats()
    }

    /// Collects all trainable [`NamedOptimParam`] entries across Vision, Projector, and LLM with
    /// their assigned per-submodule `lr_scale`.
    #[must_use]
    pub fn optim_params(&self) -> Vec<NamedOptimParam<B>> {
        let mut out = self.wrapper.optim_params();
        self.decoder
            .collect_optim_params(self.config.submodules.llm_lr_scale, &mut out);
        out
    }

    /// Returns all named parameters (trainable + frozen) across Vision, Projector, and LLM.
    #[must_use]
    pub fn all_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = self.wrapper.all_parameters();
        self.decoder.collect_all_parameters(&mut out);
        out
    }

    /// Returns all Vision Tower parameters (trainable + frozen).
    #[must_use]
    pub fn vision_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        super::ModalityEncoder::collect_all_parameters(&self.wrapper.encoder, &mut out);
        out
    }

    /// Returns all Multimodal Projector parameters (trainable + frozen).
    #[must_use]
    pub fn projector_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        self.wrapper.projector.collect_all_parameters(&mut out);
        out
    }

    /// Returns all Causal LM backbone parameters (trainable + frozen).
    #[must_use]
    pub fn llm_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = BTreeMap::new();
        self.decoder.collect_all_parameters(&mut out);
        out
    }

    /// Loads matching base or adapter Safetensors weights from `dir` (`*.safetensors`).
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] on shape mismatch or unreadable Safetensors files.
    #[allow(clippy::disallowed_methods)]
    pub fn load_safetensors_dir(&self, dir: &Path, strict: bool) -> Result<usize> {
        let mut files = Vec::new();
        if dir.is_dir() {
            for entry in fs::read_dir(dir)?.flatten() {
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
                    reason: "no .safetensors file found".to_owned(),
                });
            }
            return Ok(0);
        }

        let params = self.all_parameters();
        let mut loaded = 0_usize;
        for fpath in files {
            let raw = fs::read(&fpath)?;
            let st = SafeTensors::deserialize(&raw).map_err(|e| LmTrainError::Weight {
                name: fpath.display().to_string(),
                reason: e.to_string(),
            })?;
            for (name, param) in &params {
                let candidates = [
                    name.clone(),
                    name.replace("vision_tower.", "visual."),
                    name.replace("projector.", "multi_modal_projector."),
                    name.replace(".lora_a", ".lora_A.weight"),
                    name.replace(".lora_b", ".lora_B.weight"),
                ];
                let Some(tv) = candidates.iter().find_map(|k| st.tensor(k).ok()) else {
                    continue;
                };
                let expected = param.data().dims().to_vec();
                if tv.shape() != expected.as_slice() {
                    return Err(LmTrainError::Weight {
                        name: name.clone(),
                        reason: format!(
                            "shape mismatch: file {:?} vs model {expected:?}",
                            tv.shape()
                        ),
                    });
                }
                let f32_vals = decode_st_to_f32(name, &tv)?;
                let t = Tensor::from_slice_f32(&self.dev, &f32_vals, expected).map_err(map_t)?;
                param.set_data(t);
                loaded += 1;
            }
        }
        Ok(loaded)
    }

    /// Runs the full multimodal forward pass (`VisionTowerEncoder -> MultimodalProjector ->
    /// image-span splice -> VlmTextDecoder`), returning `[seq_len, vocab_size]` logits.
    ///
    /// # Errors
    /// Propagates autograd, tensor, or shape errors.
    pub fn forward_example(&self, ex: &VlmSftExample) -> Result<Variable<B>> {
        let mut image_embeds = Vec::with_capacity(ex.images.len());
        for img in &ex.images {
            let img_t = img.to_tensor(&self.dev)?;
            let proj = self
                .wrapper
                .encode_and_project(&Variable::constant(img_t))?;
            image_embeds.push(proj);
        }
        self.decoder.forward_with_images(
            &ex.input_ids,
            &image_embeds,
            &ex.image_spans,
            &ex.mrope_positions,
        )
    }

    /// Computes exact assistant-only causal SFT cross-entropy loss on `ex`, returning
    /// `(loss_scalar_var, supervised_token_count)`.
    ///
    /// Every system, user, vision-boundary, and image-placeholder position (`target == -100`) is
    /// excluded before cross-entropy computation so zero loss or gradient ever comes from
    /// non-assistant tokens.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if `ex` has zero supervised tokens.
    pub fn compute_sft_loss(&self, ex: &VlmSftExample) -> Result<(Variable<B>, usize)> {
        let logits = self.forward_example(ex)?;
        let logits_f32 = if logits.dtype() != DType::F32 {
            logits.to_dtype(DType::F32).map_err(map_ag)?
        } else {
            logits
        };

        let mut sup_positions = Vec::new();
        let mut sup_targets = Vec::new();
        for (pos, &tgt) in ex.targets.iter().enumerate() {
            if tgt != CCE_IGNORE_INDEX {
                sup_positions.push(pos);
                sup_targets.push(tgt as i32);
            }
        }
        if sup_positions.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "VlmSftExample has 0 supervised assistant tokens".to_owned(),
            ));
        }

        // Gather only supervised assistant logit rows (contiguous slice fast-path when possible).
        let is_contiguous = sup_positions.windows(2).all(|w| w[1] == w[0] + 1);
        let sup_logits = if is_contiguous {
            logits_f32
                .narrow(0, sup_positions[0], sup_positions.len())
                .map_err(map_ag)?
        } else {
            let mut rows = Vec::with_capacity(sup_positions.len());
            for pos in &sup_positions {
                rows.push(logits_f32.narrow(0, *pos, 1).map_err(map_ag)?);
            }
            let refs: Vec<&Variable<B>> = rows.iter().collect();
            Variable::cat(&refs, 0).map_err(map_ag)?
        };

        let tgt_t =
            Tensor::from_slice_i32(&self.dev, &sup_targets, [sup_targets.len()]).map_err(map_t)?;
        let loss = sup_logits.cross_entropy_logits(&tgt_t).map_err(map_ag)?;
        Ok((loss, sup_targets.len()))
    }

    /// Trains over `examples` with default silent callbacks.
    ///
    /// # Errors
    /// Propagates dataset, autograd, or optimizer errors.
    pub fn fit(&self, examples: &[VlmSftExample]) -> Result<VlmTrainReport> {
        self.fit_with_control(examples, |_| {}, |_| {}, || false)
    }

    /// Trains end-to-end over `examples` with step/epoch callbacks and cooperative cancellation.
    ///
    /// # Errors
    /// Returns [`LmTrainError::InvalidInput`] if `examples` is empty or [`LmTrainError::Config`]
    /// if all submodules are frozen (`0` trainable parameters).
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn fit_with_control<FS, FE, FC>(
        &self,
        examples: &[VlmSftExample],
        mut on_step: FS,
        mut on_epoch: FE,
        mut should_stop: FC,
    ) -> Result<VlmTrainReport>
    where
        FS: FnMut(&VlmStepMetrics),
        FE: FnMut(&VlmEpochMetrics),
        FC: FnMut() -> bool,
    {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "VlmSftTrainer::fit requires at least 1 example".to_owned(),
            ));
        }
        let optim_entries = self.optim_params();
        if optim_entries.is_empty() {
            return Err(LmTrainError::Config(
                "all VLM submodules are frozen (0 trainable parameters)".to_owned(),
            ));
        }

        let trainable_params: usize = optim_entries.iter().map(|e| e.param.data().numel()).sum();

        // Build per-submodule AdamW parameter groups keyed by `(lr_scale_bits,
        // apply_weight_decay)`.
        type Bucket<B> = (f32, bool, Vec<Parameter<B>>);
        let mut buckets: BTreeMap<(u32, bool), Bucket<B>> = BTreeMap::new();
        for entry in &optim_entries {
            let key = (entry.lr_scale.to_bits(), entry.apply_weight_decay);
            let bucket = buckets
                .entry(key)
                .or_insert_with(|| (entry.lr_scale, entry.apply_weight_decay, Vec::new()));
            bucket.2.push(entry.param.clone());
        }
        let param_groups: Vec<ParamGroup<B>> = buckets
            .into_values()
            .map(|(lr_scale, apply_wd, params)| {
                let wd = if apply_wd {
                    self.config.weight_decay
                } else {
                    0.0
                };
                ParamGroup::new(params, self.config.lr, wd).with_lr_scale(lr_scale)
            })
            .collect();
        let all_trainable: Vec<Parameter<B>> =
            optim_entries.iter().map(|e| e.param.clone()).collect();

        let mut opt = AdamW::new(param_groups).with_8bit_state(self.config.optimizer_8bit);
        let epochs = self.config.epochs.max(1);
        let grad_accum = self.config.grad_accum.max(1);
        let steps_per_epoch = examples.len().div_ceil(grad_accum);
        let raw_total = epochs.saturating_mul(steps_per_epoch);
        let total_steps = self
            .config
            .max_steps
            .filter(|&m| m > 0)
            .map_or(raw_total, |m| m.min(raw_total));
        let log_every = self.config.log_every.max(1);
        let use_bf16 = self.dev.backend().caps().kind != DeviceKind::Cpu
            && matches!(
                self.config.precision,
                TrainPrecision::Bf16 | TrainPrecision::Fp8Delayed(_)
            );

        let t_start = Instant::now();
        let mut history = Vec::with_capacity(epochs);
        let mut step_done = 0_usize;
        let mut initial_loss = 0.0_f32;
        let mut final_loss = 0.0_f32;
        let mut total_sup_tokens = 0_usize;
        let mut total_images = 0_usize;
        let mut epochs_completed = 0_usize;

        for ep in 0..epochs {
            if step_done >= total_steps || should_stop() {
                break;
            }
            let ep_t0 = Instant::now();
            let mut ep_loss_sum = 0.0_f64;
            let mut ep_steps = 0_usize;
            let mut ep_tokens = 0_usize;
            let mut ep_images = 0_usize;
            let mut last_lr = self.config.lr;

            // Deterministic per-epoch permutation of example indices.
            let mut indices: Vec<usize> = (0..examples.len()).collect();
            shuffle_deterministic(&mut indices, self.config.seed.wrapping_add(ep as u64));

            for chunk in indices.chunks(grad_accum) {
                if step_done >= total_steps || should_stop() {
                    break;
                }
                let step_t0 = Instant::now();
                let gstep = self.global_step.load(Ordering::Relaxed);
                let qat_now = self.config.submodules.qat_bits.is_some()
                    && gstep >= self.config.submodules.qat_start_step;
                self.qat_active.store(qat_now, Ordering::Relaxed);
                self.wrapper.set_qat_active(qat_now);
                self.decoder.set_qat_active(qat_now);

                let lr_now = step_warmup_cosine_lr(
                    step_done,
                    total_steps,
                    self.config.warmup_steps,
                    self.config.lr,
                );
                opt.set_lr(lr_now);
                last_lr = lr_now;
                opt.zero_grad();

                let mut step_loss_acc = 0.0_f64;
                let mut step_sup = 0_usize;
                let mut step_imgs = 0_usize;
                let mut step_seq_toks = 0_usize;
                let micro_scale = 1.0_f32 / (chunk.len().max(1) as f32);
                let mut step_finite = true;

                {
                    let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
                    for &idx in chunk {
                        let ex = &examples[idx];
                        let (loss_var, sup_cnt) = self.compute_sft_loss(ex)?;
                        let loss_val = loss_var.data().to_vec_f32().map_err(map_t)?[0];
                        if !loss_val.is_finite() {
                            step_finite = false;
                            break;
                        }
                        let scaled = if (micro_scale - 1.0).abs() > f32::EPSILON {
                            loss_var.mul_scalar(micro_scale).map_err(map_ag)?
                        } else {
                            loss_var
                        };
                        scaled.backward().map_err(map_ag)?;
                        step_loss_acc += f64::from(loss_val) * f64::from(micro_scale);
                        step_sup += sup_cnt;
                        step_imgs += ex.images.len();
                        step_seq_toks += ex.seq_len();
                    }
                }

                // Guarded AdamW step: skip parameter update on non-finite loss or gradient norm.
                let mut grad_norm_val = 0.0_f32;
                if step_finite && self.config.max_grad_norm > 0.0 {
                    let gn = clip_grad_norm(&all_trainable, self.config.max_grad_norm)
                        .map_err(|e| LmTrainError::Config(e.to_string()))?;
                    grad_norm_val = gn;
                    if !gn.is_finite() {
                        step_finite = false;
                    }
                }
                if step_finite {
                    opt.step()
                        .map_err(|e| LmTrainError::Config(e.to_string()))?;
                } else {
                    opt.zero_grad();
                }

                self.global_step.fetch_add(1, Ordering::Relaxed);
                bump_autocast_epoch();
                step_done += 1;

                let step_loss = step_loss_acc as f32;
                if step_done == 1 {
                    initial_loss = step_loss;
                }
                final_loss = step_loss;
                ep_loss_sum += step_loss_acc;
                ep_steps += 1;
                ep_tokens += step_sup;
                ep_images += step_imgs;
                total_sup_tokens += step_sup;
                total_images += step_imgs;

                if step_done == 1 || step_done == total_steps || step_done.is_multiple_of(log_every)
                {
                    let dt = step_t0.elapsed().as_secs_f64().max(1e-6);
                    let m = VlmStepMetrics {
                        epoch: ep + 1,
                        total_epochs: epochs,
                        step: step_done,
                        total_steps,
                        loss: step_loss,
                        lr: lr_now,
                        grad_norm: grad_norm_val,
                        tok_per_sec: (step_seq_toks as f64) / dt,
                        img_per_sec: (step_imgs as f64) / dt,
                        supervised_tokens: step_sup,
                        images_seen: step_imgs,
                        vision_policy: self.config.submodules.vision_policy.label().to_owned(),
                        projector_policy: self
                            .config
                            .submodules
                            .projector_policy
                            .label()
                            .to_owned(),
                        llm_policy: self.config.submodules.llm_policy.label().to_owned(),
                        precision: self.config.precision.as_str().to_owned(),
                        qat_active: qat_now,
                    };
                    on_step(&m);
                }
            }

            if ep_steps > 0 {
                epochs_completed += 1;
                let ep_dt = ep_t0.elapsed().as_secs_f64().max(1e-6);
                let em = VlmEpochMetrics {
                    epoch: ep + 1,
                    total_epochs: epochs,
                    step: step_done,
                    total_steps,
                    mean_loss: (ep_loss_sum / (ep_steps as f64)) as f32,
                    lr: last_lr,
                    tokens_seen: ep_tokens,
                    images_seen: ep_images,
                    elapsed_secs: ep_dt,
                    tok_per_sec: (ep_tokens as f64) / ep_dt,
                    img_per_sec: (ep_images as f64) / ep_dt,
                };
                on_epoch(&em);
                history.push(em);
            }
        }

        let fp8_st = self.fp8_stats();
        Ok(VlmTrainReport {
            arch: self.spec.arch,
            model_type: self.spec.model_type.clone(),
            steps_completed: step_done,
            epochs_completed,
            initial_loss,
            final_loss,
            total_supervised_tokens: total_sup_tokens,
            total_images,
            trainable_params,
            vision_policy: self.config.submodules.vision_policy.label().to_owned(),
            projector_policy: self.config.submodules.projector_policy.label().to_owned(),
            llm_policy: self.config.submodules.llm_policy.label().to_owned(),
            precision: self.config.precision.as_str().to_owned(),
            fp8_gemms: fp8_st
                .hw_fp8_gemms
                .saturating_add(fp8_st.emulated_fp8_gemms),
            elapsed_secs: t_start.elapsed().as_secs_f64(),
            history,
        })
    }

    /// Exports trainable delta weights (LoRA adapters + unfrozen projector/vision weights) into
    /// `out_dir` as a sealed `tensa.artifact/1` bundle ready for `BlueprintVlmPlugin` hot-mount.
    ///
    /// Writes:
    /// - `adapter_model.safetensors` (or `model.safetensors` when all submodules are `Full`),
    /// - `adapter_config.json` (PEFT + `BlueprintVlmPlugin` multimodal metadata),
    /// - `tensa_artifact.json` (SHA-256 checksums, chat-template probe, and tokenizer digest).
    ///
    /// # Errors
    /// Propagates serialization, atomic file write, or artifact sealing errors.
    #[allow(clippy::disallowed_methods)]
    pub fn export_artifact(
        &self,
        out_dir: &Path,
        chat_template: Option<&ChatTemplate>,
        tokenizer_json_path: Option<&Path>,
        eval_summary: Option<ArtifactEvalSummary>,
    ) -> Result<VlmExportReport> {
        let is_full_weights = matches!(
            self.config.submodules.vision_policy,
            VisionTrainPolicy::Full
        ) && matches!(
            self.config.submodules.projector_policy,
            ProjectorTrainPolicy::Full
        ) && matches!(
            self.config.submodules.llm_policy,
            LlmTrainPolicy::Full | LlmTrainPolicy::Fp8Delayed { .. }
        );
        let weights_file = if is_full_weights {
            "model.safetensors"
        } else {
            "adapter_model.safetensors"
        };
        let artifact_kind = if self.config.submodules.qat_bits.is_some() {
            ArtifactKind::QuantizedQat
        } else if is_full_weights {
            ArtifactKind::FullWeights
        } else {
            ArtifactKind::PeftLora
        };

        let trainable = self.optim_params();
        let mut raw_buffers: Vec<(String, Vec<usize>, Vec<u8>)> =
            Vec::with_capacity(trainable.len());
        let mut exported_params = 0_usize;
        for entry in &trainable {
            let export_key = canonical_vlm_export_key(&entry.name);
            let dims = entry.param.data().dims().to_vec();
            let f32_vals = entry.param.data().to_vec_f32().map_err(map_t)?;
            exported_params += f32_vals.len();
            let mut bytes = Vec::with_capacity(f32_vals.len() * 2);
            for v in f32_vals {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            raw_buffers.push((export_key, dims, bytes));
        }

        let mut views: Vec<(String, TensorView<'_>)> = Vec::with_capacity(raw_buffers.len());
        for (name, dims, bytes) in &raw_buffers {
            let view = TensorView::new(StDtype::BF16, dims.clone(), bytes).map_err(|e| {
                LmTrainError::Weight {
                    name: name.clone(),
                    reason: e.to_string(),
                }
            })?;
            views.push((name.clone(), view));
        }
        let st_bytes = safetensors::serialize(views, None).map_err(|e| LmTrainError::Weight {
            name: weights_file.to_owned(),
            reason: e.to_string(),
        })?;

        let (lora_rank, lora_alpha) = match (
            self.config.submodules.llm_policy,
            self.config.submodules.vision_policy,
            self.config.submodules.projector_policy,
        ) {
            (LlmTrainPolicy::Lora { rank, alpha }, _, _)
            | (LlmTrainPolicy::QLora { rank, alpha, .. }, _, _)
            | (_, VisionTrainPolicy::Lora { rank, alpha }, _)
            | (_, _, ProjectorTrainPolicy::Lora { rank, alpha }) => (rank, alpha),
            _ => (0, 0.0),
        };
        let mut modules_to_save = Vec::new();
        if matches!(
            self.config.submodules.projector_policy,
            ProjectorTrainPolicy::Full
        ) {
            modules_to_save.push("multi_modal_projector");
        }
        if matches!(
            self.config.submodules.vision_policy,
            VisionTrainPolicy::Full
        ) {
            modules_to_save.push("visual");
        }

        let adapter_cfg = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": lora_rank,
            "lora_alpha": lora_alpha,
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ],
            "modules_to_save": modules_to_save,
            "base_model_name_or_path": self.config.base_model_id,
            "vlm_multimodal": {
                "arch": self.spec.arch.as_str(),
                "model_type": self.spec.model_type,
                "vision_policy": self.config.submodules.vision_policy.label(),
                "projector_policy": self.config.submodules.projector_policy.label(),
                "llm_policy": self.config.submodules.llm_policy.label(),
                "precision": self.config.precision.as_str(),
                "image_token_id": self.spec.image_token_id,
                "spatial_merge_size": self.spec.vision.spatial_merge_size,
                "patch_size": self.spec.vision.patch_size,
            }
        });
        let adapter_cfg_bytes = serde_json::to_vec_pretty(&adapter_cfg)?;

        write_atomic_dir_with(out_dir, |stage| {
            fs::write(stage.join(weights_file), &st_bytes)?;
            fs::write(stage.join("adapter_config.json"), &adapter_cfg_bytes)?;
            Ok(())
        })?;

        let default_tpl = ChatTemplate::fallback_chatml();
        let tpl = chat_template.unwrap_or(&default_tpl);
        let manifest = seal_artifact_dir(
            out_dir,
            &SealArtifactParams {
                kind: artifact_kind,
                model_type: &self.spec.model_type,
                base_model_id: self.config.base_model_id.as_deref(),
                base_model_revision: None,
                chat_template: tpl,
                tokenizer: None,
                tokenizer_json_path,
                step: self.global_step(),
                trainable_params: Some(exported_params as u64),
                eval_summary,
            },
        )?;

        Ok(VlmExportReport {
            out_dir: out_dir.to_path_buf(),
            weights_file: weights_file.to_owned(),
            tensor_count: raw_buffers.len(),
            exported_params,
            manifest_schema: ARTIFACT_SCHEMA_V1.to_owned(),
            artifact_kind,
            manifest_files: manifest.files.len(),
        })
    }
}

fn canonical_vlm_export_key(internal: &str) -> String {
    let mapped = if let Some(rest) = internal.strip_prefix("vision_tower.") {
        format!("visual.{rest}")
    } else if let Some(rest) = internal.strip_prefix("projector.") {
        format!("multi_modal_projector.{rest}")
    } else {
        internal.to_owned()
    };
    if let Some(pfx) = mapped.strip_suffix(".lora_a") {
        format!("{pfx}.lora_A.weight")
    } else if let Some(pfx) = mapped.strip_suffix(".lora_b") {
        format!("{pfx}.lora_B.weight")
    } else {
        mapped
    }
}

fn decode_st_to_f32(name: &str, tv: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = tv.data();
    match tv.dtype() {
        StDtype::F32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        StDtype::BF16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        StDtype::F16 => Ok(data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect()),
        other => Err(LmTrainError::Weight {
            name: name.to_owned(),
            reason: format!("unsupported safetensors dtype {other:?}"),
        }),
    }
}

fn shuffle_deterministic(items: &mut [usize], seed: u64) {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for i in (1..items.len()).rev() {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let j = ((state >> 33) as usize) % (i + 1);
        items.swap(i, j);
    }
}

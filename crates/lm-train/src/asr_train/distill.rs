//! Cross-model multimodal Teacher → Student online Top-K logit KL distillation for `AuT` ASR.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

use tensa_autograd::{Variable, no_grad};
use tensa_core::{
    DType, DeviceKind,
    amp::{AutocastGuard, AutocastPolicy},
};
use tensa_nn::Parameter;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

use super::{
    audio::{AutAsrSample, MultimodalSequence, build_multimodal_sequence},
    decoder::AutAsrTextDecoder,
    io::{LoraFoldReport, fold_lora_into_parameters, load_aut_asr_safetensors_dir},
    map_ag, map_t,
    spec::AutAsrModelSpec,
};
use crate::{
    composable::{ChunkedTopkKdLoss, LossContext, LossTerm},
    error::{LmTrainError, Result},
    multimodal::{AuTAudioTower, MultimodalProjector, MultimodalWrapper, MultimodalWrapperConfig},
    recipe_v2::SubmodulePolicy,
};

/// Frozen multimodal `AuT` Teacher model for cross-size online Top-K logit KL distillation
/// (e.g., `1.7B + folded LoRA` distilling into a `0.6B` student).
///
/// All parameters are permanently constructed with `SubmodulePolicy::Freeze` (`requires_grad ==
/// false`) and evaluated strictly under `no_grad`.
#[derive(Debug)]
pub struct AutAsrTeacher<B: PrimBackend + TrainBackend> {
    dev: Device<B>,
    spec: AutAsrModelSpec,
    wrapper: MultimodalWrapper<B, AuTAudioTower<B>>,
    decoder: AutAsrTextDecoder<B>,
    lora_fold_report: Option<LoraFoldReport>,
    bf16_weights: AtomicBool,
}

impl<B: PrimBackend + TrainBackend> AutAsrTeacher<B> {
    /// Builds a frozen multimodal `AuT` teacher from `spec` (useful for tests or programmatic
    /// initialization).
    ///
    /// # Errors
    /// Propagates model allocation or validation errors.
    pub fn from_spec_frozen(dev: &Device<B>, spec: AutAsrModelSpec) -> Result<Self> {
        spec.validate()?;
        let frozen_cfg = MultimodalWrapperConfig {
            encoder_policy: SubmodulePolicy::Freeze,
            projector_policy: SubmodulePolicy::Freeze,
            llm_policy: SubmodulePolicy::Freeze,
            ..MultimodalWrapperConfig::default()
        };
        let tower = AuTAudioTower::new(dev, spec.audio.clone(), &frozen_cfg)?;
        let projector =
            MultimodalProjector::new(dev, spec.audio.d_model, spec.llm_hidden_size, &frozen_cfg)?;
        let wrapper = MultimodalWrapper::new(tower, projector, frozen_cfg.clone());
        let decoder = AutAsrTextDecoder::new(dev, spec.clone(), &frozen_cfg)?;
        Ok(Self {
            dev: dev.clone(),
            spec,
            wrapper,
            decoder,
            lora_fold_report: None,
            bf16_weights: AtomicBool::new(false),
        })
    }

    /// Loads a frozen multimodal `AuT` teacher from `teacher_dir` (`config.json` +
    /// `*.safetensors`), optionally folds a LoRA adapter (`teacher_lora`) into base weights in
    /// FP32 (asserting 100% matched target modules), and on GPU backends casts all frozen teacher
    /// parameters in-place to `DType::BF16` (cutting teacher VRAM in half and eliminating per-step
    /// FP32->BF16 casts).
    ///
    /// # Errors
    /// Propagates config parsing, weight loading, LoRA fold mismatch, or BF16 cast errors.
    pub fn from_dir(
        dev: &Device<B>,
        teacher_dir: &Path,
        teacher_lora: Option<&Path>,
    ) -> Result<Self> {
        let spec = AutAsrModelSpec::from_model_spec(&teacher_dir.to_string_lossy())?;
        let mut teacher = Self::from_spec_frozen(dev, spec)?;
        let _ = teacher.load_safetensors_dir(teacher_dir, true)?;
        if let Some(lora_path) = teacher_lora {
            let _ = teacher.fold_lora(lora_path)?;
        }
        if dev.backend().caps().kind != DeviceKind::Cpu {
            let _ = teacher.cast_weights_bf16()?;
        }
        // Release temporary FP32 load/LoRA-fold/cast buffers immediately so the caching allocator
        // does not pin multi-GiB idle teacher scratch across training steps.
        dev.trim_cache();
        Ok(teacher)
    }

    /// Casts all frozen teacher parameters in-place to `DType::BF16` (halving teacher VRAM and
    /// avoiding per-step FP32->BF16 casts during online distillation).
    ///
    /// # Errors
    /// Propagates tensor dtype conversion errors.
    pub fn cast_weights_bf16(&self) -> Result<usize> {
        let params = self.all_parameters();
        let mut converted = 0_usize;
        for param in params.values() {
            let data = param.data();
            if data.dtype() != DType::BF16 {
                let bf16 = data.to_dtype(DType::BF16).map_err(map_t)?;
                param.set_data(bf16);
                converted += 1;
            }
        }
        self.bf16_weights.store(true, Ordering::Relaxed);
        Ok(converted)
    }

    /// Returns whether this teacher's frozen weights have been converted to `DType::BF16`.
    #[must_use]
    pub fn is_bf16_weights(&self) -> bool {
        self.bf16_weights.load(Ordering::Relaxed)
    }

    /// Returns the teacher's [`AutAsrModelSpec`].
    #[must_use]
    pub const fn spec(&self) -> &AutAsrModelSpec {
        &self.spec
    }

    /// Returns the LoRA folding summary if `--teacher-lora` was folded into this teacher.
    #[must_use]
    pub const fn lora_fold_report(&self) -> Option<LoraFoldReport> {
        self.lora_fold_report
    }

    /// Collects all named teacher parameters (every handle has `requires_grad == false`).
    #[must_use]
    pub fn all_parameters(&self) -> BTreeMap<String, Parameter<B>> {
        let mut out = self.wrapper.all_parameters();
        self.decoder.collect_all_parameters(&mut out);
        out
    }

    /// Loads base weights from `dir` into this frozen teacher.
    ///
    /// # Errors
    /// Propagates weight loading or shape mismatch errors.
    pub fn load_safetensors_dir(&self, dir: &Path, strict: bool) -> Result<usize> {
        let params = self.all_parameters();
        load_aut_asr_safetensors_dir(&params, dir, strict)
    }

    /// Folds a LoRA safetensors adapter into this teacher's weights in FP32, asserting 100%
    /// matched target modules.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Weight`] if any adapter target module fails to match.
    pub fn fold_lora(&mut self, lora_path: &Path) -> Result<LoraFoldReport> {
        let params = self.all_parameters();
        let report = fold_lora_into_parameters(&params, lora_path)?;
        self.lora_fold_report = Some(report);
        Ok(report)
    }

    /// Evaluates the frozen teacher strictly under `no_grad` on `sample` and extracts Top-K
    /// `(topk_ids: I32 [L_resp, K], topk_probs: F32 [L_resp, K])` at softmax temperature
    /// `temperature` strictly over supervised assistant response positions.
    ///
    /// # Errors
    /// Propagates forward pass or validation errors.
    pub fn forward_response_topk(
        &self,
        sample: &AutAsrSample<B>,
        temperature: f32,
        top_k: usize,
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        let mel = sample.materialize_mel(&self.dev)?;
        self.forward_response_topk_with_mel(sample, &mel, temperature, top_k)
    }

    /// Evaluates the frozen teacher strictly under `no_grad` (with `AutocastPolicy::Bf16` on GPU
    /// or when BF16 weights are active) using an already-materialized device `mel` tensor
    /// (`[1, 1, F_mel, T_mel]`), projecting ONLY supervised assistant response positions through
    /// `lm_head`.
    ///
    /// # Errors
    /// Propagates forward pass or validation errors.
    pub fn forward_response_topk_with_mel(
        &self,
        sample: &AutAsrSample<B>,
        mel: &Tensor<B>,
        temperature: f32,
        top_k: usize,
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "KD temperature must be positive finite, got {temperature}"
            )));
        }
        let k_eff = top_k.max(1).min(self.spec.llm_vocab_size);
        let use_bf16 = self.dev.backend().caps().kind != DeviceKind::Cpu || self.is_bf16_weights();
        no_grad(|| {
            let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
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
            let resp_f32 = if resp_logits.dtype() != DType::F32 {
                resp_logits.to_dtype(DType::F32).map_err(map_ag)?
            } else {
                resp_logits
            };
            let probs = resp_f32
                .data()
                .mul_scalar(1.0 / temperature)
                .map_err(map_t)?
                .softmax(-1)
                .map_err(map_t)?;
            let (topk_probs, topk_ids) = probs.topk(k_eff, -1, true).map_err(map_t)?;
            Ok((topk_ids, topk_probs))
        })
    }

    /// Evaluates the frozen teacher strictly under `no_grad` + BF16 autocast over a batch of
    /// `(samples, mels)`, using zero-pad chunk-batched `AudioTower`, batched causal decoder, and
    /// response-only `lm_head`, returning concatenated `(topk_ids: I32 [N_resp_total, K],
    /// topk_probs: F32 [N_resp_total, K])`.
    ///
    /// # Errors
    /// Propagates forward pass or validation errors.
    pub fn forward_batch_response_topk_with_mels(
        &self,
        samples: &[&AutAsrSample<B>],
        mels: &[Tensor<B>],
        temperature: f32,
        top_k: usize,
    ) -> Result<(Tensor<B>, Tensor<B>)> {
        if samples.is_empty() || samples.len() != mels.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "forward_batch_response_topk_with_mels requires matching non-empty samples ({}) \
                 and mels ({})",
                samples.len(),
                mels.len()
            )));
        }
        if samples.len() == 1 {
            return self.forward_response_topk_with_mel(samples[0], &mels[0], temperature, top_k);
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "KD temperature must be positive finite, got {temperature}"
            )));
        }
        let k_eff = top_k.max(1).min(self.spec.llm_vocab_size);
        let use_bf16 = self.dev.backend().caps().kind != DeviceKind::Cpu || self.is_bf16_weights();
        no_grad(|| {
            let _amp_guard = use_bf16.then(|| AutocastGuard::enter(AutocastPolicy::Bf16));
            let mel_vars: Vec<Variable<B>> =
                mels.iter().map(|m| Variable::constant(m.clone())).collect();
            let audio_embeds = self.wrapper.encode_and_project_batch(&mel_vars)?;
            let mut seqs: Vec<MultimodalSequence> = Vec::with_capacity(samples.len());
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
            let resp_f32 = if resp_logits.dtype() != DType::F32 {
                resp_logits.to_dtype(DType::F32).map_err(map_ag)?
            } else {
                resp_logits
            };
            let probs = resp_f32
                .data()
                .mul_scalar(1.0 / temperature)
                .map_err(map_t)?
                .softmax(-1)
                .map_err(map_t)?;
            let (topk_probs, topk_ids) = probs.topk(k_eff, -1, true).map_err(map_t)?;
            Ok((topk_ids, topk_probs))
        })
    }
}

/// Computes `T^2 * KL_topK(p_teacher || p_student)` over supervised assistant response logits
/// using [`ChunkedTopkKdLoss`] with exact `(K+1)`-bucket residual probability mass.
///
/// # Errors
/// Propagates autograd or shape errors.
pub fn compute_response_topk_kl<B: PrimBackend>(
    student_resp_logits: &Variable<B>,
    teacher_topk_ids: &Tensor<B>,
    teacher_topk_probs: &Tensor<B>,
    temperature: f32,
) -> Result<Variable<B>> {
    compute_weighted_response_topk_kl(
        student_resp_logits,
        teacher_topk_ids,
        teacher_topk_probs,
        temperature,
        None,
    )
}

/// Computes sample-weighted `T^2 * KL_topK(p_teacher || p_student)` over concatenated supervised
/// response logits across a micro-batch using [`ChunkedTopkKdLoss`] with exact `(K+1)`-bucket
/// residual probability mass.
///
/// # Errors
/// Propagates autograd or shape errors.
pub fn compute_weighted_response_topk_kl<B: PrimBackend>(
    student_resp_logits: &Variable<B>,
    teacher_topk_ids: &Tensor<B>,
    teacher_topk_probs: &Tensor<B>,
    temperature: f32,
    sample_weights: Option<&Tensor<B>>,
) -> Result<Variable<B>> {
    let loss_fn = ChunkedTopkKdLoss {
        weight: 1.0,
        temperature,
        softcap: 0.0,
        scale_by_t2: true,
        subspace_weights: None,
        include_rest_bucket: true,
    };
    let ctx = LossContext {
        logits: Some(student_resp_logits),
        teacher_topk_ids: Some(teacher_topk_ids),
        teacher_topk_probs: Some(teacher_topk_probs),
        sample_weights,
        ..LossContext::default()
    };
    let out = loss_fn.compute(&ctx)?;
    Ok(out.raw_loss)
}

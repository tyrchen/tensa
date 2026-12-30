//! Dedicated per-session GPU training actor owning `CausalLoraTrainer`, `CausalSampler`,
//! snapshots, and sequential `seq` idempotency caches.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path as FsPath, PathBuf},
};

use tensa_core::Backend;
use tensa_lm_train::{
    CausalExample, CausalLmModel, CausalLoraTrainer, CausalSampler, LoraAdapterSnapshot,
    SamplingParams, SplitMix64,
};
use tensa_ops::CCE_IGNORE_INDEX;
use tokio::sync::{broadcast, mpsc, oneshot};

use super::types::{
    ExportPeftResponse, ForwardBackwardExampleResult, ForwardBackwardLoss, ForwardBackwardRequest,
    ForwardBackwardResponse, ForwardExampleResult, ForwardRequest, ForwardResponse,
    MAX_BATCH_EXAMPLES, MAX_NEW_TOKENS_CAP, MAX_PROMPTS_PER_SAMPLE, MAX_SAMPLES_PER_PROMPT,
    MAX_SEQ_LEN, MAX_SNAPSHOTS_PER_SESSION, MAX_STOP_TOKENS, MAX_TEXT_BYTES, MAX_TOTAL_SAMPLES,
    OptimStepRequest, OptimStepResponse, PromptInput, SampleRequest, SampleResponse,
    SampledCompletion, SaveStateResponse, SequenceInput, SessionInfoResponse, SnapshotResponse,
    TrainApiError, TrainEvent, WeightSelector, now_unix_ms, parse_weight_selector,
    validate_identifier,
};

fn materialize_example<B: Backend>(
    model: &CausalLmModel<B>,
    input: &SequenceInput,
) -> Result<CausalExample, TrainApiError> {
    let eos = model.config().eos_token_ids.first().copied();
    match (
        &input.input_ids,
        &input.targets,
        &input.prompt,
        &input.completion,
    ) {
        (Some(ids), Some(tgts), None, None) => {
            if ids.is_empty() || ids.len() > MAX_SEQ_LEN {
                return Err(TrainApiError::bad_request(format!(
                    "inputIds length must be in 1..={MAX_SEQ_LEN}, got {}",
                    ids.len()
                )));
            }
            if ids.len() != tgts.len() {
                return Err(TrainApiError::bad_request(format!(
                    "inputIds len ({}) != targets len ({})",
                    ids.len(),
                    tgts.len()
                )));
            }
            let vocab = model.config().vocab_size;
            for &id in ids {
                if (id as usize) >= vocab {
                    return Err(TrainApiError::bad_request(format!(
                        "input token id {id} >= vocab_size ({vocab})"
                    )));
                }
            }
            let mut u32_targets = Vec::with_capacity(tgts.len());
            for &t in tgts {
                if t < 0 {
                    u32_targets.push(CCE_IGNORE_INDEX);
                } else {
                    let t_u32 = u32::try_from(t).map_err(|_| {
                        TrainApiError::bad_request(format!("invalid target token id {t}"))
                    })?;
                    if (t_u32 as usize) >= vocab {
                        return Err(TrainApiError::bad_request(format!(
                            "target token id {t_u32} >= vocab_size ({vocab})"
                        )));
                    }
                    u32_targets.push(t_u32);
                }
            }
            Ok(CausalExample {
                input_ids: ids.clone(),
                targets: u32_targets,
            })
        }
        (None, None, Some(prompt), Some(completion)) => {
            if prompt.len() > MAX_TEXT_BYTES || completion.len() > MAX_TEXT_BYTES {
                return Err(TrainApiError::bad_request(format!(
                    "prompt and completion must each be <= {MAX_TEXT_BYTES} bytes"
                )));
            }
            let max_len = input.max_seq_len.unwrap_or(2048);
            if !(2..=MAX_SEQ_LEN).contains(&max_len) {
                return Err(TrainApiError::bad_request(format!(
                    "maxSeqLen must be in 2..={MAX_SEQ_LEN}, got {max_len}"
                )));
            }
            let p_enc = model
                .tokenizer()
                .encode(prompt.as_str(), false)
                .map_err(|e| {
                    TrainApiError::bad_request(format!("prompt tokenization error: {e}"))
                })?;
            let c_enc = model
                .tokenizer()
                .encode(completion.as_str(), false)
                .map_err(|e| {
                    TrainApiError::bad_request(format!("completion tokenization error: {e}"))
                })?;
            let mut p_ids: Vec<u32> = p_enc.get_ids().to_vec();
            let mut c_ids: Vec<u32> = c_enc.get_ids().to_vec();
            if let Some(eos_id) = eos
                && c_ids.last().copied() != Some(eos_id)
            {
                c_ids.push(eos_id);
            }
            if p_ids.is_empty() || c_ids.is_empty() {
                return Err(TrainApiError::bad_request(
                    "tokenized prompt and completion must both be non-empty",
                ));
            }
            // Truncate from prompt head if combined length exceeds max_len while keeping >= 1
            // prompt token and >= 1 completion token.
            if p_ids.len() + c_ids.len() > max_len + 1 {
                let cap = max_len + 1;
                if c_ids.len() >= cap {
                    c_ids.truncate(cap - 1);
                    p_ids = vec![p_ids[p_ids.len() - 1]];
                } else {
                    let keep_p = cap - c_ids.len();
                    let drop_n = p_ids.len().saturating_sub(keep_p);
                    p_ids.drain(..drop_n);
                }
            }
            CausalExample::from_prompt_completion(&p_ids, &c_ids, 0).map_err(TrainApiError::from)
        }
        _ => Err(TrainApiError::bad_request(
            "each example must specify either (`inputIds` + `targets`) or (`prompt` + \
             `completion`)",
        )),
    }
}

fn materialize_prompt<B: Backend>(
    model: &CausalLmModel<B>,
    input: &PromptInput,
) -> Result<Vec<u32>, TrainApiError> {
    match (&input.prompt_ids, &input.prompt) {
        (Some(ids), None) => {
            if ids.is_empty() || ids.len() > MAX_SEQ_LEN {
                return Err(TrainApiError::bad_request(format!(
                    "promptIds length must be in 1..={MAX_SEQ_LEN}, got {}",
                    ids.len()
                )));
            }
            let vocab = model.config().vocab_size;
            for &id in ids {
                if (id as usize) >= vocab {
                    return Err(TrainApiError::bad_request(format!(
                        "prompt token id {id} >= vocab_size ({vocab})"
                    )));
                }
            }
            Ok(ids.clone())
        }
        (None, Some(text)) => {
            if text.is_empty() || text.len() > MAX_TEXT_BYTES {
                return Err(TrainApiError::bad_request(format!(
                    "prompt text must be 1..={MAX_TEXT_BYTES} bytes"
                )));
            }
            let enc = model
                .tokenizer()
                .encode(text.as_str(), false)
                .map_err(|e| {
                    TrainApiError::bad_request(format!("prompt tokenization error: {e}"))
                })?;
            let ids = enc.get_ids().to_vec();
            if ids.is_empty() || ids.len() > MAX_SEQ_LEN {
                return Err(TrainApiError::bad_request(format!(
                    "tokenized prompt length must be in 1..={MAX_SEQ_LEN}, got {}",
                    ids.len()
                )));
            }
            Ok(ids)
        }
        _ => Err(TrainApiError::bad_request(
            "each prompt must specify exactly one of `promptIds` or `prompt`",
        )),
    }
}

// ---------------------------------------------------------------------------
// Dedicated GPU Worker Actor
// ---------------------------------------------------------------------------

pub(super) enum TrainCommand {
    Info {
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    Forward {
        req: ForwardRequest,
        reply: oneshot::Sender<Result<ForwardResponse, TrainApiError>>,
    },
    ForwardBackward {
        req: ForwardBackwardRequest,
        reply: oneshot::Sender<Result<ForwardBackwardResponse, TrainApiError>>,
    },
    OptimStep {
        req: OptimStepRequest,
        reply: oneshot::Sender<Result<OptimStepResponse, TrainApiError>>,
    },
    Sample {
        req: SampleRequest,
        reply: oneshot::Sender<Result<SampleResponse, TrainApiError>>,
    },
    Snapshot {
        name: String,
        reply: oneshot::Sender<Result<SnapshotResponse, TrainApiError>>,
    },
    RestoreSnapshot {
        name: String,
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    DeleteSnapshot {
        name: String,
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    SaveState {
        out_dir: PathBuf,
        epoch: usize,
        data_cursor: usize,
        reply: oneshot::Sender<Result<SaveStateResponse, TrainApiError>>,
    },
    LoadState {
        checkpoint_dir: PathBuf,
        reply: oneshot::Sender<Result<SessionInfoResponse, TrainApiError>>,
    },
    ExportPeft {
        out_dir: PathBuf,
        prompt_digest: String,
        reply: oneshot::Sender<Result<ExportPeftResponse, TrainApiError>>,
    },
    Shutdown {
        reply: oneshot::Sender<()>,
    },
}

pub(super) enum CachedSeqResponse {
    ForwardBackward(ForwardBackwardResponse),
    OptimStep(OptimStepResponse),
}

pub(super) struct SessionActorState<B: Backend> {
    pub(super) session_id: String,
    pub(super) model_path: String,
    pub(super) device_name: String,
    pub(super) created_at_unix_s: u64,
    pub(super) trainer: CausalLoraTrainer<B>,
    pub(super) sampler: Option<CausalSampler<B>>,
    pub(super) snapshots: BTreeMap<String, LoraAdapterSnapshot>,
    pub(super) rng: SplitMix64,
    pub(super) accumulated_micro_batches: usize,
    pub(super) last_seq: Option<u64>,
    pub(super) last_seq_cache: Option<(u64, CachedSeqResponse)>,
    pub(super) events: broadcast::Sender<TrainEvent>,
}

impl<B: Backend> SessionActorState<B> {
    pub(super) fn emit(&self, kind: &'static str, data: serde_json::Value) {
        let _ = self.events.send(TrainEvent {
            session_id: self.session_id.clone(),
            kind,
            step: self.trainer.step(),
            timestamp_ms: now_unix_ms(),
            data,
        });
    }

    pub(super) fn info(&self) -> SessionInfoResponse {
        let cfg = self.trainer.model().config();
        SessionInfoResponse {
            session_id: self.session_id.clone(),
            model_path: self.model_path.clone(),
            model_type: cfg.model_type.clone(),
            device: self.device_name.clone(),
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            trainable_params: self.trainer.trainable_param_count(),
            base_memory_bytes: self.trainer.model().memory_bytes(),
            trainer_memory_bytes: self.trainer.trainer_memory_bytes(),
            step: self.trainer.step(),
            accumulated_micro_batches: self.accumulated_micro_batches,
            last_seq: self.last_seq,
            snapshots: self.snapshots.keys().cloned().collect(),
            created_at_unix_s: self.created_at_unix_s,
        }
    }

    /// Runs `f` with the requested `WeightSelector` (`current`, `base`, or `snapshot:<name>`),
    /// always restoring active LoRA weights atomically on exit (even if `f` errors) without
    /// touching accumulated gradients or optimizer state.
    fn with_weights<T>(
        &mut self,
        sel: &WeightSelector,
        f: impl FnOnce(&mut Self, bool) -> Result<T, TrainApiError>,
    ) -> Result<T, TrainApiError> {
        match sel {
            WeightSelector::Current => f(self, true),
            WeightSelector::Base => f(self, false),
            WeightSelector::Snapshot(name) => {
                let target = self.snapshots.get(name).cloned().ok_or_else(|| {
                    TrainApiError::not_found(format!("snapshot `{name}` not found"))
                })?;
                let saved_live = self.trainer.snapshot()?;
                self.trainer.restore_snapshot(&target)?;
                let res = f(self, true);
                let restore_res = self.trainer.restore_snapshot(&saved_live);
                match (res, restore_res) {
                    (Ok(val), Ok(())) => Ok(val),
                    (Err(err), _) => Err(err),
                    (Ok(_), Err(restore_err)) => Err(TrainApiError::from(restore_err)),
                }
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn handle_forward(&mut self, req: ForwardRequest) -> Result<ForwardResponse, TrainApiError> {
        if req.examples.is_empty() || req.examples.len() > MAX_BATCH_EXAMPLES {
            return Err(TrainApiError::bad_request(format!(
                "examples length must be in 1..={MAX_BATCH_EXAMPLES}, got {}",
                req.examples.len()
            )));
        }
        let selector = parse_weight_selector(&req.weights)?;
        let examples: Vec<CausalExample> = req
            .examples
            .iter()
            .map(|e| materialize_example(self.trainer.model().as_ref(), e))
            .collect::<Result<Vec<_>, _>>()?;

        let ex_refs: Vec<&CausalExample> = examples.iter().collect();
        let results = self.with_weights(&selector, |this, apply_lora| {
            let outs = this.trainer.forward_logprobs_batch(&ex_refs, apply_lora)?;
            Ok(outs
                .into_iter()
                .map(|f| ForwardExampleResult {
                    logprobs: f.logprobs,
                    mean_nll: f.mean_nll,
                    supervised_tokens: f.supervised_tokens,
                })
                .collect::<Vec<_>>())
        })?;

        let mut nll_sum = 0.0_f64;
        let mut sup_total = 0_usize;
        for r in &results {
            nll_sum += r.mean_nll * (r.supervised_tokens as f64);
            sup_total += r.supervised_tokens;
        }
        let mean_nll = nll_sum / (sup_total.max(1) as f64);
        self.emit(
            "forward",
            serde_json::json!({
                "weights": req.weights,
                "examples": results.len(),
                "meanNll": mean_nll,
                "supervisedTokens": sup_total,
            }),
        );
        Ok(ForwardResponse {
            weights: req.weights,
            results,
            mean_nll,
            supervised_tokens: sup_total,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn handle_forward_backward(
        &mut self,
        req: ForwardBackwardRequest,
    ) -> Result<ForwardBackwardResponse, TrainApiError> {
        if let Some(seq) = req.seq {
            if let Some((cached_seq, CachedSeqResponse::ForwardBackward(resp))) =
                &self.last_seq_cache
                && *cached_seq == seq
            {
                let mut replayed = resp.clone();
                replayed.replayed = true;
                return Ok(replayed);
            }
            if let Some(last) = self.last_seq
                && seq <= last
            {
                return Err(TrainApiError::conflict(
                    "sequence_conflict",
                    format!("seq {seq} must be strictly greater than last processed seq {last}"),
                ));
            }
        }

        if req.examples.is_empty() || req.examples.len() > MAX_BATCH_EXAMPLES {
            return Err(TrainApiError::bad_request(format!(
                "examples length must be in 1..={MAX_BATCH_EXAMPLES}, got {}",
                req.examples.len()
            )));
        }

        let examples: Vec<CausalExample> = req
            .examples
            .iter()
            .map(|e| materialize_example(self.trainer.model().as_ref(), e))
            .collect::<Result<Vec<_>, _>>()?;
        let total_sup_in_req: usize = examples.iter().map(CausalExample::supervised_tokens).sum();

        // Validate loss payload BEFORE touching GPU gradients so failures leave state untouched.
        match &req.loss {
            ForwardBackwardLoss::CrossEntropy { loss_weight } => {
                if let Some(w) = loss_weight
                    && (!w.is_finite() || *w < 0.0)
                {
                    return Err(TrainApiError::bad_request(format!(
                        "lossWeight must be finite and >= 0, got {w}"
                    )));
                }
            }
            ForwardBackwardLoss::Linear { coeffs } => {
                if coeffs.len() != examples.len() {
                    return Err(TrainApiError::bad_request(format!(
                        "linear coeffs count ({}) != examples count ({})",
                        coeffs.len(),
                        examples.len()
                    )));
                }
                for (i, (ex, c)) in examples.iter().zip(coeffs).enumerate() {
                    if c.len() != ex.seq_len() {
                        return Err(TrainApiError::bad_request(format!(
                            "linear coeffs[{i}] len ({}) != seq_len ({})",
                            c.len(),
                            ex.seq_len()
                        )));
                    }
                    if c.iter().any(|v| !v.is_finite()) {
                        return Err(TrainApiError::bad_request(format!(
                            "linear coeffs[{i}] contains non-finite value"
                        )));
                    }
                }
            }
        }

        if req.zero_grad {
            self.trainer.zero_grad()?;
            self.accumulated_micro_batches = 0;
        }

        let ex_refs: Vec<&CausalExample> = examples.iter().collect();
        let stats = match &req.loss {
            ForwardBackwardLoss::CrossEntropy { loss_weight } => {
                let w = loss_weight.unwrap_or(1.0_f32 / (total_sup_in_req.max(1) as f32));
                self.trainer.forward_backward_sft_batch(&ex_refs, w)?
            }
            ForwardBackwardLoss::Linear { coeffs } => {
                let c_refs: Vec<&[f32]> = coeffs.iter().map(Vec::as_slice).collect();
                self.trainer
                    .forward_backward_linear_batch(&ex_refs, &c_refs)?
            }
        };
        self.accumulated_micro_batches += 1;

        let mut total_loss = 0.0_f64;
        let mut nll_sum = 0.0_f64;
        let mut sup_total = 0_usize;
        let mut results = Vec::with_capacity(stats.len());
        for st in stats {
            total_loss += st.total_loss;
            nll_sum += st.mean_nll * (st.supervised_tokens as f64);
            sup_total += st.supervised_tokens;
            results.push(ForwardBackwardExampleResult {
                total_loss: st.total_loss,
                mean_nll: st.mean_nll,
                supervised_tokens: st.supervised_tokens,
                logprobs: st.logprobs,
            });
        }
        let mean_nll = nll_sum / (sup_total.max(1) as f64);
        let resp = ForwardBackwardResponse {
            results,
            total_loss,
            mean_nll,
            supervised_tokens: sup_total,
            accumulated_micro_batches: self.accumulated_micro_batches,
            replayed: false,
        };
        if let Some(seq) = req.seq {
            self.last_seq = Some(seq);
            self.last_seq_cache = Some((seq, CachedSeqResponse::ForwardBackward(resp.clone())));
        }
        self.emit(
            "forward_backward",
            serde_json::json!({
                "examples": resp.results.len(),
                "totalLoss": resp.total_loss,
                "meanNll": resp.mean_nll,
                "supervisedTokens": resp.supervised_tokens,
                "accumulatedMicroBatches": resp.accumulated_micro_batches,
            }),
        );
        Ok(resp)
    }

    fn handle_optim_step(
        &mut self,
        req: OptimStepRequest,
    ) -> Result<OptimStepResponse, TrainApiError> {
        if let Some(seq) = req.seq {
            if let Some((cached_seq, CachedSeqResponse::OptimStep(resp))) = &self.last_seq_cache
                && *cached_seq == seq
            {
                let mut replayed = resp.clone();
                replayed.replayed = true;
                return Ok(replayed);
            }
            if let Some(last) = self.last_seq
                && seq <= last
            {
                return Err(TrainApiError::conflict(
                    "sequence_conflict",
                    format!("seq {seq} must be strictly greater than last processed seq {last}"),
                ));
            }
        }
        if !req.lr.is_finite() || req.lr <= 0.0 || req.lr > 1.0 {
            return Err(TrainApiError::bad_request(format!(
                "lr must be finite and in (0, 1], got {}",
                req.lr
            )));
        }
        let st = self.trainer.optim_step(req.lr)?;
        self.accumulated_micro_batches = 0;
        let resp = OptimStepResponse {
            step: st.step,
            lr: st.lr,
            grad_norm: st.grad_norm,
            grad_scale: st.grad_scale,
            replayed: false,
        };
        if let Some(seq) = req.seq {
            self.last_seq = Some(seq);
            self.last_seq_cache = Some((seq, CachedSeqResponse::OptimStep(resp.clone())));
        }
        self.emit(
            "optim_step",
            serde_json::json!({
                "step": resp.step,
                "lr": resp.lr,
                "gradNorm": resp.grad_norm,
                "gradScale": resp.grad_scale,
            }),
        );
        Ok(resp)
    }

    fn handle_sample(&mut self, req: SampleRequest) -> Result<SampleResponse, TrainApiError> {
        if req.prompts.is_empty() || req.prompts.len() > MAX_PROMPTS_PER_SAMPLE {
            return Err(TrainApiError::bad_request(format!(
                "prompts length must be in 1..={MAX_PROMPTS_PER_SAMPLE}, got {}",
                req.prompts.len()
            )));
        }
        if req.n == 0 || req.n > MAX_SAMPLES_PER_PROMPT {
            return Err(TrainApiError::bad_request(format!(
                "n must be in 1..={MAX_SAMPLES_PER_PROMPT}, got {}",
                req.n
            )));
        }
        let total_samples = req.prompts.len().saturating_mul(req.n);
        if total_samples > MAX_TOTAL_SAMPLES {
            return Err(TrainApiError::bad_request(format!(
                "prompts.len() * n ({total_samples}) exceeds cap ({MAX_TOTAL_SAMPLES})"
            )));
        }
        if req.max_new_tokens == 0 || req.max_new_tokens > MAX_NEW_TOKENS_CAP {
            return Err(TrainApiError::bad_request(format!(
                "maxNewTokens must be in 1..={MAX_NEW_TOKENS_CAP}, got {}",
                req.max_new_tokens
            )));
        }
        if !req.temperature.is_finite() || req.temperature < 0.0 || req.temperature > 10.0 {
            return Err(TrainApiError::bad_request(format!(
                "temperature must be finite and in [0, 10], got {}",
                req.temperature
            )));
        }
        if !req.top_p.is_finite() || req.top_p <= 0.0 || req.top_p > 1.0 {
            return Err(TrainApiError::bad_request(format!(
                "topP must be finite and in (0, 1], got {}",
                req.top_p
            )));
        }
        if req.stop_token_ids.len() > MAX_STOP_TOKENS {
            return Err(TrainApiError::bad_request(format!(
                "stopTokenIds length exceeds {MAX_STOP_TOKENS}"
            )));
        }

        let selector = parse_weight_selector(&req.weights)?;
        let prompts: Vec<Vec<u32>> = req
            .prompts
            .iter()
            .map(|p| materialize_prompt(self.trainer.model().as_ref(), p))
            .collect::<Result<Vec<_>, _>>()?;

        let stop_token_ids = if req.stop_token_ids.is_empty() {
            self.trainer.model().config().eos_token_ids.clone()
        } else {
            req.stop_token_ids.clone()
        };
        let params = SamplingParams {
            max_new_tokens: req.max_new_tokens,
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            stop_token_ids,
        };
        let max_total = prompts
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(1)
            .saturating_add(req.max_new_tokens);

        if self.sampler.is_none() {
            let dev = self.trainer.model().dev.as_ref();
            let cfg = self.trainer.model().config();
            self.sampler = Some(CausalSampler::allocate(dev, cfg, max_total)?);
        }

        let mut local_rng = req.seed.map(SplitMix64::new);
        let decode = req.decode;
        let n_per_prompt = req.n;

        let completions = self.with_weights(&selector, |this, apply_lora| {
            let mut out = Vec::with_capacity(total_samples);
            for (prompt_idx, p_ids) in prompts.iter().enumerate() {
                for _ in 0..n_per_prompt {
                    let rollout = {
                        let sampler = this.sampler.as_mut().ok_or_else(|| {
                            TrainApiError::internal("sampler failed to initialize")
                        })?;
                        let rng_ref = local_rng.as_mut().unwrap_or(&mut this.rng);
                        sampler.generate_rollout(
                            &mut this.trainer,
                            p_ids,
                            &params,
                            apply_lora,
                            rng_ref,
                        )?
                    };
                    let text = if decode {
                        this.trainer
                            .model()
                            .tokenizer()
                            .decode(&rollout.completion_ids, true)
                            .ok()
                    } else {
                        None
                    };
                    out.push(SampledCompletion {
                        prompt_index: prompt_idx,
                        prompt_ids: rollout.prompt_ids,
                        completion_ids: rollout.completion_ids,
                        sampling_logprobs: rollout.sampling_logprobs,
                        entropies: rollout.entropies,
                        finished_eos: rollout.finished_eos,
                        text,
                    });
                }
            }
            Ok(out)
        })?;

        self.emit(
            "sample",
            serde_json::json!({
                "weights": req.weights,
                "prompts": prompts.len(),
                "completions": completions.len(),
            }),
        );
        Ok(SampleResponse {
            weights: req.weights,
            completions,
        })
    }

    fn handle_snapshot(&mut self, name: String) -> Result<SnapshotResponse, TrainApiError> {
        validate_identifier(&name, "snapshot name")?;
        if !self.snapshots.contains_key(&name) && self.snapshots.len() >= MAX_SNAPSHOTS_PER_SESSION
        {
            return Err(TrainApiError::bad_request(format!(
                "session snapshot limit ({MAX_SNAPSHOTS_PER_SESSION}) reached; delete an unused \
                 snapshot first"
            )));
        }
        let snap = self.trainer.snapshot()?;
        let step = snap.step;
        self.snapshots.insert(name.clone(), snap);
        let count = self.snapshots.len();
        self.emit(
            "snapshot",
            serde_json::json!({
                "name": name,
                "step": step,
                "snapshotCount": count,
            }),
        );
        Ok(SnapshotResponse {
            name,
            step,
            snapshot_count: count,
        })
    }

    fn handle_restore(&mut self, name: &str) -> Result<SessionInfoResponse, TrainApiError> {
        validate_identifier(name, "snapshot name")?;
        let snap = self
            .snapshots
            .get(name)
            .cloned()
            .ok_or_else(|| TrainApiError::not_found(format!("snapshot `{name}` not found")))?;
        self.trainer.restore_snapshot(&snap)?;
        self.emit(
            "restore",
            serde_json::json!({
                "name": name,
                "step": self.trainer.step(),
            }),
        );
        Ok(self.info())
    }

    fn handle_delete_snapshot(&mut self, name: &str) -> Result<SessionInfoResponse, TrainApiError> {
        validate_identifier(name, "snapshot name")?;
        if self.snapshots.remove(name).is_none() {
            return Err(TrainApiError::not_found(format!(
                "snapshot `{name}` not found"
            )));
        }
        Ok(self.info())
    }

    fn handle_save_state(
        &mut self,
        out_dir: &FsPath,
        epoch: usize,
        data_cursor: usize,
    ) -> Result<SaveStateResponse, TrainApiError> {
        let meta = self
            .trainer
            .save_state(out_dir, epoch, data_cursor, self.rng.state())?;
        self.emit(
            "save_state",
            serde_json::json!({
                "outDir": out_dir.display().to_string(),
                "step": meta.step,
                "blake3": meta.state_blake3,
            }),
        );
        Ok(SaveStateResponse {
            out_dir: out_dir.display().to_string(),
            step: meta.step,
            epoch: meta.epoch,
            data_cursor: meta.data_cursor,
            state_blake3: meta.state_blake3,
        })
    }

    fn handle_load_state(
        &mut self,
        checkpoint_dir: &FsPath,
    ) -> Result<SessionInfoResponse, TrainApiError> {
        let meta = self.trainer.load_state(checkpoint_dir)?;
        self.rng = SplitMix64::from_state(meta.rng_state);
        self.accumulated_micro_batches = 0;
        self.last_seq_cache = None;
        self.emit(
            "load_state",
            serde_json::json!({
                "checkpointDir": checkpoint_dir.display().to_string(),
                "step": meta.step,
                "epoch": meta.epoch,
            }),
        );
        Ok(self.info())
    }

    fn handle_export(
        &mut self,
        out_dir: &FsPath,
        prompt_digest: &str,
    ) -> Result<ExportPeftResponse, TrainApiError> {
        self.trainer.export_peft(out_dir, prompt_digest)?;
        let resp = ExportPeftResponse {
            out_dir: out_dir.display().to_string(),
            step: self.trainer.step(),
            trainable_params: self.trainer.trainable_param_count(),
        };
        self.emit(
            "export",
            serde_json::json!({
                "outDir": resp.out_dir,
                "step": resp.step,
                "trainableParams": resp.trainable_params,
            }),
        );
        Ok(resp)
    }

    pub(super) fn run_loop(mut self, mut rx: mpsc::Receiver<TrainCommand>) {
        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                TrainCommand::Info { reply } => {
                    let _ = reply.send(Ok(self.info()));
                }
                TrainCommand::Forward { req, reply } => {
                    let _ = reply.send(self.handle_forward(req));
                }
                TrainCommand::ForwardBackward { req, reply } => {
                    let _ = reply.send(self.handle_forward_backward(req));
                }
                TrainCommand::OptimStep { req, reply } => {
                    let _ = reply.send(self.handle_optim_step(req));
                }
                TrainCommand::Sample { req, reply } => {
                    let _ = reply.send(self.handle_sample(req));
                }
                TrainCommand::Snapshot { name, reply } => {
                    let _ = reply.send(self.handle_snapshot(name));
                }
                TrainCommand::RestoreSnapshot { name, reply } => {
                    let _ = reply.send(self.handle_restore(&name));
                }
                TrainCommand::DeleteSnapshot { name, reply } => {
                    let _ = reply.send(self.handle_delete_snapshot(&name));
                }
                TrainCommand::SaveState {
                    out_dir,
                    epoch,
                    data_cursor,
                    reply,
                } => {
                    let _ = reply.send(self.handle_save_state(&out_dir, epoch, data_cursor));
                }
                TrainCommand::LoadState {
                    checkpoint_dir,
                    reply,
                } => {
                    let _ = reply.send(self.handle_load_state(&checkpoint_dir));
                }
                TrainCommand::ExportPeft {
                    out_dir,
                    prompt_digest,
                    reply,
                } => {
                    let _ = reply.send(self.handle_export(&out_dir, &prompt_digest));
                }
                TrainCommand::Shutdown { reply } => {
                    self.emit("session_closed", serde_json::json!({}));
                    let _ = reply.send(());
                    break;
                }
            }
        }
    }
}

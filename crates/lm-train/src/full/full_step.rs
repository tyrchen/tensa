//! Full-step single-graph SFT training (Forward + 1 MiB CCE + Checkpointed Backward + GradNorm +
//! Clip + Guarded Step Advance + AdamW + BF16 Sync + ZeroGrad in ONE `cuGraphLaunch`) and direct
//! [`PackedVarlenBin`] execution for [`super::CausalFullTrainer`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    CCE_IGNORE_INDEX, CceParams, OptimAdamWGuardedParams, ReadoutLossMode, SharedOptimFusedOps,
    TrainBackend,
};

use super::CausalFullTrainer;
use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::{AdamState, CausalStepStats, read_f32_host},
    packing::{PackedVarlenBin, verify_zero_cross_doc_leakage},
    step_graph::{
        ACCUM_MICRO_STEP_GRAPH_MODE, ACCUM_OPTIM_STEP_GRAPH_MODE, ACCUM_ZERO_GRAD_GRAPH_MODE,
        FULL_STEP_SFT_GRAPH_MODE, StepGraphKey, TrainStepOutcome, collect_step_stats,
        prepare_bucketed_packed_inputs_with_buckets, write_packed_inputs_dev,
    },
};

impl<B: Backend> CausalFullTrainer<B> {
    /// Dynamically toggles whole-step CUDA Graph capture/replay on this full-parameter trainer,
    /// destroying any live captured graphs immediately when disabled.
    pub fn set_cuda_graph_enabled(&mut self, enabled: bool) {
        self.config.cuda_graph = enabled;
        if let Some(ref mut sg) = self.step_graphs {
            sg.set_enabled(enabled);
        }
    }

    /// Configures multi-bucket CUDA Graph seqlen buckets and LRU cache capacity
    /// (`max_cached_buckets >= 1`), pre-reserving scratch/RoPE capacity up to the largest
    /// configured bucket so alternating across buckets incurs zero reallocations and zero graph
    /// invalidations.
    ///
    /// # Errors
    ///
    /// Propagates device allocation errors when pre-reserving capacity.
    pub fn configure_step_graph_buckets(
        &mut self,
        buckets: Vec<usize>,
        max_cached_buckets: usize,
    ) -> Result<()> {
        let max_bucket = buckets.iter().copied().max().unwrap_or(0);
        if max_bucket > 0 {
            self.ensure_step_capacity(max_bucket, max_bucket)?;
        }
        if let Some(ref mut sg) = self.step_graphs {
            sg.set_buckets(buckets);
            sg.set_max_cached_buckets(max_cached_buckets);
        }
        Ok(())
    }

    /// Runs a packed varlen forward+backward pass directly from a validated [`PackedVarlenBin`],
    /// preserving exact per-document RoPE resets and block-diagonal causal attention isolation.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] if `bin` violates any cross-document leakage invariant or on GPU
    /// execution errors.
    pub fn forward_backward_packed_bin(
        &mut self,
        bin: &PackedVarlenBin,
        loss_scale: f32,
    ) -> Result<Vec<CausalStepStats>> {
        verify_zero_cross_doc_leakage(bin)?;
        let docs = bin.to_document_examples();
        let refs: Vec<&CausalExample> = docs.iter().collect();
        self.forward_backward_sft_batch(&refs, loss_scale)
    }
}

impl<B: Backend + TrainBackend> CausalFullTrainer<B> {
    /// Executes a **complete full-parameter SFT training step** (ZeroGrad + Forward + 1 MiB CCE +
    /// Checkpointed Backward + Device GradNorm/Clip + Guarded Step Advance + FP32/Q8 AdamW with
    /// per-module `ParamGroup` `lr_scale` + BF16 Sync + ZeroGrad) inside a **SINGLE
    /// `TrainStepGraph` launch** with zero per-step GPU buffer allocations.
    ///
    /// Dynamic learning rates (`lr`) are written in-place into `opt_ctrl_dev[4]` (`use_ctrl = 3`)
    /// so cosine schedules replay the exact same captured CUDA Graph without re-capture.
    ///
    /// # Errors
    ///
    /// Propagates validation, kernel loading, or GPU execution errors.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn train_step_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_scale: f32,
        lr: f32,
        readback_metrics: bool,
    ) -> Result<TrainStepOutcome> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "train_step_sft_batch requires at least one example".to_owned(),
            ));
        }
        if !lr.is_finite() || lr < 0.0 {
            return Err(LmTrainError::InvalidInput(format!(
                "lr must be finite and >= 0, got {lr}"
            )));
        }
        if self.optim_ops.is_none() {
            let ops = self.model.dev.load_optim_fused_ops()?;
            self.optim_ops = Some(ops);
        }
        if self
            .config
            .qat
            .as_ref()
            .is_some_and(|r| r.clip_grad_outside_range)
            && self.qat_ops.is_none()
        {
            self.qat_ops = Some(self.model.dev.load_qat_ops()?);
        }

        let supervised_tokens: usize = examples
            .iter()
            .flat_map(|ex| ex.targets.iter())
            .filter(|&&t| t != CCE_IGNORE_INDEX)
            .count();
        let w = if supervised_tokens > 0 {
            loss_scale / (supervised_tokens as f32)
        } else {
            0.0
        };
        let row_weights: Vec<f32> = examples
            .iter()
            .flat_map(|ex| ex.targets.iter())
            .map(|&t| if t == CCE_IGNORE_INDEX { 0.0 } else { w })
            .collect();

        let use_bucketing = self.step_graphs.as_ref().is_some_and(|g| g.is_enabled());
        let custom_buckets = self.step_graphs.as_ref().map(|g| g.buckets().to_vec());
        let packed = prepare_bucketed_packed_inputs_with_buckets(
            examples,
            &row_weights,
            use_bucketing,
            custom_buckets.as_deref(),
        )?;
        let bucket_s = packed.bucket_s;
        self.ensure_step_capacity(packed.max_seq_len, bucket_s)?;

        write_packed_inputs_dev(
            self.model.dev.as_ref(),
            &mut self.scratch.input_ids_dev,
            &mut self.scratch.pos_ids_dev,
            &mut self.scratch.targets_dev,
            &mut self.scratch.row_weights_dev,
            Some(&mut self.scratch.cu_seqlens_dev),
            &packed.ids_i32,
            &packed.pos_ids,
            &packed.targets,
            &packed.row_weights,
            Some(&packed.cu_seqlens),
        )?;
        self.model.dev.write_device_bytes_at(
            &mut self.scratch.opt_ctrl_dev,
            16,
            &lr.to_bits().to_le_bytes(),
        )?;

        let log_z_scale =
            self.config
                .effective_log_z_scale(&packed.targets, &packed.row_weights, true);
        let graph_key = StepGraphKey {
            bucket_tokens: bucket_s,
            mode: FULL_STEP_SFT_GRAPH_MODE,
            log_z_bits: log_z_scale.to_bits(),
        };

        let optim_ops = self
            .optim_ops
            .take()
            .ok_or_else(|| LmTrainError::Config("optim_ops uninitialized".to_owned()))?;
        let mut cache = self.step_graphs.take();

        let exec_res = {
            let cfg = &self.model.config;
            let d = cfg.hidden_size;
            let d_lm_head_opt: Option<&B::Buffer> = match (&self.lm_head, &self.embed) {
                (Some(head), _) if !head.frozen => Some(&head.grad_f32),
                (None, Some(emb)) if !emb.frozen => Some(&emb.grad_f32),
                _ => None,
            };
            let cce_params = CceParams {
                seq_len: bucket_s,
                vocab: cfg.vocab_size,
                hidden_dim: d,
                mode: ReadoutLossMode::CrossEntropy,
                softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
                temperature: 1.0,
            };
            let max_norm = if self.config.grad_clip_norm > 0.0 {
                self.config.grad_clip_norm
            } else {
                -1.0
            };

            let encode = |batch: &mut B::Batch| -> Result<()> {
                let ops = &self.model.ops;
                let ids_v = self.scratch.input_ids_dev.view();
                let pos_v = self.scratch.pos_ids_dev.view();
                let cu_v = self.scratch.cu_seqlens_dev.view();

                // 1. Zero trainable gradients inside the captured graph.
                let mut err: Option<LmTrainError> = None;
                self.visit_params(|p, _| {
                    if err.is_some() || p.frozen {
                        return;
                    }
                    if let Err(e) = ops.zero_u32(batch, p.grad_f32.view(), p.count) {
                        err = Some(e.into());
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
                batch.barrier()?;

                // 2. Forward + 1 MiB CCE + Checkpointed Backward
                self.encode_full_forward(
                    batch,
                    B::reborrow(ids_v),
                    B::reborrow(pos_v),
                    B::reborrow(cu_v),
                    bucket_s,
                    true,
                )?;
                ops.chunked_ce_bwd_bf16_with_log_z(
                    batch,
                    &self.scratch.final_hidden,
                    self.model.lm_head_weight(),
                    &self.scratch.targets_dev,
                    &self.scratch.row_weights_dev,
                    &self.scratch.d_final,
                    d_lm_head_opt,
                    &self.scratch.loss_host,
                    &self.scratch.logprob_host,
                    &self.cce_scratch,
                    &cce_params,
                    true,
                    self.config.log_z_target,
                    log_z_scale,
                )?;
                self.encode_post_readout_backward(batch, ids_v, pos_v, cu_v, bucket_s)?;
                batch.barrier()?;

                // 3. Guarded device-side grad norm + clip + step advance + AdamW (`use_ctrl = 3`)
                //    + BF16 sync + zero-grad.
                encode_full_optim_use_ctrl3(self, &optim_ops, batch, max_norm)
            };

            let fp8_before = self
                .fp8_state
                .as_ref()
                .map(crate::fp8_delayed::Fp8DelayedState::counter_snapshot);
            let res = crate::step_graph::execute_step_or_eager(
                self.model.dev.as_ref(),
                &mut cache,
                graph_key,
                true,
                readback_metrics,
                encode,
            );
            (res, fp8_before)
        };

        self.step_graphs = cache;
        self.optim_ops = Some(optim_ops);
        let (exec_res, fp8_before) = exec_res;
        let graph_replayed = exec_res?;
        if let (Some(fp8), Some(before)) = (self.fp8_state.as_mut(), fp8_before) {
            fp8.finish_step_graph_exec(graph_key, graph_replayed, before);
        }
        self.step += 1;

        let example_stats = if readback_metrics {
            let losses = read_f32_host::<B>(&self.scratch.loss_host, bucket_s)?;
            let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, bucket_s)?;
            collect_step_stats(examples, &packed.segs, &losses, &logprobs)
        } else {
            Vec::new()
        };

        Ok(TrainStepOutcome {
            step: self.step,
            example_stats,
            active_tokens: packed.active_s,
            bucket_tokens: bucket_s,
            supervised_tokens,
            graph_replayed,
            graph_stats: self.step_graph_stats(),
        })
    }

    /// Executes a complete single-graph full-parameter SFT step directly from a validated
    /// [`PackedVarlenBin`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on leakage-invariant violation or GPU execution errors.
    pub fn train_step_packed_bin(
        &mut self,
        bin: &PackedVarlenBin,
        loss_scale: f32,
        lr: f32,
        readback_metrics: bool,
    ) -> Result<TrainStepOutcome> {
        verify_zero_cross_doc_leakage(bin)?;
        let docs = bin.to_document_examples();
        let refs: Vec<&CausalExample> = docs.iter().collect();
        self.train_step_sft_batch(&refs, loss_scale, lr, readback_metrics)
    }

    /// Executes one full-parameter gradient-accumulation micro-step inside the multi-bucket
    /// `TrainStepGraph`:
    /// - When `is_first_micro_step == true`, runs the bucket-independent `AccumZeroGrad` graph.
    /// - Runs the bucketed `AccumMicroStep` graph (Forward + 1 MiB CCE + Checkpointed Backward)
    ///   accumulating gradients directly into trainable `grad_f32` buffers.
    ///
    /// `token_weight` is the per-supervised-token scalar weight (e.g., `loss_scale / total_sup`).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::too_many_lines)]
    pub fn train_micro_step_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        token_weight: f32,
        is_first_micro_step: bool,
        readback_metrics: bool,
    ) -> Result<TrainStepOutcome> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "train_micro_step_sft_batch requires at least one example".to_owned(),
            ));
        }

        let supervised_tokens: usize = examples
            .iter()
            .flat_map(|ex| ex.targets.iter())
            .filter(|&&t| t != CCE_IGNORE_INDEX)
            .count();
        let row_weights: Vec<f32> = examples
            .iter()
            .flat_map(|ex| ex.targets.iter())
            .map(|&t| {
                if t == CCE_IGNORE_INDEX {
                    0.0
                } else {
                    token_weight
                }
            })
            .collect();

        let use_bucketing = self.step_graphs.as_ref().is_some_and(|g| g.is_enabled());
        let custom_buckets = self.step_graphs.as_ref().map(|g| g.buckets().to_vec());
        let packed = prepare_bucketed_packed_inputs_with_buckets(
            examples,
            &row_weights,
            use_bucketing,
            custom_buckets.as_deref(),
        )?;
        let bucket_s = packed.bucket_s;
        self.ensure_step_capacity(packed.max_seq_len, bucket_s)?;

        write_packed_inputs_dev(
            self.model.dev.as_ref(),
            &mut self.scratch.input_ids_dev,
            &mut self.scratch.pos_ids_dev,
            &mut self.scratch.targets_dev,
            &mut self.scratch.row_weights_dev,
            Some(&mut self.scratch.cu_seqlens_dev),
            &packed.ids_i32,
            &packed.pos_ids,
            &packed.targets,
            &packed.row_weights,
            Some(&packed.cu_seqlens),
        )?;

        let log_z_scale =
            self.config
                .effective_log_z_scale(&packed.targets, &packed.row_weights, true);
        let mut cache = self.step_graphs.take();

        let exec_res = (|| -> Result<(
            bool,
            StepGraphKey,
            bool,
            Option<crate::fp8_delayed::Fp8CounterSnapshot>,
        )> {
            let mut any_replayed = false;
            if is_first_micro_step {
                let zero_key = StepGraphKey {
                    bucket_tokens: 0,
                    mode: ACCUM_ZERO_GRAD_GRAPH_MODE,
                    log_z_bits: 0,
                };
                let encode_zero = |batch: &mut B::Batch| -> Result<()> {
                    let ops = &self.model.ops;
                    let mut err: Option<LmTrainError> = None;
                    self.visit_params(|p, _| {
                        if err.is_some() || p.frozen {
                            return;
                        }
                        if let Err(e) = ops.zero_u32(batch, p.grad_f32.view(), p.count) {
                            err = Some(e.into());
                        }
                    });
                    if let Some(e) = err {
                        return Err(e);
                    }
                    Ok(())
                };
                let z_rep = if let Some(ref mut sg) = cache {
                    sg.execute(zero_key, true, false, encode_zero)?
                } else {
                    let mut batch = self.model.dev.begin_batch()?;
                    encode_zero(&mut batch)?;
                    batch.commit_and_wait()?;
                    false
                };
                any_replayed |= z_rep;
            }

            let micro_key = StepGraphKey {
                bucket_tokens: bucket_s,
                mode: ACCUM_MICRO_STEP_GRAPH_MODE,
                log_z_bits: log_z_scale.to_bits(),
            };
            let cfg = &self.model.config;
            let d = cfg.hidden_size;
            let d_lm_head_opt: Option<&B::Buffer> = match (&self.lm_head, &self.embed) {
                (Some(head), _) if !head.frozen => Some(&head.grad_f32),
                (None, Some(emb)) if !emb.frozen => Some(&emb.grad_f32),
                _ => None,
            };
            let cce_params = CceParams {
                seq_len: bucket_s,
                vocab: cfg.vocab_size,
                hidden_dim: d,
                mode: ReadoutLossMode::CrossEntropy,
                softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
                temperature: 1.0,
            };
            let encode_micro = |batch: &mut B::Batch| -> Result<()> {
                let ops = &self.model.ops;
                let ids_v = self.scratch.input_ids_dev.view();
                let pos_v = self.scratch.pos_ids_dev.view();
                let cu_v = self.scratch.cu_seqlens_dev.view();
                self.encode_full_forward(
                    batch,
                    B::reborrow(ids_v),
                    B::reborrow(pos_v),
                    B::reborrow(cu_v),
                    bucket_s,
                    true,
                )?;
                ops.chunked_ce_bwd_bf16_with_log_z(
                    batch,
                    &self.scratch.final_hidden,
                    self.model.lm_head_weight(),
                    &self.scratch.targets_dev,
                    &self.scratch.row_weights_dev,
                    &self.scratch.d_final,
                    d_lm_head_opt,
                    &self.scratch.loss_host,
                    &self.scratch.logprob_host,
                    &self.cce_scratch,
                    &cce_params,
                    true,
                    self.config.log_z_target,
                    log_z_scale,
                )?;
                self.encode_post_readout_backward(batch, ids_v, pos_v, cu_v, bucket_s)
            };
            let fp8_before = self
                .fp8_state
                .as_ref()
                .map(crate::fp8_delayed::Fp8DelayedState::counter_snapshot);
            let m_rep = crate::step_graph::execute_step_or_eager(
                self.model.dev.as_ref(),
                &mut cache,
                micro_key,
                true,
                readback_metrics,
                encode_micro,
            )?;
            Ok((any_replayed || m_rep, micro_key, m_rep, fp8_before))
        })();

        self.step_graphs = cache;
        let (graph_replayed, micro_key, m_rep, fp8_before) = exec_res?;
        if let (Some(fp8), Some(before)) = (self.fp8_state.as_mut(), fp8_before) {
            fp8.finish_step_graph_exec(micro_key, m_rep, before);
        }

        let example_stats = if readback_metrics {
            let losses = read_f32_host::<B>(&self.scratch.loss_host, bucket_s)?;
            let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, bucket_s)?;
            collect_step_stats(examples, &packed.segs, &losses, &logprobs)
        } else {
            Vec::new()
        };

        Ok(TrainStepOutcome {
            step: self.step,
            example_stats,
            active_tokens: packed.active_s,
            bucket_tokens: bucket_s,
            supervised_tokens,
            graph_replayed,
            graph_stats: self.step_graph_stats(),
        })
    }

    /// Executes the bucket-independent full-parameter gradient-accumulation optimizer graph
    /// (`AccumOptimizerStep`: optional QAT grad masks + GradNorm/Clip + Guarded Step Advance +
    /// FP32/Q8 AdamW `use_ctrl = 3` + BF16 Sync + ZeroGrad).
    ///
    /// # Errors
    ///
    /// Propagates validation, kernel loading, or GPU execution errors.
    pub fn train_accum_optim_step(&mut self, lr: f32) -> Result<TrainStepOutcome> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(LmTrainError::InvalidInput(format!(
                "lr must be finite and >= 0, got {lr}"
            )));
        }
        if self.optim_ops.is_none() {
            let ops = self.model.dev.load_optim_fused_ops()?;
            self.optim_ops = Some(ops);
        }
        if self
            .config
            .qat
            .as_ref()
            .is_some_and(|r| r.clip_grad_outside_range)
            && self.qat_ops.is_none()
        {
            self.qat_ops = Some(self.model.dev.load_qat_ops()?);
        }
        self.model.dev.write_device_bytes_at(
            &mut self.scratch.opt_ctrl_dev,
            16,
            &lr.to_bits().to_le_bytes(),
        )?;

        let opt_key = StepGraphKey {
            bucket_tokens: 0,
            mode: ACCUM_OPTIM_STEP_GRAPH_MODE,
            log_z_bits: 0,
        };
        let max_norm = if self.config.grad_clip_norm > 0.0 {
            self.config.grad_clip_norm
        } else {
            -1.0
        };
        let optim_ops = self
            .optim_ops
            .take()
            .ok_or_else(|| LmTrainError::Config("optim_ops uninitialized".to_owned()))?;
        let mut cache = self.step_graphs.take();

        let exec_res = {
            let encode = |batch: &mut B::Batch| -> Result<()> {
                encode_full_optim_use_ctrl3(self, &optim_ops, batch, max_norm)
            };
            if let Some(ref mut sg) = cache {
                sg.execute(opt_key, true, false, encode)
            } else {
                let mut batch = self.model.dev.begin_batch()?;
                encode(&mut batch)?;
                batch.commit_and_wait()?;
                Ok(false)
            }
        };

        self.step_graphs = cache;
        self.optim_ops = Some(optim_ops);
        let graph_replayed = exec_res?;
        self.step += 1;

        Ok(TrainStepOutcome {
            step: self.step,
            example_stats: Vec::new(),
            active_tokens: 0,
            bucket_tokens: 0,
            supervised_tokens: 0,
            graph_replayed,
            graph_stats: self.step_graph_stats(),
        })
    }

    /// Runs a complete multi-micro-step gradient-accumulation full-parameter SFT update inside
    /// the multi-bucket `TrainStepGraph`, finishing with [`Self::train_accum_optim_step`].
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_precision_loss)]
    pub fn train_step_sft_grad_accum(
        &mut self,
        micro_batches: &[&[&CausalExample]],
        loss_scale: f32,
        lr: f32,
        readback_metrics: bool,
    ) -> Result<TrainStepOutcome> {
        if micro_batches.is_empty() || micro_batches.iter().any(|mb| mb.is_empty()) {
            return Err(LmTrainError::InvalidInput(
                "train_step_sft_grad_accum requires non-empty micro_batches".to_owned(),
            ));
        }
        let total_sup: usize = micro_batches
            .iter()
            .flat_map(|mb| mb.iter())
            .flat_map(|ex| ex.targets.iter())
            .filter(|&&t| t != CCE_IGNORE_INDEX)
            .count();
        let token_weight = if total_sup > 0 {
            loss_scale / (total_sup as f32)
        } else {
            0.0
        };

        let mut all_stats = Vec::new();
        let mut active_tokens = 0_usize;
        let mut bucket_tokens = 0_usize;
        let mut supervised_tokens = 0_usize;
        let mut any_replayed = false;

        for (idx, mb) in micro_batches.iter().enumerate() {
            let out =
                self.train_micro_step_sft_batch(mb, token_weight, idx == 0, readback_metrics)?;
            active_tokens += out.active_tokens;
            bucket_tokens += out.bucket_tokens;
            supervised_tokens += out.supervised_tokens;
            any_replayed |= out.graph_replayed;
            all_stats.extend(out.example_stats);
        }

        let opt_out = self.train_accum_optim_step(lr)?;
        Ok(TrainStepOutcome {
            step: opt_out.step,
            example_stats: all_stats,
            active_tokens,
            bucket_tokens,
            supervised_tokens,
            graph_replayed: any_replayed || opt_out.graph_replayed,
            graph_stats: opt_out.graph_stats,
        })
    }
}

#[allow(clippy::cast_possible_truncation)]
fn encode_full_optim_use_ctrl3<B: Backend + TrainBackend>(
    trainer: &CausalFullTrainer<B>,
    optim_ops: &SharedOptimFusedOps<B>,
    batch: &mut B::Batch,
    max_norm: f32,
) -> Result<()> {
    let ops = &trainer.model.ops;
    if let Some(ref qops) = trainer.qat_ops {
        trainer.encode_qat_grad_masks(batch, qops)?;
    }
    ops.zero_u32(batch, trainer.scratch.opt_stats_dev.view(), 2)?;
    batch.barrier()?;

    let mut err: Option<LmTrainError> = None;
    trainer.visit_params(|p, _| {
        if err.is_some() || p.frozen {
            return;
        }
        if let Err(e) = optim_ops.grad_norm_sq_and_inf_f32(
            batch,
            p.grad_f32.view(),
            trainer.scratch.opt_stats_dev.view(),
            p.count,
        ) {
            err = Some(e.into());
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    batch.barrier()?;
    optim_ops.finalize_clip_and_guard_f32(
        batch,
        trainer.scratch.opt_stats_dev.view(),
        trainer.scratch.opt_ctrl_dev.view(),
        max_norm,
        1.0,
        1e-6,
    )?;
    batch.barrier()?;
    optim_ops.advance_adamw_step_guarded_f32(
        batch,
        trainer.scratch.opt_ctrl_dev.view(),
        trainer.scratch.opt_step_dev.view(),
        trainer.config.beta1,
        trainer.config.beta2,
    )?;
    batch.barrier()?;

    trainer.visit_params(|p, _| {
        if err.is_some() || p.frozen {
            return;
        }
        let params = OptimAdamWGuardedParams {
            count: p.count as u32,
            lr: p.lr_scale,
            beta1: trainer.config.beta1,
            beta2: trainer.config.beta2,
            eps: trainer.config.eps,
            weight_decay: p.weight_decay,
            bc1_inv: 1.0,
            bc2_inv: 1.0,
            use_ctrl: 3,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let upd_res = match &p.opt {
            AdamState::Fp32 { m, v } => optim_ops.adamw_fp32_guarded_f32(
                batch,
                p.param_f32.view(),
                p.grad_f32.view(),
                m.view(),
                v.view(),
                trainer.scratch.opt_ctrl_dev.view(),
                &params,
            ),
            AdamState::Q8 {
                m_q8,
                m_abs,
                v_q8,
                v_abs,
            } => optim_ops.adamw_q8_guarded_f32(
                batch,
                p.param_f32.view(),
                p.grad_f32.view(),
                m_q8.view(),
                m_abs.view(),
                v_q8.view(),
                v_abs.view(),
                trainer.scratch.opt_ctrl_dev.view(),
                &params,
            ),
        };
        if let Err(e) = upd_res {
            err = Some(e.into());
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    batch.barrier()?;
    trainer.visit_params(|p, bf16_buf| {
        if err.is_some() || p.frozen {
            return;
        }
        if let Err(e) = ops.f32_to_bf16(batch, p.param_f32.view(), bf16_buf.view(), p.count) {
            err = Some(e.into());
            return;
        }
        if let Err(e) = ops.zero_u32(batch, p.grad_f32.view(), p.count) {
            err = Some(e.into());
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    Ok(())
}

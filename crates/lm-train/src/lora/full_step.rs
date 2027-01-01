//! Full-step single-graph SFT training (Forward + 1 MiB CCE + Checkpointed Backward + GradNorm +
//! Clip + Guarded Step Advance + AdamW + BF16 Sync + ZeroGrad in ONE `cuGraphLaunch`), direct
//! [`PackedVarlenBin`] execution, and zero-copy [`SharedLoraOverlay`] export for
//! [`super::CausalLoraTrainer`].
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    CceParams, OptimAdamWGuardedParams, ReadoutLossMode, SharedOptimFusedOps, TrainBackend,
};

use super::{
    CausalLoraTrainer, CausalStepStats,
    state::{AdamState, LayerLora, read_f32_host},
};
use crate::{
    checkpointing::CheckpointingMode,
    data::CausalExample,
    error::{LmTrainError, Result},
    packing::{PackedVarlenBin, verify_zero_cross_doc_leakage},
    shared_bridge::{SharedLayerLora, SharedLoraOverlay, SharedLoraProj},
    step_graph::{
        ACCUM_MICRO_STEP_GRAPH_MODE, ACCUM_OPTIM_STEP_GRAPH_MODE, ACCUM_ZERO_GRAD_GRAPH_MODE,
        FULL_STEP_SFT_GRAPH_MODE, StepGraphCache, StepGraphKey, StepGraphStats, TrainStepOutcome,
        collect_step_stats, prepare_bucketed_packed_inputs_with_buckets, write_packed_inputs_dev,
    },
};

impl<B: Backend> CausalLoraTrainer<B> {
    /// Monotonic adapter weight revision counter, bumped whenever LoRA weights change via an
    /// optimizer step, snapshot restore, or checkpoint load.
    #[must_use]
    pub const fn adapter_revision(&self) -> u64 {
        self.adapter_revision
    }

    pub(crate) const fn bump_adapter_revision(&mut self) {
        self.adapter_revision = self.adapter_revision.saturating_add(1);
    }

    /// Whole-step CUDA Graph capture/replay telemetry (`clade:DES-569`).
    #[must_use]
    pub fn step_graph_stats(&self) -> StepGraphStats {
        self.step_graphs
            .as_ref()
            .map(StepGraphCache::stats)
            .unwrap_or_default()
    }

    /// Effective activation checkpointing mode active in the scratch workspace.
    #[must_use]
    pub const fn resolved_checkpointing(&self) -> CheckpointingMode {
        self.scratch.resolved_checkpointing
    }

    pub(crate) fn invalidate_step_graphs(&mut self) {
        if let Some(ref mut sg) = self.step_graphs {
            sg.invalidate_all();
        }
        if let Some(ref mut fp8) = self.fp8_state {
            fp8.clear_graph_deltas();
        }
    }

    /// Dynamically toggles whole-step CUDA Graph capture/replay on this trainer, destroying any
    /// live captured graphs immediately when disabled.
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
        loss_weight: f32,
    ) -> Result<Vec<CausalStepStats>> {
        verify_zero_cross_doc_leakage(bin)?;
        let docs = bin.to_document_examples();
        let refs: Vec<&CausalExample> = docs.iter().collect();
        self.forward_backward_sft_batch(&refs, loss_weight)
    }

    /// Exports a **zero-copy** [`SharedLoraOverlay`] referencing the exact GPU/CPU BF16 LoRA
    /// buffers (`Arc<B::Buffer>`) owned by this trainer (zero duplicated weight memory).
    #[must_use]
    pub fn shared_lora_overlay(&self) -> SharedLoraOverlay<B> {
        let to_shared = |p: &super::state::LoraParam<B>| SharedLoraProj {
            a_bf16: Arc::clone(&p.a_bf16),
            b_bf16: Arc::clone(&p.b_bf16),
            rank: p.rank,
            in_dim: p.in_dim,
            out_dim: p.out_dim,
        };
        let layers = self
            .layers
            .iter()
            .map(|ll| SharedLayerLora {
                q: ll.q.as_ref().map(to_shared),
                k: ll.k.as_ref().map(to_shared),
                v: ll.v.as_ref().map(to_shared),
                o: ll.o.as_ref().map(to_shared),
                gate: ll.gate.as_ref().map(to_shared),
                up: ll.up.as_ref().map(to_shared),
                down: ll.down.as_ref().map(to_shared),
            })
            .collect();
        SharedLoraOverlay {
            revision: self.adapter_revision,
            scale: self.config.scale(),
            max_rank: self.config.rank,
            layers,
        }
    }
}

impl<B: Backend + TrainBackend> CausalLoraTrainer<B> {
    /// Executes a **complete SFT training step** (Forward + 1 MiB CCE + Checkpointed Backward +
    /// Device GradNorm/Clip + Guarded Step Advance + FP32/Q8 AdamW + BF16 Sync + ZeroGrad) inside
    /// a **SINGLE `TrainStepGraph` launch** with zero per-step GPU buffer allocations.
    ///
    /// Dynamic learning rates (`lr`) are written in-place into the fixed-address device control
    /// slot (`opt_ctrl_dev[4]`, `use_ctrl = 3`) so cosine warmup/decay schedules replay the exact
    /// same captured CUDA Graph without re-capture!
    ///
    /// # Errors
    ///
    /// Propagates validation, kernel loading, or GPU execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn train_step_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_weight: f32,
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

        let total_s: usize = examples.iter().map(|e| e.seq_len()).sum();
        let supervised_tokens: usize = examples.iter().map(|e| e.supervised_tokens()).sum();
        let active_weights = vec![loss_weight; total_s];
        let use_bucketing = self.step_graphs.as_ref().is_some_and(|g| g.is_enabled());
        let custom_buckets = self.step_graphs.as_ref().map(|g| g.buckets().to_vec());
        let packed = prepare_bucketed_packed_inputs_with_buckets(
            examples,
            &active_weights,
            use_bucketing,
            custom_buckets.as_deref(),
        )?;
        let bucket_s = packed.bucket_s;

        let num_layers = self.model.config.num_hidden_layers;
        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);

        self.ensure_step_capacity(packed.max_seq_len, bucket_s)?;

        // Write fixed-address staging inputs + dynamic base LR scalar (4 bytes in-place) before
        // graph replay — zero dynamic allocations, zero graph re-capture across LR schedules.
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

        let graph_key = StepGraphKey {
            bucket_tokens: bucket_s,
            mode: FULL_STEP_SFT_GRAPH_MODE,
            log_z_bits: 0,
        };
        let allow_capture = self.config.neftune_noise_alpha <= 0.0;
        let optim_ops = self
            .optim_ops
            .take()
            .ok_or_else(|| LmTrainError::Config("optim_ops uninitialized".to_owned()))?;
        let mut cache = self.step_graphs.take();

        let exec_res = {
            let cfg = &self.model.config;
            let cce_params = CceParams {
                seq_len: bucket_s,
                vocab: cfg.vocab_size,
                hidden_dim: cfg.hidden_size,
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

                // 1. Zero LoRA gradients inside the same captured graph so every step is
                //    self-contained (zero extra eager `zero_grad()` command batch!).
                for p in self.layers.iter().flat_map(LayerLora::iter) {
                    ops.zero_u32(batch, p.a_grad.view(), p.rank * p.in_dim)?;
                    ops.zero_u32(batch, p.b_grad.view(), p.out_dim * p.rank)?;
                }
                batch.barrier()?;

                // 2. Forward + 1 MiB Apple CCE + L-layer checkpointed backward
                self.encode_full_forward(
                    batch,
                    ids_v,
                    B::reborrow(pos_v),
                    B::reborrow(cu_v),
                    bucket_s,
                    true,
                    true,
                    None,
                )?;
                ops.chunked_ce_bwd_bf16(
                    batch,
                    &self.scratch.final_hidden,
                    self.model.lm_head_weight(),
                    &self.scratch.targets_dev,
                    &self.scratch.row_weights_dev,
                    &self.scratch.d_final,
                    None,
                    &self.scratch.loss_host,
                    &self.scratch.logprob_host,
                    &self.cce_scratch,
                    &cce_params,
                )?;
                ops.rmsnorm_bwd_bf16(
                    batch,
                    self.scratch.pre_final_hidden.view(),
                    self.model.final_norm.view(),
                    self.scratch.d_final.view(),
                    self.scratch.dh.view(),
                    bucket_s,
                    cfg.hidden_size,
                    true,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                batch.barrier()?;
                for l in (min_lora_layer..num_layers).rev() {
                    self.encode_layer_backward(
                        batch,
                        l,
                        B::reborrow(pos_v),
                        B::reborrow(cu_v),
                        bucket_s,
                        l > min_lora_layer,
                    )?;
                }
                batch.barrier()?;

                // 3. Device-side grad norm + clip + guarded step advance + AdamW (`use_ctrl = 3`
                //    reading dynamic `base_lr` from `opt_ctrl_dev[4]`) + BF16 sync + zero-grad.
                encode_lora_optim_use_ctrl3(self, &optim_ops, batch, max_norm)
            };

            let fp8_before = self
                .fp8_state
                .as_ref()
                .map(crate::fp8_delayed::Fp8DelayedState::counter_snapshot);
            let res = crate::step_graph::execute_step_or_eager(
                self.model.dev.as_ref(),
                &mut cache,
                graph_key,
                allow_capture,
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
        self.bump_adapter_revision();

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

    /// Executes a complete single-graph SFT step directly from a validated [`PackedVarlenBin`].
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on leakage-invariant violation or GPU execution errors.
    pub fn train_step_packed_bin(
        &mut self,
        bin: &PackedVarlenBin,
        loss_weight: f32,
        lr: f32,
        readback_metrics: bool,
    ) -> Result<TrainStepOutcome> {
        verify_zero_cross_doc_leakage(bin)?;
        let docs = bin.to_document_examples();
        let refs: Vec<&CausalExample> = docs.iter().collect();
        self.train_step_sft_batch(&refs, loss_weight, lr, readback_metrics)
    }

    /// Executes one gradient-accumulation micro-step inside the multi-bucket `TrainStepGraph`:
    /// - When `is_first_micro_step == true`, runs the bucket-independent `AccumZeroGrad` graph
    ///   first so gradient buffers start cleanly at zero.
    /// - Then runs the bucketed `AccumMicroStep` graph (Forward + 1 MiB CCE + Checkpointed
    ///   Backward), accumulating gradients directly into `a_grad`/`b_grad` without updating
    ///   weights.
    ///
    /// Pair with [`Self::train_accum_optim_step`] after the final micro-step, or call
    /// [`Self::train_step_sft_grad_accum`] to execute a complete accumulation window.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::too_many_lines)]
    pub fn train_micro_step_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_weight: f32,
        is_first_micro_step: bool,
        readback_metrics: bool,
    ) -> Result<TrainStepOutcome> {
        if examples.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "train_micro_step_sft_batch requires at least one example".to_owned(),
            ));
        }

        let total_s: usize = examples.iter().map(|e| e.seq_len()).sum();
        let supervised_tokens: usize = examples.iter().map(|e| e.supervised_tokens()).sum();
        let active_weights = vec![loss_weight; total_s];
        let use_bucketing = self.step_graphs.as_ref().is_some_and(|g| g.is_enabled());
        let custom_buckets = self.step_graphs.as_ref().map(|g| g.buckets().to_vec());
        let packed = prepare_bucketed_packed_inputs_with_buckets(
            examples,
            &active_weights,
            use_bucketing,
            custom_buckets.as_deref(),
        )?;
        let bucket_s = packed.bucket_s;

        let num_layers = self.model.config.num_hidden_layers;
        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);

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

        let allow_capture = self.config.neftune_noise_alpha <= 0.0;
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
                    for p in self.layers.iter().flat_map(LayerLora::iter) {
                        ops.zero_u32(batch, p.a_grad.view(), p.rank * p.in_dim)?;
                        ops.zero_u32(batch, p.b_grad.view(), p.out_dim * p.rank)?;
                    }
                    Ok(())
                };
                let z_rep = if let Some(ref mut sg) = cache {
                    sg.execute(zero_key, allow_capture, false, encode_zero)?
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
                log_z_bits: 0,
            };
            let cfg = &self.model.config;
            let cce_params = CceParams {
                seq_len: bucket_s,
                vocab: cfg.vocab_size,
                hidden_dim: cfg.hidden_size,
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
                    ids_v,
                    B::reborrow(pos_v),
                    B::reborrow(cu_v),
                    bucket_s,
                    true,
                    true,
                    None,
                )?;
                ops.chunked_ce_bwd_bf16(
                    batch,
                    &self.scratch.final_hidden,
                    self.model.lm_head_weight(),
                    &self.scratch.targets_dev,
                    &self.scratch.row_weights_dev,
                    &self.scratch.d_final,
                    None,
                    &self.scratch.loss_host,
                    &self.scratch.logprob_host,
                    &self.cce_scratch,
                    &cce_params,
                )?;
                ops.rmsnorm_bwd_bf16(
                    batch,
                    self.scratch.pre_final_hidden.view(),
                    self.model.final_norm.view(),
                    self.scratch.d_final.view(),
                    self.scratch.dh.view(),
                    bucket_s,
                    cfg.hidden_size,
                    true,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                batch.barrier()?;
                for l in (min_lora_layer..num_layers).rev() {
                    self.encode_layer_backward(
                        batch,
                        l,
                        B::reborrow(pos_v),
                        B::reborrow(cu_v),
                        bucket_s,
                        l > min_lora_layer,
                    )?;
                }
                Ok(())
            };
            let fp8_before = self
                .fp8_state
                .as_ref()
                .map(crate::fp8_delayed::Fp8DelayedState::counter_snapshot);
            let m_rep = crate::step_graph::execute_step_or_eager(
                self.model.dev.as_ref(),
                &mut cache,
                micro_key,
                allow_capture,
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

    /// Executes the bucket-independent gradient-accumulation optimizer graph
    /// (`AccumOptimizerStep`: GradNorm/Clip, Guarded Step Advance, FP32/Q8 AdamW `use_ctrl = 3`,
    /// BF16 Sync, and ZeroGrad), updating `lr` in-place with zero graph re-capture across cosine
    /// schedules and advancing `step` & `adapter_revision`.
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
                encode_lora_optim_use_ctrl3(self, &optim_ops, batch, max_norm)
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
        self.bump_adapter_revision();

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

    /// Runs a complete multi-micro-step gradient-accumulation SFT update inside the multi-bucket
    /// `TrainStepGraph`, normalizing per-token gradients across all micro-batches and finishing
    /// with a single graphed [`Self::train_accum_optim_step`].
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
            .map(|ex| ex.supervised_tokens())
            .sum();
        let inv_sup = if total_sup > 0 {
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
            let out = self.train_micro_step_sft_batch(mb, inv_sup, idx == 0, readback_metrics)?;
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
fn encode_lora_optim_use_ctrl3<B: Backend>(
    trainer: &CausalLoraTrainer<B>,
    optim_ops: &SharedOptimFusedOps<B>,
    batch: &mut B::Batch,
    max_norm: f32,
) -> Result<()> {
    let ops = &trainer.model.ops;
    ops.zero_u32(batch, trainer.scratch.opt_stats_dev.view(), 2)?;
    batch.barrier()?;
    for p in trainer.layers.iter().flat_map(LayerLora::iter) {
        optim_ops.grad_norm_sq_and_inf_f32(
            batch,
            p.a_grad.view(),
            trainer.scratch.opt_stats_dev.view(),
            p.rank * p.in_dim,
        )?;
        optim_ops.grad_norm_sq_and_inf_f32(
            batch,
            p.b_grad.view(),
            trainer.scratch.opt_stats_dev.view(),
            p.out_dim * p.rank,
        )?;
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

    for p in trainer.layers.iter().flat_map(LayerLora::iter) {
        for (param_f32, grad_f32, opt, count, lr_scale) in [
            (&p.a_f32, &p.a_grad, &p.a_opt, p.rank * p.in_dim, 1.0_f32),
            (
                &p.b_f32,
                &p.b_grad,
                &p.b_opt,
                p.out_dim * p.rank,
                trainer.config.lora_plus_b_lr_ratio,
            ),
        ] {
            let params = OptimAdamWGuardedParams {
                count: count as u32,
                lr: lr_scale,
                beta1: trainer.config.beta1,
                beta2: trainer.config.beta2,
                eps: trainer.config.eps,
                weight_decay: trainer.config.weight_decay,
                bc1_inv: 1.0,
                bc2_inv: 1.0,
                use_ctrl: 3,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            match opt {
                AdamState::Fp32 { m, v } => optim_ops.adamw_fp32_guarded_f32(
                    batch,
                    param_f32.view(),
                    grad_f32.view(),
                    m.view(),
                    v.view(),
                    trainer.scratch.opt_ctrl_dev.view(),
                    &params,
                )?,
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => optim_ops.adamw_q8_guarded_f32(
                    batch,
                    param_f32.view(),
                    grad_f32.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    trainer.scratch.opt_ctrl_dev.view(),
                    &params,
                )?,
            }
        }
    }
    batch.barrier()?;
    for p in trainer.layers.iter().flat_map(LayerLora::iter) {
        let a_n = p.rank * p.in_dim;
        let b_n = p.out_dim * p.rank;
        ops.f32_to_bf16(batch, p.a_f32.view(), p.a_bf16.view(), a_n)?;
        ops.f32_to_bf16(batch, p.b_f32.view(), p.b_bf16.view(), b_n)?;
        ops.zero_u32(batch, p.a_grad.view(), a_n)?;
        ops.zero_u32(batch, p.b_grad.view(), b_n)?;
    }
    Ok(())
}

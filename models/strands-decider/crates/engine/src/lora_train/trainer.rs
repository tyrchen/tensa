//! [`LoraTrainer`] lifecycle, forward/backward step orchestration, and AdamW optimization.

use std::{collections::HashSet, sync::Arc};

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{AdamWStepParams, ReadoutCeBwdParams};

use super::{
    config::{
        GRAD_NORM_BLOCKS_PER_TENSOR, LoraConfig, LoraEvalOutput, LoraExample, LoraStepStats,
        LoraTarget, OptimStepStats, pack_examples,
    },
    state::{LayerLora, LoraParam, LoraTrainScratch, SplitMix64, read_f32_slice},
};
use crate::{
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    model::{AttnProj, RopeCache, StrandsDeciderModel},
    readout::code_probabilities,
};

/// Pure-Rust static 35-layer LoRA trainer attached to a frozen GPU-resident
/// [`StrandsDeciderModel`].
pub struct LoraTrainer<B: Backend> {
    pub(super) model: Arc<StrandsDeciderModel<B>>,
    pub(super) config: LoraConfig,
    pub(super) layers: Vec<LayerLora<B>>,
    pub(super) readout_weight_gpu: B::Buffer,
    pub(super) rope: RopeCache<B>,
    pub(super) scratch: LoraTrainScratch<B>,
    pub(super) step: u64,
}

impl<B: Backend> std::fmt::Debug for LoraTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraTrainer")
            .field("rank", &self.config.rank)
            .field("alpha", &self.config.alpha)
            .field("trainable_params", &self.trainable_param_count())
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> LoraTrainer<B> {
    /// Total number of trainable FP32 LoRA parameters across all adapted layers.
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        self.layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::param_count)
            .sum()
    }

    /// Additional GPU memory allocated by the trainer (LoRA FP32+BF16+AdamW + activation
    /// workspace + GPU readout copy), excluding frozen base model weights.
    #[must_use]
    pub fn trainer_memory_bytes(&self) -> usize {
        let lora_bytes: usize = self
            .layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::memory_bytes)
            .sum();
        lora_bytes + self.scratch.memory_bytes() + self.readout_weight_gpu.len_bytes()
    }

    /// Completed optimizer step count.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Active LoRA configuration.
    #[must_use]
    pub const fn config(&self) -> &LoraConfig {
        &self.config
    }

    /// Underlying frozen base model shared by this trainer.
    #[must_use]
    pub const fn model(&self) -> &Arc<StrandsDeciderModel<B>> {
        &self.model
    }
}

impl<B: StrandsDeciderBackend> LoraTrainer<B> {
    /// Initializes a static LoRA trainer attached to `model` (zero duplicate base weights).
    ///
    /// # Errors
    ///
    /// Returns [`StrandsDeciderError`] on invalid config or GPU buffer allocation failure.
    pub fn new(model: Arc<StrandsDeciderModel<B>>, config: LoraConfig) -> Result<Self> {
        let tc = &model.config.text;
        config.validate(tc.num_hidden_layers)?;

        let dev = model.dev.as_ref();
        let target_set: HashSet<LoraTarget> = config.targets.iter().copied().collect();
        let (l_start, l_end) = config.layer_range.unwrap_or((0, tc.num_hidden_layers));
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let rank = config.rank;
        let mut rng = SplitMix64::new(config.seed);

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for (l, layer) in model.layers.iter().enumerate() {
            if l < l_start || l >= l_end {
                layers.push(LayerLora {
                    q: None,
                    k: None,
                    v: None,
                    o: None,
                    gate: None,
                    up: None,
                    down: None,
                });
                continue;
            }
            let q_dim = n_heads * layer.head_dim;
            let kv_dim = layer.kv_heads * layer.head_dim;
            let inter = layer.inter_dim;
            let (has_k, has_v) = match &layer.attn_proj {
                AttnProj::FusedQkv { k_eq_v, .. } => (true, !*k_eq_v),
                AttnProj::SharedQOnly { .. } => (false, false),
            };

            let opt8 = config.optimizer_8bit;
            let q = if target_set.contains(&LoraTarget::QProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::QProj,
                    d,
                    q_dim,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let k = if has_k && target_set.contains(&LoraTarget::KProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::KProj,
                    d,
                    kv_dim,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let v = if has_v && target_set.contains(&LoraTarget::VProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::VProj,
                    d,
                    kv_dim,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let o = if target_set.contains(&LoraTarget::OProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::OProj,
                    q_dim,
                    d,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let gate = if target_set.contains(&LoraTarget::GateProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::GateProj,
                    d,
                    inter,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let up = if target_set.contains(&LoraTarget::UpProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::UpProj,
                    d,
                    inter,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            let down = if target_set.contains(&LoraTarget::DownProj) {
                Some(LoraParam::allocate(
                    dev,
                    l,
                    LoraTarget::DownProj,
                    inter,
                    d,
                    rank,
                    opt8,
                    &mut rng,
                )?)
            } else {
                None
            };
            layers.push(LayerLora {
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
            });
        }

        let readout_weight_gpu = dev.device_buffer_from_slice(&model.readout_weight)?;
        let rope = RopeCache::build(dev, tc, 2048)?;
        let scratch = LoraTrainScratch::allocate(dev, tc, rank, 512, 16)?;

        Ok(Self {
            model,
            config,
            layers,
            readout_weight_gpu,
            rope,
            scratch,
            step: 0,
        })
    }

    /// Zeros all FP32 LoRA gradient accumulators on GPU.
    ///
    /// # Errors
    ///
    /// Propagates GPU command batch errors.
    pub fn zero_grad(&mut self) -> Result<()> {
        let dev = self.model.dev.as_ref();
        let mut batch = dev.begin_batch()?;
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_n = (p.rank * p.in_dim) as u32;
            let b_n = (p.out_dim * p.rank) as u32;
            self.model
                .kernels
                .zero_u32(&mut batch, p.a_grad.view(), a_n)?;
            self.model
                .kernels
                .zero_u32(&mut batch, p.b_grad.view(), b_n)?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Evaluates one example with the active LoRA weights (forward only, no gradients).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_example(&mut self, ex: &LoraExample) -> Result<LoraEvalOutput> {
        let mut out = self.forward_batch_inner(&[ex], true)?;
        out.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty forward_batch output".to_owned())
        })
    }

    /// Evaluates a packed micro-batch of `B >= 1` examples in ONE GPU command batch with active
    /// LoRA weights (`clade:RES-233`, P0).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_batch(&mut self, examples: &[&LoraExample]) -> Result<Vec<LoraEvalOutput>> {
        self.forward_batch_inner(examples, true)
    }

    /// Evaluates one example using ONLY the frozen base weights (`apply_lora = false`) — zero-copy
    /// reference policy $\pi_{\text{ref}}(\cdot \mid x)$ for KL-regularized RL / GRPO without
    /// allocating a second model in VRAM (`clade:DES-466`, Phase 3).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_base_reference(&mut self, ex: &LoraExample) -> Result<LoraEvalOutput> {
        let mut out = self.forward_batch_inner(&[ex], false)?;
        out.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty forward_batch output".to_owned())
        })
    }

    /// Evaluates a packed micro-batch of `B >= 1` examples using ONLY frozen base weights
    /// (`apply_lora = false`, zero extra VRAM) in ONE GPU command batch.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_base_reference_batch(
        &mut self,
        examples: &[&LoraExample],
    ) -> Result<Vec<LoraEvalOutput>> {
        self.forward_batch_inner(examples, false)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward_batch_inner(
        &mut self,
        examples: &[&LoraExample],
        apply_lora: bool,
    ) -> Result<Vec<LoraEvalOutput>> {
        let (seqs, total_s, max_seq, v_opts, all_ids, pos_all, last_rows, last_pos) =
            pack_examples(examples)?;
        let batch_size = examples.len();
        let dev = self.model.dev.as_ref();
        let tc = &self.model.config.text;
        self.rope.ensure_capacity(dev, tc, max_seq)?;
        self.scratch
            .ensure_capacity(dev, tc, self.config.rank, total_s, batch_size)?;

        let ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_rows)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos)?;

        let mut batch = dev.begin_batch()?;
        self.encode_forward_pass(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            last_row_buf.view(),
            last_pos_buf.view(),
            &seqs,
            total_s,
            v_opts,
            false,
            apply_lora,
        )?;
        // Copy raw logits [B, V] into host-visible buffer
        self.model.kernels.scatter_rows(
            &mut batch,
            self.scratch.logits_raw.view(),
            self.scratch.logits_host.view(),
            batch_size as u32,
            v_opts as u32,
            0,
        )?;
        batch.commit_and_wait()?;

        let raw_bytes = &self.scratch.logits_host.as_bytes()?[..batch_size * v_opts * 2];
        let mut results = Vec::with_capacity(batch_size);
        let softcap = self.model.config.decision.final_logit_softcapping;
        let temp = self.model.config.decision.temperature;
        for (bi, &ex) in examples.iter().enumerate() {
            let row_bytes = &raw_bytes[bi * v_opts * 2..(bi + 1) * v_opts * 2];
            let raw_logits: Vec<f32> = row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect();
            let probs = code_probabilities(&raw_logits, softcap, temp);
            let predicted = probs
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx);
            let nll = -probs[ex.target].max(1e-30).ln();
            results.push(LoraEvalOutput {
                probs,
                raw_logits,
                nll,
                predicted,
                correct: predicted == ex.target,
            });
        }
        Ok(results)
    }

    /// Runs a forward pass with active LoRA weights, invokes `loss_and_grad(&raw_logits)` to
    /// compute an arbitrary custom loss and exact logit gradient `d_logits_raw` (e.g., GRPO
    /// clipped surrogate + exact analytical KL + entropy, DPO, or asymmetric utility), and
    /// immediately backpropagates `d_logits_raw` through all 35 layers reusing the forward
    /// activations with ZERO extra forward pass (`clade:DES-466`, Phase 3).
    ///
    /// Returns `(custom_output, raw_logits)`.
    ///
    /// # Errors
    ///
    /// Propagates validation, user callback, or GPU execution errors.
    pub fn forward_backward_custom<T, F>(
        &mut self,
        ex: &LoraExample,
        loss_and_grad: F,
    ) -> Result<(T, Vec<f32>)>
    where
        F: FnOnce(&[f32]) -> Result<(T, Vec<f32>)>,
    {
        let mut opt_f = Some(loss_and_grad);
        let (mut outs, mut logits) = self.forward_backward_custom_batch(&[ex], |_, row| {
            let f = opt_f.take().ok_or_else(|| {
                StrandsDeciderError::InvalidRequest("callback already invoked".to_owned())
            })?;
            f(row)
        })?;
        let out = outs.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty custom batch output".to_owned())
        })?;
        let raw = logits.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty custom batch logits".to_owned())
        })?;
        Ok((out, raw))
    }

    /// Runs a packed varlen micro-batch forward + custom per-example FP64 loss/grad callback +
    /// single-batch 35-layer backward across all `B >= 1` examples (`clade:RES-233`, P0).
    ///
    /// Amortizes ALL 35 layers of weight reads across `B` examples (in particular turning the
    /// 20 KV-shared layers from `M = 1` GEMV into `M = B` batched GEMM!).
    ///
    /// # Errors
    ///
    /// Propagates validation, user callback, or GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn forward_backward_custom_batch<T, F>(
        &mut self,
        examples: &[&LoraExample],
        mut loss_and_grad: F,
    ) -> Result<(Vec<T>, Vec<Vec<f32>>)>
    where
        F: FnMut(usize, &[f32]) -> Result<(T, Vec<f32>)>,
    {
        let (seqs, total_s, max_seq, v_opts, all_ids, pos_all, last_rows, last_pos) =
            pack_examples(examples)?;
        let batch_size = examples.len();
        let dev = self.model.dev.as_ref();
        let tc = &self.model.config.text;
        let first_shared = tc.first_kv_shared_layer();
        let num_layers = tc.num_hidden_layers;

        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);
        let need_kv_grads = min_lora_layer < first_shared;
        let use_ns_cache = need_kv_grads && total_s <= self.config.checkpoint_threshold_seq;

        self.rope.ensure_capacity(dev, tc, max_seq)?;
        self.scratch
            .ensure_capacity(dev, tc, self.config.rank, total_s, batch_size)?;
        if use_ns_cache {
            self.scratch
                .ensure_ns_cache(dev, tc, total_s, self.config.checkpoint_threshold_seq)?;
        }

        let ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_rows)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos)?;

        // Phase A: Packed forward pass + read back tiny `[B, V]` logits
        {
            let mut batch = dev.begin_batch()?;
            self.encode_forward_pass(
                &mut batch,
                ids_buf.view(),
                pos_buf.view(),
                last_row_buf.view(),
                last_pos_buf.view(),
                &seqs,
                total_s,
                v_opts,
                use_ns_cache,
                true,
            )?;
            self.model.kernels.scatter_rows(
                &mut batch,
                self.scratch.logits_raw.view(),
                self.scratch.logits_host.view(),
                batch_size as u32,
                v_opts as u32,
                0,
            )?;
            batch.commit_and_wait()?;
        }

        let raw_bytes = &self.scratch.logits_host.as_bytes()?[..batch_size * v_opts * 2];
        let mut custom_outs = Vec::with_capacity(batch_size);
        let mut all_raw_logits = Vec::with_capacity(batch_size);
        let mut d_logits_bf16 = Vec::with_capacity(batch_size * v_opts);

        // Phase B: Custom FP64 loss & analytical logit gradient per example on CPU
        for bi in 0..batch_size {
            let row_bytes = &raw_bytes[bi * v_opts * 2..(bi + 1) * v_opts * 2];
            let raw_logits: Vec<f32> = row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32())
                .collect();
            let (out_i, d_i) = loss_and_grad(bi, &raw_logits)?;
            if d_i.len() != v_opts {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "custom d_logits[{bi}] len ({}) != num_options ({v_opts})",
                    d_i.len()
                )));
            }
            d_logits_bf16.extend(d_i.iter().map(|&v| bf16::from_f32(v)));
            custom_outs.push(out_i);
            all_raw_logits.push(raw_logits);
        }
        let d_logits_buf = dev.device_buffer_from_slice(&d_logits_bf16)?;

        // Phase C: Single-batch 35-layer backward directly from `d_logits_buf[B, V]`
        {
            let mut batch = dev.begin_batch()?;
            self.encode_backward_from_d_logits(
                &mut batch,
                d_logits_buf.view(),
                pos_buf.view(),
                last_pos_buf.view(),
                &seqs,
                &last_rows,
                total_s,
                v_opts,
                min_lora_layer,
                need_kv_grads,
                use_ns_cache,
            )?;
            batch.commit_and_wait()?;
        }

        Ok((custom_outs, all_raw_logits))
    }

    /// Runs a full 35-layer forward + loss + 35-layer backward pass for one example in ONE single
    /// GPU command batch, accumulating FP32 gradients into every LoRA adapter's `a_grad`/`b_grad`.
    ///
    /// Pass `loss_weight = 1.0 / grad_accum_steps as f32` for mini-batch gradient accumulation, or
    /// an advantage weight for `ReadoutLossMode::Linear` RL updates.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn forward_backward(
        &mut self,
        ex: &LoraExample,
        loss_weight: f32,
    ) -> Result<LoraStepStats> {
        let mut stats = self.forward_backward_batch(&[ex], &[loss_weight])?;
        stats.pop().ok_or_else(|| {
            StrandsDeciderError::InvalidRequest("empty forward_backward_batch output".to_owned())
        })
    }

    /// Runs a full 35-layer packed varlen forward + loss + 35-layer backward pass for `B >= 1`
    /// examples in ONE single GPU command batch (`clade:RES-233`, P0).
    ///
    /// All non-shared layers (`0..first_shared`) execute on the contiguous packed sequence
    /// `[sum(S_b), D]` (zero padding waste) and all KV-shared layers (`first_shared..L`) execute
    /// on `[B, D]`, amortizing weight memory traffic by `B`x.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    pub fn forward_backward_batch(
        &mut self,
        examples: &[&LoraExample],
        loss_weights: &[f32],
    ) -> Result<Vec<LoraStepStats>> {
        if examples.len() != loss_weights.len() {
            return Err(StrandsDeciderError::InvalidRequest(format!(
                "examples len ({}) != loss_weights len ({})",
                examples.len(),
                loss_weights.len()
            )));
        }
        let (seqs, total_s, max_seq, v_opts, all_ids, pos_all, last_rows, last_pos) =
            pack_examples(examples)?;
        let loss_mode = examples[0].loss_mode;
        for (bi, ex) in examples.iter().enumerate() {
            if ex.loss_mode != loss_mode {
                return Err(StrandsDeciderError::InvalidRequest(format!(
                    "batch example {bi} loss_mode ({:?}) != batch[0] ({loss_mode:?})",
                    ex.loss_mode
                )));
            }
        }
        let batch_size = examples.len();
        let dev = self.model.dev.as_ref();
        let tc = &self.model.config.text;
        let first_shared = tc.first_kv_shared_layer();
        let num_layers = tc.num_hidden_layers;

        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);
        let need_kv_grads = min_lora_layer < first_shared;
        let use_ns_cache = need_kv_grads && total_s <= self.config.checkpoint_threshold_seq;

        self.rope.ensure_capacity(dev, tc, max_seq)?;
        self.scratch
            .ensure_capacity(dev, tc, self.config.rank, total_s, batch_size)?;
        if use_ns_cache {
            self.scratch
                .ensure_ns_cache(dev, tc, total_s, self.config.checkpoint_threshold_seq)?;
        }

        let targets: Vec<u32> = examples.iter().map(|e| e.target as u32).collect();

        let ids_buf = dev.device_buffer_from_slice(&all_ids)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_all)?;
        let last_row_buf = dev.device_buffer_from_slice(&last_rows)?;
        let last_pos_buf = dev.device_buffer_from_slice(&last_pos)?;
        let target_buf = dev.device_buffer_from_slice(&targets)?;
        let weight_buf = dev.device_buffer_from_slice(loss_weights)?;

        let mut batch = dev.begin_batch()?;

        // 1. Packed 35-layer forward pass
        self.encode_forward_pass(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            last_row_buf.view(),
            last_pos_buf.view(),
            &seqs,
            total_s,
            v_opts,
            use_ns_cache,
            true,
        )?;
        // Copy raw logits [B, V] to host for argmax prediction metric
        self.model.kernels.scatter_rows(
            &mut batch,
            self.scratch.logits_raw.view(),
            self.scratch.logits_host.view(),
            batch_size as u32,
            v_opts as u32,
            0,
        )?;

        // 2. Readout softcap + temperature + loss backward on [B, V]
        let train = self.model.kernels.train_ops();
        let ce_params = ReadoutCeBwdParams {
            rows: batch_size as u32,
            vocab: v_opts as u32,
            mode: loss_mode as u32,
            softcap: self.model.config.decision.final_logit_softcapping,
            temperature: self.model.config.decision.temperature,
            emd_weight: self.config.emd_weight,
            _pad0: 0,
            _pad1: 0,
        };
        train.readout_ce_bwd_bf16(
            &mut batch,
            self.scratch.logits_raw.view(),
            target_buf.view(),
            weight_buf.view(),
            self.scratch.d_logits_raw.view(),
            self.scratch.loss_host.view(),
            self.scratch.logprob_host.view(),
            self.scratch.entropy_host.view(),
            &ce_params,
        )?;
        batch.barrier()?;

        // 3. Full 35-layer packed backward from `d_logits_raw[B, V]`
        self.encode_backward_from_d_logits(
            &mut batch,
            self.scratch.d_logits_raw.view(),
            pos_buf.view(),
            last_pos_buf.view(),
            &seqs,
            &last_rows,
            total_s,
            v_opts,
            min_lora_layer,
            need_kv_grads,
            use_ns_cache,
        )?;

        batch.commit_and_wait()?;

        let losses = read_f32_slice::<B>(&self.scratch.loss_host, batch_size)?;
        let logprobs = read_f32_slice::<B>(&self.scratch.logprob_host, batch_size)?;
        let entropies = read_f32_slice::<B>(&self.scratch.entropy_host, batch_size)?;
        let raw_bytes = &self.scratch.logits_host.as_bytes()?[..batch_size * v_opts * 2];

        let mut out = Vec::with_capacity(batch_size);
        for (bi, &ex) in examples.iter().enumerate() {
            let row_bytes = &raw_bytes[bi * v_opts * 2..(bi + 1) * v_opts * 2];
            let predicted = row_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    bf16::from_le_bytes(**a)
                        .to_f32()
                        .total_cmp(&bf16::from_le_bytes(**b).to_f32())
                })
                .map_or(0, |(idx, _)| idx);
            out.push(LoraStepStats {
                loss: losses[bi],
                logprob: logprobs[bi],
                entropy: entropies[bi],
                predicted,
                correct: predicted == ex.target,
            });
        }
        Ok(out)
    }

    /// Computes global L2 gradient norm across all LoRA parameters, applies gradient clipping, and
    /// runs fused FP32 AdamW + zero-grad + BF16 sync in ONE GPU command batch.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn optim_step(&mut self, lr: f32) -> Result<OptimStepStats> {
        let dev = self.model.dev.as_ref();
        let train = self.model.kernels.train_ops();

        // Pass 1: global L2 gradient norm squared across all LoRA A and B tensors in ONE GPU batch!
        let mut total_blocks = 0_usize;
        {
            let mut batch = dev.begin_batch()?;
            for p in self.layers.iter().flat_map(LayerLora::iter) {
                for (grad_buf, count) in [
                    (&p.a_grad, p.rank * p.in_dim),
                    (&p.b_grad, p.out_dim * p.rank),
                ] {
                    let blocks = count.div_ceil(256).clamp(1, GRAD_NORM_BLOCKS_PER_TENSOR);
                    let dst = self
                        .scratch
                        .grad_norm_host
                        .slice(total_blocks * 4, blocks * 4)?;
                    train.grad_norm_sq_f32(&mut batch, grad_buf.view(), dst, count, blocks)?;
                    total_blocks += blocks;
                }
            }
            batch.commit_and_wait()?;
        }
        let mut norm_sq_total = 0.0_f64;
        if total_blocks > 0 {
            let raw = &self.scratch.grad_norm_host.as_bytes()?[..total_blocks * 4];
            for &chunk in raw.as_chunks::<4>().0 {
                norm_sq_total += f64::from(f32::from_le_bytes(chunk));
            }
        }
        let grad_norm = norm_sq_total.sqrt() as f32;
        let grad_scale = if self.config.grad_clip_norm > 0.0
            && grad_norm.is_finite()
            && grad_norm > self.config.grad_clip_norm
        {
            self.config.grad_clip_norm / grad_norm
        } else {
            1.0
        };

        // Pass 2: fused FP32 AdamW + zero_grad + sync_bf16 for all LoRA tensors in one batch
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - self.config.beta1.powi(t);
        let bc2 = 1.0 - self.config.beta2.powi(t);

        let mut batch = dev.begin_batch()?;
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let a_params = AdamWStepParams {
                count: (p.rank * p.in_dim) as u32,
                lr,
                beta1: self.config.beta1,
                beta2: self.config.beta2,
                eps: self.config.eps,
                weight_decay: self.config.weight_decay,
                grad_scale,
                bc1,
                bc2,
                zero_grad: 1,
                sync_bf16: 1,
                _pad: 0,
            };
            p.a_opt.encode_step(
                train,
                &mut batch,
                p.a_f32.view(),
                p.a_grad.view(),
                p.a_bf16.view(),
                &a_params,
            )?;

            let b_params = AdamWStepParams {
                count: (p.out_dim * p.rank) as u32,
                lr: lr * self.config.lora_plus_b_lr_ratio,
                ..a_params
            };
            p.b_opt.encode_step(
                train,
                &mut batch,
                p.b_f32.view(),
                p.b_grad.view(),
                p.b_bf16.view(),
                &b_params,
            )?;
        }
        batch.commit_and_wait()?;

        Ok(OptimStepStats {
            step: self.step,
            lr,
            grad_norm,
            grad_scale,
        })
    }
}

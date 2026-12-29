//! Zero-PyTorch dense Causal LM LoRA / QLoRA / LoRA+ / 8-bit AdamW trainer with `1.00 MiB`
//! Apple Cut Cross-Entropy (CCE), per-layer activation checkpointing, in-memory adapter snapshots,
//! and atomic full-state checkpointing (`clade:RES-233`, Stage A).
#![forbid(unsafe_code)]

mod backward;
mod export;
mod state;

use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

pub use export::read_peft_adapter_metadata;
use half::bf16;
pub(crate) use state::{
    AdamState, LayerLora, LoraParam, PackedSeq, RopeCache, TrainScratch, read_f32_host,
    validate_causal_example,
};
pub use state::{
    CausalForwardOutput, CausalLoraConfig, CausalStepStats, LoraAdapterSnapshot, LoraTarget,
    OptimStepStats, SplitMix64,
};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{AdamWStepParams, CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutLossMode};

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    model::CausalLmModel,
};

/// Generic dense Causal LM LoRA/QLoRA trainer supporting SFT, linear per-token RL/DPO backward,
/// zero-copy reference evaluation (`apply_lora = false`), snapshots, and atomic checkpointing.
pub struct CausalLoraTrainer<B: Backend> {
    pub(crate) model: Arc<CausalLmModel<B>>,
    pub(crate) config: CausalLoraConfig,
    pub(crate) layers: Vec<LayerLora<B>>,
    pub(crate) rope: RopeCache<B>,
    pub(crate) scratch: TrainScratch<B>,
    pub(super) cce_scratch: CceScratch<B>,
    pub(super) step: u64,
}

impl<B: Backend> std::fmt::Debug for CausalLoraTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CausalLoraTrainer")
            .field("rank", &self.config.rank)
            .field("alpha", &self.config.alpha)
            .field("trainable_params", &self.trainable_param_count())
            .field("optimizer_8bit", &self.config.optimizer_8bit)
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CausalLoraTrainer<B> {
    /// Initializes a zero-PyTorch Causal LM LoRA trainer attached to `model` (zero duplicate
    /// base weights).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid config or GPU allocation failure.
    pub fn new(model: Arc<CausalLmModel<B>>, config: CausalLoraConfig) -> Result<Self> {
        let cfg = &model.config;
        config.validate(cfg.num_hidden_layers)?;

        let dev = model.dev.as_ref();
        let target_set: HashSet<LoraTarget> = config.targets.iter().copied().collect();
        let (l_start, l_end) = config.layer_range.unwrap_or((0, cfg.num_hidden_layers));
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let rank = config.rank;
        let opt8 = config.optimizer_8bit;
        let mut rng = SplitMix64::new(config.seed);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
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
            let alloc = |t: LoraTarget,
                         in_d: usize,
                         out_d: usize,
                         r: &mut SplitMix64|
             -> Result<Option<LoraParam<B>>> {
                if target_set.contains(&t) {
                    Ok(Some(LoraParam::allocate(
                        dev, l, t, in_d, out_d, rank, opt8, r,
                    )?))
                } else {
                    Ok(None)
                }
            };
            let q = alloc(LoraTarget::QProj, d, q_dim, &mut rng)?;
            let k = alloc(LoraTarget::KProj, d, kv_dim, &mut rng)?;
            let v = alloc(LoraTarget::VProj, d, kv_dim, &mut rng)?;
            let o = alloc(LoraTarget::OProj, q_dim, d, &mut rng)?;
            let gate = alloc(LoraTarget::GateProj, d, inter, &mut rng)?;
            let up = alloc(LoraTarget::UpProj, d, inter, &mut rng)?;
            let down = alloc(LoraTarget::DownProj, inter, d, &mut rng)?;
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

        let rope = RopeCache::build(dev, cfg, 1024)?;
        let scratch = TrainScratch::allocate(dev, cfg, rank, 256)?;
        let cce_scratch = if config.cce_chunk_s == CceScratch::<B>::DEFAULT_CHUNK_S
            && config.cce_chunk_v == CceScratch::<B>::DEFAULT_CHUNK_V
        {
            CceScratch::with_adaptive_budget(dev)?
        } else {
            CceScratch::allocate(dev, config.cce_chunk_s, config.cce_chunk_v)?
        };

        Ok(Self {
            model,
            config,
            layers,
            rope,
            scratch,
            cce_scratch,
            step: 0,
        })
    }

    /// Total trainable FP32 LoRA parameters.
    #[must_use]
    pub fn trainable_param_count(&self) -> usize {
        self.layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::param_count)
            .sum()
    }

    /// Additional GPU memory allocated by this trainer (LoRA + optimizer + activation checkpoints
    /// + `1.00 MiB` Apple CCE workspace), excluding frozen base model weights.
    #[must_use]
    pub fn trainer_memory_bytes(&self) -> usize {
        let lora_b: usize = self
            .layers
            .iter()
            .flat_map(LayerLora::iter)
            .map(LoraParam::memory_bytes)
            .sum();
        lora_b + self.scratch.memory_bytes() + self.cce_scratch.memory_bytes()
    }

    /// Completed optimizer steps.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Active LoRA configuration.
    #[must_use]
    pub const fn config(&self) -> &CausalLoraConfig {
        &self.config
    }

    /// Shared underlying frozen base Causal LM.
    #[must_use]
    pub const fn model(&self) -> &Arc<CausalLmModel<B>> {
        &self.model
    }

    /// Reads all accumulated FP32 LoRA gradients `(dA, dB)` keyed by `"layers.{l}.{sub}.{dA|dB}"`.
    ///
    /// # Errors
    ///
    /// Propagates GPU readback errors.
    pub fn read_lora_grads(&self) -> Result<BTreeMap<String, Vec<f32>>> {
        let mut out = BTreeMap::new();
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            let k = p.key();
            out.insert(
                format!("{k}.dA"),
                self.read_f32_vec(&p.a_grad, p.rank * p.in_dim)?,
            );
            out.insert(
                format!("{k}.dB"),
                self.read_f32_vec(&p.b_grad, p.out_dim * p.rank)?,
            );
        }
        Ok(out)
    }

    /// Replaces the FP32 master and synced BF16 compute matrices for all LoRA parameters from a
    /// map keyed by `"layers.{l}.{sub}"` -> `(a_f32, b_f32)`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Weight`] on missing key or length mismatch.
    pub fn set_lora_weights(
        &mut self,
        weights: &BTreeMap<String, (Vec<f32>, Vec<f32>)>,
    ) -> Result<()> {
        let snap = LoraAdapterSnapshot {
            step: self.step,
            weights: weights.clone(),
        };
        self.restore_snapshot(&snap)
    }

    /// Zeros all FP32 LoRA gradient accumulators on GPU.
    ///
    /// # Errors
    ///
    /// Propagates GPU batch errors.
    pub fn zero_grad(&mut self) -> Result<()> {
        let dev = self.model.dev.as_ref();
        let mut batch = dev.begin_batch()?;
        for p in self.layers.iter().flat_map(LayerLora::iter) {
            self.model
                .ops
                .zero_u32(&mut batch, p.a_grad.view(), p.rank * p.in_dim)?;
            self.model
                .ops
                .zero_u32(&mut batch, p.b_grad.view(), p.out_dim * p.rank)?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }

    /// Evaluates exact per-token target `logprobs` via Pass-1-only Apple CCE (`1.00 MiB` scratch).
    ///
    /// Pass `apply_lora = false` to evaluate the frozen reference policy $\pi_{\text{ref}}$ with
    /// zero extra model VRAM!
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid input or GPU execution errors.
    pub fn forward_logprobs(
        &mut self,
        ex: &CausalExample,
        apply_lora: bool,
    ) -> Result<CausalForwardOutput> {
        let mut outs = self.forward_logprobs_batch(&[ex], apply_lora)?;
        outs.pop().ok_or_else(|| {
            LmTrainError::InvalidInput("empty output from single-example forward".to_owned())
        })
    }

    /// Evaluates exact per-token target `logprobs` for a packed varlen micro-batch in ONE GPU
    /// command batch (block-diagonal causal SDPA + per-sequence RoPE resets + amortized `1.00 MiB`
    /// Pass-1 Apple CCE).
    ///
    /// Pass `apply_lora = false` to batch-score the frozen reference policy $\pi_{\text{ref}}$
    /// with zero extra model VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid input or GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn forward_logprobs_batch(
        &mut self,
        examples: &[&CausalExample],
        apply_lora: bool,
    ) -> Result<Vec<CausalForwardOutput>> {
        if examples.is_empty() {
            return Ok(Vec::new());
        }
        let mut total_s = 0_usize;
        let mut max_seq_len = 0_usize;
        let mut segs = Vec::with_capacity(examples.len());
        for &ex in examples {
            validate_causal_example(ex)?;
            let len = ex.seq_len();
            segs.push(PackedSeq {
                offset: total_s,
                len,
            });
            total_s += len;
            max_seq_len = max_seq_len.max(len);
        }

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        self.rope.ensure_capacity(dev, cfg, max_seq_len)?;
        self.scratch
            .ensure_capacity(dev, cfg, self.config.rank, total_s)?;

        let mut ids_i32 = Vec::with_capacity(total_s);
        let mut pos_ids = Vec::with_capacity(total_s);
        let mut targets = Vec::with_capacity(total_s);
        for &ex in examples {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
            pos_ids.extend(0..ex.seq_len() as u32);
            targets.extend_from_slice(&ex.targets);
        }
        let ones = vec![1.0_f32; total_s];
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&targets)?;
        let wt_buf = dev.device_buffer_from_slice(&ones)?;

        let mut batch = dev.begin_batch()?;
        self.encode_full_forward(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            &segs,
            total_s,
            apply_lora,
            None,
        )?;

        let cce_params = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: cfg.hidden_size,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
            temperature: 1.0,
        };
        self.model.ops.chunked_logprobs_fwd_bf16(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
        )?;
        batch.commit_and_wait()?;

        let all_logprobs = read_f32_host::<B>(&self.scratch.logprob_host, total_s)?;
        let mut out = Vec::with_capacity(examples.len());
        for (&ex, seg) in examples.iter().zip(&segs) {
            let lp_slice = &all_logprobs[seg.offset..seg.offset + seg.len];
            let mut sup = 0_usize;
            let mut nll_sum = 0.0_f64;
            for (&t, &lp) in ex.targets.iter().zip(lp_slice) {
                if t != CCE_IGNORE_INDEX {
                    sup += 1;
                    nll_sum -= f64::from(lp);
                }
            }
            out.push(CausalForwardOutput {
                logprobs: lp_slice.to_vec(),
                mean_nll: nll_sum / (sup.max(1) as f64),
                supervised_tokens: sup,
            });
        }
        Ok(out)
    }

    /// Runs a full causal forward + `1.00 MiB` Apple CCE cross-entropy loss + L-layer checkpointed
    /// backward pass for one supervised SFT example in ONE GPU command batch, accumulating FP32
    /// gradients into all LoRA `a_grad` / `b_grad` buffers.
    ///
    /// Pass `loss_weight = 1.0 / total_supervised_tokens_in_batch as f32` for exact token-mean SFT.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_sft(
        &mut self,
        ex: &CausalExample,
        loss_weight: f32,
    ) -> Result<CausalStepStats> {
        let mut stats = self.forward_backward_sft_batch(&[ex], loss_weight)?;
        stats.pop().ok_or_else(|| {
            LmTrainError::InvalidInput("empty stats from single-example SFT".to_owned())
        })
    }

    /// Runs a packed varlen micro-batch of supervised SFT examples in ONE GPU command batch with
    /// block-diagonal causal attention, per-sequence RoPE position resets, and amortized `1.00 MiB`
    /// Apple CCE over `[total_s, D]`.
    ///
    /// Mathematically equivalent to calling [`Self::forward_backward_sft`] on each example
    /// sequentially, while dramatically improving GEMM / CCE utilization on short sequences.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_sft_batch(
        &mut self,
        examples: &[&CausalExample],
        loss_weight: f32,
    ) -> Result<Vec<CausalStepStats>> {
        if examples.is_empty() {
            return Ok(Vec::new());
        }
        let total_s: usize = examples.iter().map(|e| e.seq_len()).sum();
        let weights = vec![loss_weight; total_s];
        self.forward_backward_packed(examples, &weights, ReadoutLossMode::CrossEntropy)
    }

    /// Runs a full causal forward + `1.00 MiB` Apple CCE linear loss `sum_t coeffs[t] * log p_t`
    /// + L-layer checkpointed backward pass in ONE GPU command batch.
    ///
    /// Because `coeffs[t]` is the exact analytical derivative $\partial \mathcal{L} / \partial
    /// \log \pi_\theta(y_t)$, this single primitive drives **GRPO, RLOO, Dr. GRPO, DPO, GKD,
    /// SDFT, and arbitrary user-defined losses** at full 151k/262k vocabulary with zero `[S, V]`
    /// logit materialization!
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_linear(
        &mut self,
        ex: &CausalExample,
        token_coeffs: &[f32],
    ) -> Result<CausalStepStats> {
        let mut stats = self.forward_backward_linear_batch(&[ex], &[token_coeffs])?;
        stats.pop().ok_or_else(|| {
            LmTrainError::InvalidInput("empty stats from single-example linear backward".to_owned())
        })
    }

    /// Runs a packed varlen micro-batch of linear per-token RL/DPO backward passes in ONE GPU
    /// command batch with block-diagonal causal attention and amortized `1.00 MiB` Apple CCE.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU execution failure.
    pub fn forward_backward_linear_batch(
        &mut self,
        examples: &[&CausalExample],
        token_coeffs: &[&[f32]],
    ) -> Result<Vec<CausalStepStats>> {
        if examples.is_empty() {
            return Ok(Vec::new());
        }
        if examples.len() != token_coeffs.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "examples len ({}) != token_coeffs len ({})",
                examples.len(),
                token_coeffs.len()
            )));
        }
        let mut flat_weights = Vec::new();
        for (&ex, &coeffs) in examples.iter().zip(token_coeffs) {
            if coeffs.len() != ex.seq_len() {
                return Err(LmTrainError::InvalidInput(format!(
                    "token_coeffs len ({}) != seq_len ({})",
                    coeffs.len(),
                    ex.seq_len()
                )));
            }
            flat_weights.extend_from_slice(coeffs);
        }
        self.forward_backward_packed(examples, &flat_weights, ReadoutLossMode::Linear)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward_backward_packed(
        &mut self,
        examples: &[&CausalExample],
        row_weights: &[f32],
        mode: ReadoutLossMode,
    ) -> Result<Vec<CausalStepStats>> {
        let mut total_s = 0_usize;
        let mut max_seq_len = 0_usize;
        let mut segs = Vec::with_capacity(examples.len());
        for &ex in examples {
            validate_causal_example(ex)?;
            let len = ex.seq_len();
            segs.push(PackedSeq {
                offset: total_s,
                len,
            });
            total_s += len;
            max_seq_len = max_seq_len.max(len);
        }
        if row_weights.len() != total_s {
            return Err(LmTrainError::InvalidInput(format!(
                "row_weights len ({}) != packed total_s ({total_s})",
                row_weights.len()
            )));
        }

        let dev = self.model.dev.as_ref();
        let cfg = &self.model.config;
        let num_layers = cfg.num_hidden_layers;
        let min_lora_layer = self
            .layers
            .iter()
            .position(|ll| ll.iter().next().is_some())
            .unwrap_or(num_layers);

        self.rope.ensure_capacity(dev, cfg, max_seq_len)?;
        self.scratch
            .ensure_capacity(dev, cfg, self.config.rank, total_s)?;

        let mut ids_i32 = Vec::with_capacity(total_s);
        let mut pos_ids = Vec::with_capacity(total_s);
        let mut targets = Vec::with_capacity(total_s);
        for &ex in examples {
            ids_i32.extend(ex.input_ids.iter().map(|&id| id as i32));
            pos_ids.extend(0..ex.seq_len() as u32);
            targets.extend_from_slice(&ex.targets);
        }
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&targets)?;
        let wt_buf = dev.device_buffer_from_slice(row_weights)?;

        let neftune_buf =
            if self.config.neftune_noise_alpha > 0.0 && mode == ReadoutLossMode::CrossEntropy {
                let avg_len = (total_s as f64) / (examples.len().max(1) as f64);
                #[allow(clippy::cast_possible_truncation)]
                let mag = self.config.neftune_noise_alpha
                    / ((avg_len * (cfg.hidden_size as f64)).sqrt().max(1.0) as f32);
                let mut nrng = SplitMix64::new(
                    self.config
                        .seed
                        .wrapping_add(self.step.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_add(total_s as u64),
                );
                let n_elems = total_s * cfg.hidden_size;
                let mut noise = Vec::with_capacity(n_elems);
                for _ in 0..n_elems {
                    #[allow(clippy::cast_possible_truncation)]
                    let u = (nrng.next_f64() * 2.0 - 1.0) as f32;
                    noise.push(bf16::from_f32(u));
                }
                Some((dev.device_buffer_from_slice(&noise)?, mag))
            } else {
                None
            };

        let mut batch = dev.begin_batch()?;

        // 1. Full L-layer packed forward saving ONLY `layer_inputs[l]` checkpoints
        self.encode_full_forward(
            &mut batch,
            ids_buf.view(),
            pos_buf.view(),
            &segs,
            total_s,
            true,
            neftune_buf.as_ref().map(|(b, m)| (b.view(), *m)),
        )?;

        // 2. Apple CCE chunked LM-head loss + exact `d_final[total_s, D]` in 1.00 MiB scratch
        let cce_params = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: cfg.hidden_size,
            mode,
            softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
            temperature: 1.0,
        };
        self.model.ops.chunked_ce_bwd_bf16(
            &mut batch,
            &self.scratch.final_hidden,
            self.model.lm_head_weight(),
            &tgt_buf,
            &wt_buf,
            &self.scratch.d_final,
            None,
            &self.scratch.loss_host,
            &self.scratch.logprob_host,
            &self.cce_scratch,
            &cce_params,
        )?;

        // 3. Final RMSNorm backward -> `dh[total_s, D]`
        self.model.ops.rmsnorm_bwd_bf16(
            &mut batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.d_final.view(),
            self.scratch.dh.view(),
            total_s,
            cfg.hidden_size,
            true,
            cfg.rms_norm_eps,
            0.0,
        )?;
        batch.barrier()?;

        // 4. Reverse layer sweep with per-layer activation recomputation
        for l in (min_lora_layer..num_layers).rev() {
            self.encode_layer_backward(
                &mut batch,
                l,
                pos_buf.view(),
                &segs,
                total_s,
                l > min_lora_layer,
            )?;
        }

        batch.commit_and_wait()?;

        let losses = read_f32_host::<B>(&self.scratch.loss_host, total_s)?;
        let logprobs = read_f32_host::<B>(&self.scratch.logprob_host, total_s)?;
        let mut out = Vec::with_capacity(examples.len());
        for (&ex, seg) in examples.iter().zip(&segs) {
            let ls_slice = &losses[seg.offset..seg.offset + seg.len];
            let lp_slice = &logprobs[seg.offset..seg.offset + seg.len];
            let mut total_loss = 0.0_f64;
            let mut nll_sum = 0.0_f64;
            let mut sup = 0_usize;
            for ((&t, &ls), &lp) in ex.targets.iter().zip(ls_slice).zip(lp_slice) {
                if t != CCE_IGNORE_INDEX {
                    total_loss += f64::from(ls);
                    nll_sum -= f64::from(lp);
                    sup += 1;
                }
            }
            out.push(CausalStepStats {
                total_loss,
                mean_nll: nll_sum / (sup.max(1) as f64),
                supervised_tokens: sup,
                logprobs: lp_slice.to_vec(),
            });
        }
        Ok(out)
    }

    /// Computes global L2 gradient norm, applies gradient clipping, and runs fused FP32 or 8-bit
    /// block-quantized AdamW + LoRA+ + zero-grad + BF16 sync in ONE GPU command batch.
    ///
    /// # Errors
    ///
    /// Propagates GPU execution errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn optim_step(&mut self, lr: f32) -> Result<OptimStepStats> {
        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;

        // 1. Global L2 gradient norm squared across all LoRA A/B gradients
        let mut total_blocks = 0_usize;
        {
            let mut batch = dev.begin_batch()?;
            for p in self.layers.iter().flat_map(LayerLora::iter) {
                for (gbuf, count) in [
                    (&p.a_grad, p.rank * p.in_dim),
                    (&p.b_grad, p.out_dim * p.rank),
                ] {
                    let blocks = count.div_ceil(256).clamp(1, 64);
                    let dst = self
                        .scratch
                        .norm_partial
                        .slice(total_blocks * 4, blocks * 4)?;
                    ops.grad_norm_sq_f32(&mut batch, gbuf.view(), dst, count, blocks)?;
                    total_blocks += blocks;
                }
            }
            batch.commit_and_wait()?;
        }
        let partials = read_f32_host::<B>(&self.scratch.norm_partial, total_blocks)?;
        let norm_sq: f64 = partials.iter().map(|&v| f64::from(v)).sum();
        let grad_norm = norm_sq.sqrt() as f32;
        let grad_scale =
            if self.config.grad_clip_norm > 0.0 && grad_norm > self.config.grad_clip_norm {
                self.config.grad_clip_norm / grad_norm.max(1e-12)
            } else {
                1.0
            };

        // 2. Step AdamW (FP32 or 8-bit block-quantized) with LoRA+ B learning-rate multiplier
        self.step += 1;
        let step_i32 = i32::try_from(self.step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - self.config.beta1.powi(step_i32);
        let bc2 = 1.0 - self.config.beta2.powi(step_i32);
        let lr_b = lr * self.config.lora_plus_b_lr_ratio;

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
            let b_params = AdamWStepParams {
                count: (p.out_dim * p.rank) as u32,
                lr: lr_b,
                ..a_params
            };
            match &p.a_opt {
                AdamState::Fp32 { m, v } => ops.adamw_step_f32(
                    &mut batch,
                    p.a_f32.view(),
                    p.a_grad.view(),
                    m.view(),
                    v.view(),
                    p.a_bf16.view(),
                    &a_params,
                )?,
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => ops.adamw_step_q8_f32(
                    &mut batch,
                    p.a_f32.view(),
                    p.a_grad.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    p.a_bf16.view(),
                    &a_params,
                )?,
            }
            match &p.b_opt {
                AdamState::Fp32 { m, v } => ops.adamw_step_f32(
                    &mut batch,
                    p.b_f32.view(),
                    p.b_grad.view(),
                    m.view(),
                    v.view(),
                    p.b_bf16.view(),
                    &b_params,
                )?,
                AdamState::Q8 {
                    m_q8,
                    m_abs,
                    v_q8,
                    v_abs,
                } => ops.adamw_step_q8_f32(
                    &mut batch,
                    p.b_f32.view(),
                    p.b_grad.view(),
                    m_q8.view(),
                    m_abs.view(),
                    v_q8.view(),
                    v_abs.view(),
                    p.b_bf16.view(),
                    &b_params,
                )?,
            }
        }
        batch.commit_and_wait()?;

        Ok(OptimStepStats {
            step: self.step,
            lr,
            grad_norm,
            grad_scale,
        })
    }

    pub(crate) fn read_gpu_bytes(&self, buf: &B::Buffer, len_bytes: usize) -> Result<Vec<u8>> {
        if let Ok(slice) = buf.as_bytes() {
            return Ok(slice[..len_bytes].to_vec());
        }
        // Discrete CUDA fallback: copy via BF16 rows (2-byte aligned) into Placement::Host staging.
        let dev = self.model.dev.as_ref();
        let aligned_bf16 = len_bytes.div_ceil(2);
        let cols = aligned_bf16.min(4096);
        let rows = aligned_bf16.div_ceil(cols);
        let staging = dev.alloc_buffer(rows * cols * 2, Placement::Host)?;
        let mut batch = dev.begin_batch()?;
        if rows * cols == aligned_bf16 {
            self.model.ops.copy_rows_bf16(
                &mut batch,
                buf.view(),
                staging.view(),
                rows,
                cols,
                0,
                0,
            )?;
        } else {
            // Copy exact element count using 1 row of `aligned_bf16` (safe up to 2^31)
            self.model.ops.copy_rows_bf16(
                &mut batch,
                buf.view(),
                staging.view(),
                1,
                aligned_bf16,
                0,
                0,
            )?;
        }
        batch.commit_and_wait()?;
        Ok(staging.as_bytes()?[..len_bytes].to_vec())
    }

    pub(crate) fn read_f32_vec(&self, buf: &B::Buffer, count: usize) -> Result<Vec<f32>> {
        let bytes = self.read_gpu_bytes(buf, count * 4)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_parse_lora_target_presets_and_custom_lists() {
        assert_eq!(LoraTarget::parse_spec("all").unwrap().len(), 7);
        assert_eq!(
            LoraTarget::parse_spec("attn").unwrap(),
            LoraTarget::attention()
        );
        assert_eq!(LoraTarget::parse_spec("mlp").unwrap(), LoraTarget::mlp());
        assert_eq!(
            LoraTarget::parse_spec("q,v_proj,q_proj").unwrap(),
            vec![LoraTarget::QProj, LoraTarget::VProj]
        );
        assert!(LoraTarget::parse_spec("bogus").is_err());
    }
}

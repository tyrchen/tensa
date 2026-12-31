//! Learnable K-slot soft-prefix **Context Cartridge** recipe (`clade:RES-241`, Stage C).
//!
//! Compresses a long static context (documentation, API schema, persona, or knowledge corpus)
//! into `K` learnable prefix embedding slots $P \in \mathbb{R}^{K \times D}$ (typically `< 2 MiB`
//! on disk, e.g. `K = 32, D = 1536 -> 96 KiB` in BF16) while keeping the entire Causal LM
//! frozen (BF16 / Q8 / Q4).
//!
//! Backpropagates analytically through all `L` frozen transformer layers (`propagate_dh` all the
//! way to layer-0 input `dh[0..K, D] = \partial L / \partial P`) using `1.00 MiB` Apple CCE for
//! both supervised cross-entropy and exact full-vocabulary **Top-K Teacher-Student KL
//! distillation** without ever materializing `[S, V]` logits.
#![forbid(unsafe_code)]

mod backward;
mod io;
mod state;

use std::sync::Arc;

use half::bf16;
use state::CartridgeScratch;
pub use state::{CartridgeConfig, CartridgeExample, CartridgeStepStats, TopKTeacherTarget};
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutLossMode};

use crate::{
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::{RopeCache, SplitMix64},
    model::CausalLmModel,
};

/// Zero-PyTorch GPU trainer for K-slot soft-prefix Context Cartridges (`< 2 MiB` artifact).
pub struct CartridgeTrainer<B: Backend> {
    model: Arc<CausalLmModel<B>>,
    config: CartridgeConfig,
    /// FP32 master prefix slot embeddings `[K, D]`.
    prefix_f32: Vec<f32>,
    /// Synced BF16 GPU prefix slot embeddings `[K, D]`.
    prefix_bf16: B::Buffer,
    /// Accumulated FP32 gradients `[K, D]`.
    grad_acc: Vec<f64>,
    /// FP64 AdamW first/second moments `[K, D]`.
    adam_m: Vec<f64>,
    adam_v: Vec<f64>,
    rope: RopeCache<B>,
    scratch: CartridgeScratch<B>,
    cce_scratch: CceScratch<B>,
    step: u64,
}

impl<B: Backend> std::fmt::Debug for CartridgeTrainer<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CartridgeTrainer")
            .field("num_slots", &self.config.num_slots)
            .field("hidden_size", &self.model.config().hidden_size)
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CartridgeTrainer<B> {
    /// Initializes a new K-slot Context Cartridge trainer attached to frozen `model`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid config or GPU allocation errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn new(model: Arc<CausalLmModel<B>>, config: CartridgeConfig) -> Result<Self> {
        if config.num_slots == 0 || config.num_slots > 512 {
            return Err(LmTrainError::Config(format!(
                "num_slots must be in 1..=512, got {}",
                config.num_slots
            )));
        }
        let cfg = model.config();
        let d = cfg.hidden_size;
        let n = config.num_slots * d;
        let mut rng = SplitMix64::new(config.seed);
        let mut prefix_f32 = Vec::with_capacity(n);
        let mut prefix_bf16_host = Vec::with_capacity(n);
        for _ in 0..n {
            // Simple centered bounded init within ~[-sqrt(3)*std, +sqrt(3)*std]
            let v =
                ((rng.next_f64() * 2.0 - 1.0) * 1.732_050_8 * f64::from(config.init_std)) as f32;
            prefix_f32.push(v);
            prefix_bf16_host.push(bf16::from_f32(v));
        }

        let dev = model.dev.as_ref();
        let prefix_bf16 = dev.device_buffer_from_slice(&prefix_bf16_host)?;
        let rope = RopeCache::build(dev, cfg, 1024)?;
        let scratch = CartridgeScratch::allocate(dev, cfg, config.num_slots, 256)?;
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
            prefix_f32,
            prefix_bf16,
            grad_acc: vec![0.0_f64; n],
            adam_m: vec![0.0_f64; n],
            adam_v: vec![0.0_f64; n],
            rope,
            scratch,
            cce_scratch,
            step: 0,
        })
    }

    /// Total learnable cartridge parameters (`K * D`).
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.prefix_f32.len()
    }

    /// BF16 cartridge artifact size in bytes (`K * D * 2`).
    #[must_use]
    pub fn artifact_bytes(&self) -> usize {
        self.prefix_f32.len() * 2
    }

    /// Completed optimizer steps.
    #[must_use]
    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Current FP32 master prefix slot slice (`[K * D]`).
    #[must_use]
    pub fn prefix_weights(&self) -> &[f32] {
        &self.prefix_f32
    }

    /// Current accumulated FP64 prefix slot gradients (`[K * D]`).
    #[must_use]
    pub fn prefix_grads(&self) -> &[f64] {
        &self.grad_acc
    }

    /// Zeros accumulated prefix gradients.
    pub fn zero_grad(&mut self) {
        self.grad_acc.fill(0.0);
    }

    /// Replaces prefix weights (for testing / warm-start) and syncs GPU BF16 buffer.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on length mismatch or GPU upload error.
    pub fn set_prefix_weights(&mut self, values: &[f32]) -> Result<()> {
        if values.len() != self.prefix_f32.len() {
            return Err(LmTrainError::InvalidInput(format!(
                "prefix length {} != expected {}",
                values.len(),
                self.prefix_f32.len()
            )));
        }
        self.prefix_f32.copy_from_slice(values);
        let bf: Vec<bf16> = self.prefix_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        self.prefix_bf16 = self.model.dev.device_buffer_from_slice(&bf)?;
        Ok(())
    }

    /// Evaluates forward-only mean NLL of `ex` conditioned on the current K-slot cartridge prefix
    /// `[P; ex]`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn forward_nll(&mut self, ex: &CausalExample) -> Result<f64> {
        let k = self.config.num_slots;
        let s = ex.seq_len();
        if s == 0 {
            return Err(LmTrainError::InvalidInput(
                "example must be non-empty".to_owned(),
            ));
        }
        let total_s = k + s;
        let dev = self.model.dev.as_ref();
        let cfg = self.model.config();
        self.rope.ensure_capacity(dev, cfg, total_s)?;
        self.scratch.ensure_capacity(dev, cfg, k, total_s)?;

        let ids_i32: Vec<i32> = ex.input_ids.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..total_s as u32).collect();
        let mut full_targets = vec![CCE_IGNORE_INDEX; total_s];
        full_targets[k..].copy_from_slice(&ex.targets);
        let ones = vec![1.0_f32; total_s];

        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&full_targets)?;
        let wt_buf = dev.device_buffer_from_slice(&ones)?;

        let mut batch = dev.begin_batch()?;
        self.encode_prefixed_forward(&mut batch, ids_buf.view(), pos_buf.view(), k, s)?;
        let cce_p = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: cfg.hidden_size,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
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
            &cce_p,
        )?;
        batch.commit_and_wait()?;

        let lp_bytes = self.scratch.logprob_host.as_bytes()?;
        let lps: Vec<f32> = lp_bytes[..total_s * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let mut nll = 0.0_f64;
        let mut sup = 0_usize;
        for (&t, &lp) in full_targets.iter().zip(&lps) {
            if t != CCE_IGNORE_INDEX {
                nll -= f64::from(lp);
                sup += 1;
            }
        }
        Ok(nll / (sup.max(1) as f64))
    }

    /// Runs full forward + `1.00 MiB` Apple CCE cross-entropy + L-layer frozen-backbone backward
    /// penetrating all the way to `dh[0..K, D] = \partial L / \partial P`, accumulating exact
    /// gradients into `grad_acc`.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on validation or GPU errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn forward_backward_sft(
        &mut self,
        ex: &CausalExample,
        loss_weight: f32,
    ) -> Result<CartridgeStepStats> {
        let k = self.config.num_slots;
        let s = ex.seq_len();
        if s == 0 {
            return Err(LmTrainError::InvalidInput(
                "example must be non-empty".to_owned(),
            ));
        }
        let total_s = k + s;
        let dev = self.model.dev.as_ref();
        let cfg = self.model.config();
        let d = cfg.hidden_size;
        self.rope.ensure_capacity(dev, cfg, total_s)?;
        self.scratch.ensure_capacity(dev, cfg, k, total_s)?;

        let ids_i32: Vec<i32> = ex.input_ids.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..total_s as u32).collect();
        let mut full_targets = vec![CCE_IGNORE_INDEX; total_s];
        full_targets[k..].copy_from_slice(&ex.targets);
        let row_weights = vec![loss_weight; total_s];

        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let tgt_buf = dev.device_buffer_from_slice(&full_targets)?;
        let wt_buf = dev.device_buffer_from_slice(&row_weights)?;

        let mut batch = dev.begin_batch()?;
        self.encode_prefixed_forward(&mut batch, ids_buf.view(), pos_buf.view(), k, s)?;

        let cce_p = CceParams {
            seq_len: total_s,
            vocab: cfg.vocab_size,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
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
            &cce_p,
        )?;
        self.encode_backward_to_prefix(&mut batch, pos_buf.view(), k, total_s)?;
        batch.commit_and_wait()?;

        self.accumulate_prefix_grad_from_host()?;

        let lp_bytes = self.scratch.logprob_host.as_bytes()?;
        let lps: Vec<f32> = lp_bytes[..total_s * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        let mut nll = 0.0_f64;
        let mut sup = 0_usize;
        for (&t, &lp) in full_targets.iter().zip(&lps) {
            if t != CCE_IGNORE_INDEX {
                nll -= f64::from(lp);
                sup += 1;
            }
        }
        Ok(CartridgeStepStats {
            mean_loss: nll / (sup.max(1) as f64),
            supervised_tokens: sup,
        })
    }

    /// Runs exact full-vocabulary **Top-K Teacher-Student KL distillation** (`1.00 MiB` Apple CCE,
    /// zero `[S, V]` logit materialization) accumulating exact $\partial D_{\text{KL}} / \partial
    /// P$ into `grad_acc`.
    ///
    /// Uses the exact identity: for normalized teacher probabilities $\sum_j q_j = 1$ over top-K
    /// tokens $v_j$, summing `chunked_ce_bwd_bf16(target=v_j, weight=q_j * scale)` across `j =
    /// 0..K_top` yields $\text{scale} \cdot (p_\theta - \sum_j q_j e_{v_j}) = \text{scale} \cdot
    /// \partial D_{\text{KL}}(q \| p_\theta) / \partial z$!
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on invalid top-K targets or GPU errors.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn forward_backward_topk_kl(
        &mut self,
        ex: &CausalExample,
        topk_targets: &[TopKTeacherTarget],
        loss_scale: f32,
    ) -> Result<CartridgeStepStats> {
        if topk_targets.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "topk_targets must not be empty".to_owned(),
            ));
        }
        let k = self.config.num_slots;
        let s = ex.seq_len();
        let total_s = k + s;
        let max_k = topk_targets
            .iter()
            .map(|t| t.token_ids.len())
            .max()
            .unwrap_or(0);
        if max_k == 0 {
            return Err(LmTrainError::InvalidInput(
                "topk_targets must have at least 1 token per target".to_owned(),
            ));
        }
        for t in topk_targets {
            if t.position >= s || t.token_ids.len() != t.probs.len() {
                return Err(LmTrainError::InvalidInput(
                    "invalid TopKTeacherTarget position or token_ids/probs length mismatch"
                        .to_owned(),
                ));
            }
        }

        let dev = self.model.dev.as_ref();
        let cfg = self.model.config();
        let d = cfg.hidden_size;
        self.rope.ensure_capacity(dev, cfg, total_s)?;
        self.scratch.ensure_capacity(dev, cfg, k, total_s)?;

        let ids_i32: Vec<i32> = ex.input_ids.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..total_s as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;

        // 1. Run prefixed forward ONCE
        let mut batch = dev.begin_batch()?;
        self.encode_prefixed_forward(&mut batch, ids_buf.view(), pos_buf.view(), k, s)?;
        // Zero `d_final_acc` to accumulate exact top-K KL gradients across rank j = 0..max_k
        self.model.ops.zero_u32(
            &mut batch,
            self.scratch.d_final_acc.view(),
            (total_s * d).div_ceil(2),
        )?;
        batch.barrier()?;
        batch.commit_and_wait()?;

        // 2. Accumulate exact KL gradient over j = 0..max_k via 1.00 MiB Apple CCE
        let mut kl_sum = 0.0_f64;
        for j in 0..max_k {
            let mut tgt_j = vec![CCE_IGNORE_INDEX; total_s];
            let mut wt_j = vec![0.0_f32; total_s];
            let mut has_any = false;
            for t in topk_targets {
                if j < t.token_ids.len() && t.probs[j] > 0.0 {
                    tgt_j[k + t.position] = t.token_ids[j];
                    wt_j[k + t.position] = t.probs[j] * loss_scale;
                    has_any = true;
                }
            }
            if !has_any {
                continue;
            }
            let tgt_buf = dev.device_buffer_from_slice(&tgt_j)?;
            let wt_buf = dev.device_buffer_from_slice(&wt_j)?;
            let cce_p = CceParams {
                seq_len: total_s,
                vocab: cfg.vocab_size,
                hidden_dim: d,
                mode: ReadoutLossMode::CrossEntropy,
                softcap: 0.0,
                temperature: 1.0,
            };
            let mut b = dev.begin_batch()?;
            self.model.ops.chunked_ce_bwd_bf16(
                &mut b,
                &self.scratch.final_hidden,
                self.model.lm_head_weight(),
                &tgt_buf,
                &wt_buf,
                &self.scratch.d_final,
                None,
                &self.scratch.loss_host,
                &self.scratch.logprob_host,
                &self.cce_scratch,
                &cce_p,
            )?;
            self.model.ops.add_scaled_bf16(
                &mut b,
                self.scratch.d_final_acc.view(),
                self.scratch.d_final.view(),
                self.scratch.d_final_acc.view(),
                1.0,
                total_s * d,
            )?;
            b.barrier()?;
            b.commit_and_wait()?;

            let lp_bytes = self.scratch.logprob_host.as_bytes()?;
            let lps: Vec<f32> = lp_bytes[..total_s * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            for t in topk_targets {
                if j < t.token_ids.len() && t.probs[j] > 0.0 {
                    let q = f64::from(t.probs[j]);
                    let log_p = f64::from(lps[k + t.position]);
                    kl_sum += q * (q.ln() - log_p);
                }
            }
        }

        // 3. Copy accumulated `d_final_acc` -> `d_final` and run ONE L-layer backward to `dh[0..K]`
        let mut bwd_batch = dev.begin_batch()?;
        self.model.ops.copy_rows_bf16(
            &mut bwd_batch,
            self.scratch.d_final_acc.view(),
            self.scratch.d_final.view(),
            total_s,
            d,
            0,
            0,
        )?;
        bwd_batch.barrier()?;
        self.encode_backward_to_prefix(&mut bwd_batch, pos_buf.view(), k, total_s)?;
        bwd_batch.commit_and_wait()?;

        self.accumulate_prefix_grad_from_host()?;

        Ok(CartridgeStepStats {
            mean_loss: kl_sum / (topk_targets.len().max(1) as f64),
            supervised_tokens: topk_targets.len(),
        })
    }

    /// Runs global L2 gradient clipping + decoupled AdamW on the K prefix slots and syncs GPU BF16
    /// buffer, returning `(step, pre_clip_grad_norm)`.
    ///
    /// # Errors
    ///
    /// Propagates GPU upload errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn optim_step(&mut self, lr: f32) -> Result<(u64, f32)> {
        let norm_sq: f64 = self.grad_acc.iter().map(|&g| g * g).sum();
        let grad_norm = norm_sq.sqrt();
        let clip = f64::from(self.config.grad_clip_norm);
        let scale = if clip > 0.0 && grad_norm > clip {
            clip / grad_norm.max(1e-12)
        } else {
            1.0
        };

        self.step += 1;
        let t = i32::try_from(self.step).unwrap_or(i32::MAX);
        let bc1 = 1.0 - 0.9_f64.powi(t);
        let bc2 = 1.0 - 0.999_f64.powi(t);
        let lr64 = f64::from(lr);
        let wd64 = f64::from(self.config.weight_decay);

        let mut bf_host = Vec::with_capacity(self.prefix_f32.len());
        for (((p, g), m), v) in self
            .prefix_f32
            .iter_mut()
            .zip(self.grad_acc.iter_mut())
            .zip(self.adam_m.iter_mut())
            .zip(self.adam_v.iter_mut())
        {
            let gs = *g * scale;
            *m = 0.9 * *m + 0.1 * gs;
            *v = 0.999 * *v + 0.001 * gs * gs;
            let m_hat = *m / bc1;
            let v_hat = *v / bc2;
            let mut pf = f64::from(*p);
            pf -= lr64 * (m_hat / (v_hat.sqrt() + 1e-8) + wd64 * pf);
            *p = pf as f32;
            *g = 0.0;
            bf_host.push(bf16::from_f32(*p));
        }
        self.prefix_bf16 = self.model.dev.device_buffer_from_slice(&bf_host)?;
        Ok((self.step, grad_norm as f32))
    }
}

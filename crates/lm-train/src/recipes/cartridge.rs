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

use std::{collections::BTreeMap, path::Path, sync::Arc};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutLossMode, SdpaBwdParams, SdpaFwdParams,
    SdpaMaskMode,
};

use crate::{
    checkpoint::write_atomic_dir,
    config::CausalLmConfig,
    data::CausalExample,
    error::{LmTrainError, Result},
    lora::{RopeCache, SplitMix64},
    model::CausalLmModel,
};

/// Hyperparameters for [`CartridgeTrainer`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CartridgeConfig {
    /// Number of learnable soft-prefix embedding slots `K` (`1..=512`; e.g., `32` or `64`).
    pub num_slots: usize,
    /// Decoupled AdamW weight decay applied to prefix slots.
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub grad_clip_norm: f32,
    /// Standard deviation for initial prefix slot sampling.
    pub init_std: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Apple CCE sequence chunk size (default `128`).
    pub cce_chunk_s: usize,
    /// Apple CCE vocabulary tile width (default `4096`; `1.00 MiB` scratch).
    pub cce_chunk_v: usize,
}

impl Default for CartridgeConfig {
    fn default() -> Self {
        Self {
            num_slots: 32,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            init_std: 0.02,
            seed: 42,
            cce_chunk_s: 128,
            cce_chunk_v: 4096,
        }
    }
}

/// Sparse top-K teacher probability target at one sequence position for exact KL distillation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TopKTeacherTarget {
    /// Position index `0..ex.seq_len()` inside the student example.
    pub position: usize,
    /// Teacher top-K vocabulary token IDs.
    pub token_ids: Vec<u32>,
    /// Teacher probabilities summing to `1.0` over `token_ids`.
    pub probs: Vec<f32>,
}

/// Training example for [`CartridgeTrainer`] (supervised QA pair or top-K KL distillation target).
#[derive(Debug, Clone)]
pub struct CartridgeExample {
    /// Student `(input_ids, targets)` without the long context prepended.
    pub student: CausalExample,
    /// Optional sparse top-K teacher targets extracted from the frozen teacher with long context.
    pub topk_targets: Vec<TopKTeacherTarget>,
}

/// Diagnostics returned by a [`CartridgeTrainer`] forward/backward pass.
#[derive(Debug, Clone, Copy)]
pub struct CartridgeStepStats {
    /// Mean supervised NLL or Top-K KL divergence (nats/token).
    pub mean_loss: f64,
    /// Number of supervised positions.
    pub supervised_tokens: usize,
}

struct CartridgeScratch<B: Backend> {
    max_seq: usize,
    layer_inputs: Vec<B::Buffer>,
    pre_final_hidden: B::Buffer,
    final_hidden: B::Buffer,
    x_norm: B::Buffer,
    q_raw: B::Buffer,
    q_normed: B::Buffer,
    q_rot: B::Buffer,
    k_raw: B::Buffer,
    k_normed: B::Buffer,
    k_rot: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    lse: B::Buffer,
    sdpa_delta: B::Buffer,
    o_out: B::Buffer,
    h_mid: B::Buffer,
    mlp_norm: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    mlp_act: B::Buffer,
    down_out: B::Buffer,
    dh: B::Buffer,
    d_final: B::Buffer,
    d_final_acc: B::Buffer,
    d_mlp_act: B::Buffer,
    d_gate: B::Buffer,
    d_up: B::Buffer,
    d_mlp_norm: B::Buffer,
    d_attn_out: B::Buffer,
    d_qr: B::Buffer,
    d_kr_f32: B::Buffer,
    d_v_f32: B::Buffer,
    d_kr_bf16: B::Buffer,
    d_v_bf16: B::Buffer,
    d_qn: B::Buffer,
    d_kn: B::Buffer,
    d_q: B::Buffer,
    d_k: B::Buffer,
    d_x_norm: B::Buffer,
    loss_host: B::Buffer,
    logprob_host: B::Buffer,
    prefix_grad_host: B::Buffer,
}

impl<B: Backend> CartridgeScratch<B> {
    fn allocate(dev: &B, cfg: &CausalLmConfig, slots: usize, max_seq: usize) -> Result<Self> {
        let s = max_seq.max(slots + 16);
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let mut layer_inputs = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            layer_inputs.push(dev.alloc_buffer(s * d * 2, Placement::Device)?);
        }
        Ok(Self {
            max_seq: s,
            layer_inputs,
            pre_final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            v: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            lse: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            sdpa_delta: dev.alloc_buffer(s * cfg.num_attention_heads * 4, Placement::Device)?,
            o_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            dh: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_final: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_final_acc: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_mlp_act: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_gate: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_up: dev.alloc_buffer(s * inter * 2, Placement::Device)?,
            d_mlp_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            d_attn_out: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_qr: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kr_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_v_f32: dev.alloc_buffer(s * kv_dim * 4, Placement::Device)?,
            d_kr_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_v_bf16: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_qn: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_kn: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_q: dev.alloc_buffer(s * q_dim * 2, Placement::Device)?,
            d_k: dev.alloc_buffer(s * kv_dim * 2, Placement::Device)?,
            d_x_norm: dev.alloc_buffer(s * d * 2, Placement::Device)?,
            loss_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            logprob_host: dev.alloc_buffer(s * 4, Placement::Host)?,
            prefix_grad_host: dev.alloc_buffer(slots * d * 2, Placement::Host)?,
        })
    }

    fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        slots: usize,
        needed: usize,
    ) -> Result<()> {
        if needed > self.max_seq {
            let next = needed.next_power_of_two().max(slots + 64);
            *self = Self::allocate(dev, cfg, slots, next)?;
        }
        Ok(())
    }
}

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
        let cce_scratch = CceScratch::allocate(dev, config.cce_chunk_s, config.cce_chunk_v)?;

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

    /// Atomically exports the trained Context Cartridge (`cartridge.safetensors` +
    /// `cartridge_config.json`) with BLAKE3 integrity verification (`< 2 MiB` typical).
    ///
    /// # Errors
    ///
    /// Propagates serialization or filesystem errors.
    pub fn export(&self, out_dir: &Path, context_digest: &str) -> Result<()> {
        let d = self.model.config().hidden_size;
        let mut bf_bytes = Vec::with_capacity(self.prefix_f32.len() * 2);
        for &v in &self.prefix_f32 {
            bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        views.insert(
            "prefix_embeddings".to_owned(),
            TensorView::new(StDtype::BF16, vec![self.config.num_slots, d], &bf_bytes).map_err(
                |e| LmTrainError::Weight {
                    name: "prefix_embeddings".to_owned(),
                    reason: e.to_string(),
                },
            )?,
        );
        let st_bytes = safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
            name: "cartridge.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        let meta = serde_json::json!({
            "schema": "tensa.context_cartridge/1",
            "modelType": self.model.config().model_type,
            "numSlots": self.config.num_slots,
            "hiddenSize": d,
            "step": self.step,
            "contextSha256": context_digest,
            "artifactBytes": st_bytes.len(),
            "weightsBlake3": blake3_hex,
        });
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        write_atomic_dir(
            out_dir,
            &[
                ("cartridge.safetensors", &st_bytes),
                ("cartridge_config.json", &meta_bytes),
            ],
        )
    }

    /// Loads previously exported cartridge prefix weights into this trainer, verifying BLAKE3.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing files, checksum mismatch, or shape mismatch.
    #[allow(clippy::disallowed_methods)]
    pub fn load_cartridge(&mut self, dir: &Path) -> Result<()> {
        let meta_text = std::fs::read_to_string(dir.join("cartridge_config.json"))?;
        let meta: serde_json::Value = serde_json::from_str(&meta_text)?;
        let st_bytes = std::fs::read(dir.join("cartridge.safetensors"))?;
        if let Some(expected) = meta.get("weightsBlake3").and_then(|v| v.as_str()) {
            let actual = blake3::hash(&st_bytes).to_hex().to_string();
            if actual != expected {
                return Err(LmTrainError::Weight {
                    name: "cartridge.safetensors".to_owned(),
                    reason: format!("BLAKE3 checksum mismatch: expected {expected}, got {actual}"),
                });
            }
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "cartridge.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let t = st
            .tensor("prefix_embeddings")
            .map_err(|e| LmTrainError::Weight {
                name: "prefix_embeddings".to_owned(),
                reason: e.to_string(),
            })?;
        if t.dtype() != StDtype::BF16
            || t.shape() != [self.config.num_slots, self.model.config().hidden_size]
        {
            return Err(LmTrainError::Weight {
                name: "prefix_embeddings".to_owned(),
                reason: format!("unexpected cartridge shape {:?}", t.shape()),
            });
        }
        let vals: Vec<f32> = t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        self.set_prefix_weights(&vals)
    }

    // -----------------------------------------------------------------------
    // Internal prefixed forward & L-layer backward encoders
    // -----------------------------------------------------------------------

    fn accumulate_prefix_grad_from_host(&mut self) -> Result<()> {
        let n = self.prefix_f32.len();
        let bytes = self.scratch.prefix_grad_host.as_bytes()?;
        for (dst, &pair) in self
            .grad_acc
            .iter_mut()
            .zip(bytes[..n * 2].as_chunks::<2>().0)
        {
            *dst += f64::from(bf16::from_le_bytes(pair).to_f32());
        }
        Ok(())
    }

    fn encode_prefixed_forward(
        &self,
        batch: &mut B::Batch,
        ids_i32: B::View<'_>,
        pos_ids: B::View<'_>,
        k: usize,
        s: usize,
    ) -> Result<()> {
        let cfg = self.model.config();
        let ops = &self.model.ops;
        let d = cfg.hidden_size;
        let total_s = k + s;

        // 1. Place learnable prefix slots at rows [0..k] and token embeddings at rows [k..k+s]
        ops.copy_rows_bf16(
            batch,
            self.prefix_bf16.view(),
            self.scratch.layer_inputs[0].view(),
            k,
            d,
            0,
            0,
        )?;
        ops.embed_lookup_bf16(
            batch,
            ids_i32,
            self.model.embed_tokens.view(),
            self.scratch.layer_inputs[0].slice(k * d * 2, s * d * 2)?,
            s,
            d,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;

        // 2. Layers 0..L
        let num_layers = cfg.num_hidden_layers;
        for l in 0..num_layers {
            let h_in = self.scratch.layer_inputs[l].view();
            let h_out = if l + 1 < num_layers {
                self.scratch.layer_inputs[l + 1].view()
            } else {
                self.scratch.pre_final_hidden.view()
            };
            self.encode_layer_fwd(batch, l, h_in, Some(h_out), B::reborrow(pos_ids), total_s)?;
        }

        // 3. Final RMSNorm
        ops.rmsnorm_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.final_hidden.view(),
            total_s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
    fn encode_layer_fwd(
        &self,
        batch: &mut B::Batch,
        l: usize,
        h_in: B::View<'_>,
        h_out: Option<B::View<'_>>,
        pos_ids: B::View<'_>,
        s: usize,
    ) -> Result<()> {
        let cfg = self.model.config();
        let ops = &self.model.ops;
        let layer = &self.model.layers[l];
        let ts = &self.scratch;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let is_cuda = self.model.is_cuda;
        let dummy = self.model.dummy_bias.view();

        ops.rmsnorm_bf16(
            batch,
            B::reborrow(h_in),
            layer.input_layernorm.view(),
            ts.x_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;

        layer.q_proj.forward(
            ops,
            batch,
            ts.x_norm.view(),
            layer.q_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            ts.q_raw.view(),
            s,
            q_dim,
            d,
            is_cuda,
        )?;
        layer.k_proj.forward(
            ops,
            batch,
            ts.x_norm.view(),
            layer.k_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            ts.k_raw.view(),
            s,
            kv_dim,
            d,
            is_cuda,
        )?;
        layer.v_proj.forward(
            ops,
            batch,
            ts.x_norm.view(),
            layer.v_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            ts.v.view(),
            s,
            kv_dim,
            d,
            is_cuda,
        )?;
        batch.barrier()?;

        let q_for_rope = if let Some(ref qn) = layer.q_norm {
            ops.rmsnorm_bf16(
                batch,
                ts.q_raw.view(),
                qn.view(),
                ts.q_normed.view(),
                s * cfg.num_attention_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )?;
            ts.q_normed.view()
        } else {
            ts.q_raw.view()
        };
        let k_for_rope = if let Some(ref kn) = layer.k_norm {
            ops.rmsnorm_bf16(
                batch,
                ts.k_raw.view(),
                kn.view(),
                ts.k_normed.view(),
                s * cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
            )?;
            ts.k_normed.view()
        } else {
            ts.k_raw.view()
        };
        if layer.q_norm.is_some() || layer.k_norm.is_some() {
            batch.barrier()?;
        }

        ops.rope_fwd_bf16(
            batch,
            q_for_rope,
            B::reborrow(pos_ids),
            self.rope.cos.view(),
            self.rope.sin.view(),
            ts.q_rot.view(),
            s,
            cfg.num_attention_heads,
            cfg.head_dim,
        )?;
        ops.rope_fwd_bf16(
            batch,
            k_for_rope,
            pos_ids,
            self.rope.cos.view(),
            self.rope.sin.view(),
            ts.k_rot.view(),
            s,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )?;
        batch.barrier()?;

        let sdpa_p = SdpaFwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: cfg.num_attention_heads as u32,
            kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            q_pos_offset: 0,
            scale: cfg.attn_scale(),
            _pad: 0,
        };
        ops.sdpa_fwd_causal_bf16(
            batch,
            ts.q_rot.view(),
            ts.k_rot.view(),
            ts.v.view(),
            ts.attn_out.view(),
            ts.lse.view(),
            &sdpa_p,
        )?;
        batch.barrier()?;

        layer.o_proj.forward(
            ops,
            batch,
            ts.attn_out.view(),
            None,
            B::reborrow(dummy),
            ts.o_out.view(),
            s,
            d,
            q_dim,
            is_cuda,
        )?;
        batch.barrier()?;
        let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
            ops.rmsnorm_bf16(
                batch,
                ts.o_out.view(),
                post_attn.view(),
                ts.mlp_norm.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            ts.mlp_norm.view()
        } else {
            ts.o_out.view()
        };
        ops.add_scaled_bf16(batch, h_in, o_post, ts.h_mid.view(), 1.0, s * d)?;
        batch.barrier()?;

        ops.rmsnorm_bf16(
            batch,
            ts.h_mid.view(),
            layer.post_attention_layernorm.view(),
            ts.mlp_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;

        layer.gate_proj.forward(
            ops,
            batch,
            ts.mlp_norm.view(),
            None,
            B::reborrow(dummy),
            ts.gate.view(),
            s,
            inter,
            d,
            is_cuda,
        )?;
        layer.up_proj.forward(
            ops,
            batch,
            ts.mlp_norm.view(),
            None,
            B::reborrow(dummy),
            ts.up.view(),
            s,
            inter,
            d,
            is_cuda,
        )?;
        batch.barrier()?;
        if cfg.use_geglu() {
            ops.geglu_bf16(
                batch,
                ts.gate.view(),
                ts.up.view(),
                ts.mlp_act.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bf16(
                batch,
                ts.gate.view(),
                ts.up.view(),
                ts.mlp_act.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;

        if h_out.is_some() || layer.post_feedforward_layernorm.is_some() {
            layer.down_proj.forward(
                ops,
                batch,
                ts.mlp_act.view(),
                None,
                dummy,
                ts.down_out.view(),
                s,
                d,
                inter,
                is_cuda,
            )?;
            batch.barrier()?;
            if let Some(out) = h_out {
                let down_post = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                    ops.rmsnorm_bf16(
                        batch,
                        ts.down_out.view(),
                        post_ffn.view(),
                        ts.d_mlp_norm.view(),
                        s,
                        d,
                        cfg.rms_norm_eps,
                    )?;
                    batch.barrier()?;
                    ts.d_mlp_norm.view()
                } else {
                    ts.down_out.view()
                };
                ops.add_scaled_bf16(batch, ts.h_mid.view(), down_post, out, 1.0, s * d)?;
                batch.barrier()?;
            }
        }
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
    fn encode_backward_to_prefix(
        &self,
        batch: &mut B::Batch,
        pos_ids: B::View<'_>,
        k: usize,
        total_s: usize,
    ) -> Result<()> {
        let cfg = self.model.config();
        let ops = &self.model.ops;
        let ts = &self.scratch;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;

        // Final RMSNorm backward -> `dh[total_s, D]`
        ops.rmsnorm_bwd_bf16(
            batch,
            ts.pre_final_hidden.view(),
            self.model.final_norm.view(),
            ts.d_final.view(),
            ts.dh.view(),
            total_s,
            d,
            true,
            cfg.rms_norm_eps,
            0.0,
        )?;
        batch.barrier()?;

        // Reverse sweep through ALL layers `L-1 ..= 0`, propagating `dh` all the way to layer-0
        // input!
        for l in (0..cfg.num_hidden_layers).rev() {
            let layer = &self.model.layers[l];
            self.encode_layer_fwd(
                batch,
                l,
                ts.layer_inputs[l].view(),
                None,
                B::reborrow(pos_ids),
                total_s,
            )?;

            let dy_down = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                ops.rmsnorm_bwd_bf16(
                    batch,
                    ts.down_out.view(),
                    post_ffn.view(),
                    ts.dh.view(),
                    ts.d_mlp_norm.view(),
                    total_s,
                    d,
                    true,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                batch.barrier()?;
                ts.d_mlp_norm.view()
            } else {
                ts.dh.view()
            };
            layer.down_proj.backward_dx(
                ops,
                batch,
                dy_down,
                ts.d_mlp_act.view(),
                total_s,
                d,
                inter,
                0.0,
            )?;
            batch.barrier()?;
            if cfg.use_geglu() {
                ops.geglu_bwd_bf16(
                    batch,
                    ts.gate.view(),
                    ts.up.view(),
                    ts.d_mlp_act.view(),
                    ts.d_gate.view(),
                    ts.d_up.view(),
                    total_s * inter,
                )?;
            } else {
                ops.swiglu_bwd_bf16(
                    batch,
                    ts.gate.view(),
                    ts.up.view(),
                    ts.d_mlp_act.view(),
                    ts.d_gate.view(),
                    ts.d_up.view(),
                    total_s * inter,
                )?;
            }
            batch.barrier()?;
            layer.gate_proj.backward_dx(
                ops,
                batch,
                ts.d_gate.view(),
                ts.d_mlp_norm.view(),
                total_s,
                inter,
                d,
                0.0,
            )?;
            batch.barrier()?;
            layer.up_proj.backward_dx(
                ops,
                batch,
                ts.d_up.view(),
                ts.d_mlp_norm.view(),
                total_s,
                inter,
                d,
                1.0,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.h_mid.view(),
                layer.post_attention_layernorm.view(),
                ts.d_mlp_norm.view(),
                ts.dh.view(),
                total_s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
            batch.barrier()?;

            let dy_o = if let Some(ref post_attn) = layer.post_attention_subnorm {
                ops.rmsnorm_bwd_bf16(
                    batch,
                    ts.o_out.view(),
                    post_attn.view(),
                    ts.dh.view(),
                    ts.d_mlp_norm.view(),
                    total_s,
                    d,
                    true,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                batch.barrier()?;
                ts.d_mlp_norm.view()
            } else {
                ts.dh.view()
            };
            layer.o_proj.backward_dx(
                ops,
                batch,
                dy_o,
                ts.d_attn_out.view(),
                total_s,
                d,
                q_dim,
                0.0,
            )?;
            batch.barrier()?;

            let sdpa_bwd_p = SdpaBwdParams {
                q_len: total_s as u32,
                kv_len: total_s as u32,
                n_heads: cfg.num_attention_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                mask_mode: SdpaMaskMode::Causal as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale: cfg.attn_scale(),
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            ops.sdpa_bwd_dq_lse_bf16(
                batch,
                ts.q_rot.view(),
                ts.k_rot.view(),
                ts.v.view(),
                ts.attn_out.view(),
                ts.d_attn_out.view(),
                ts.d_qr.view(),
                ts.lse.view(),
                ts.sdpa_delta.view(),
                &sdpa_bwd_p,
            )?;
            batch.barrier()?;
            ops.sdpa_bwd_dkv_bf16(
                batch,
                ts.q_rot.view(),
                ts.k_rot.view(),
                ts.v.view(),
                ts.d_attn_out.view(),
                ts.lse.view(),
                ts.sdpa_delta.view(),
                ts.d_kr_f32.view(),
                ts.d_v_f32.view(),
                &sdpa_bwd_p,
            )?;
            batch.barrier()?;
            ops.f32_to_bf16(
                batch,
                ts.d_kr_f32.view(),
                ts.d_kr_bf16.view(),
                total_s * kv_dim,
            )?;
            ops.f32_to_bf16(
                batch,
                ts.d_v_f32.view(),
                ts.d_v_bf16.view(),
                total_s * kv_dim,
            )?;
            batch.barrier()?;

            ops.rope_bwd_bf16(
                batch,
                ts.d_qr.view(),
                B::reborrow(pos_ids),
                self.rope.cos.view(),
                self.rope.sin.view(),
                ts.d_qn.view(),
                total_s,
                cfg.num_attention_heads,
                cfg.head_dim,
            )?;
            ops.rope_bwd_bf16(
                batch,
                ts.d_kr_bf16.view(),
                B::reborrow(pos_ids),
                self.rope.cos.view(),
                self.rope.sin.view(),
                ts.d_kn.view(),
                total_s,
                cfg.num_key_value_heads,
                cfg.head_dim,
            )?;
            batch.barrier()?;

            let d_q_view = if let Some(ref qn) = layer.q_norm {
                ops.rmsnorm_bwd_bf16(
                    batch,
                    ts.q_raw.view(),
                    qn.view(),
                    ts.d_qn.view(),
                    ts.d_q.view(),
                    total_s * cfg.num_attention_heads,
                    cfg.head_dim,
                    true,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                ts.d_q.view()
            } else {
                ts.d_qn.view()
            };
            let d_k_view = if let Some(ref kn) = layer.k_norm {
                ops.rmsnorm_bwd_bf16(
                    batch,
                    ts.k_raw.view(),
                    kn.view(),
                    ts.d_kn.view(),
                    ts.d_k.view(),
                    total_s * cfg.num_key_value_heads,
                    cfg.head_dim,
                    true,
                    cfg.rms_norm_eps,
                    0.0,
                )?;
                ts.d_k.view()
            } else {
                ts.d_kn.view()
            };
            if layer.q_norm.is_some() || layer.k_norm.is_some() {
                batch.barrier()?;
            }

            layer.q_proj.backward_dx(
                ops,
                batch,
                d_q_view,
                ts.d_x_norm.view(),
                total_s,
                q_dim,
                d,
                0.0,
            )?;
            batch.barrier()?;
            layer.k_proj.backward_dx(
                ops,
                batch,
                d_k_view,
                ts.d_x_norm.view(),
                total_s,
                kv_dim,
                d,
                1.0,
            )?;
            batch.barrier()?;
            layer.v_proj.backward_dx(
                ops,
                batch,
                ts.d_v_bf16.view(),
                ts.d_x_norm.view(),
                total_s,
                kv_dim,
                d,
                1.0,
            )?;
            batch.barrier()?;
            ops.rmsnorm_bwd_bf16(
                batch,
                ts.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                ts.d_x_norm.view(),
                ts.dh.view(),
                total_s,
                d,
                true,
                cfg.rms_norm_eps,
                1.0,
            )?;
            batch.barrier()?;
        }

        // Copy layer-0 prefix input gradient `dh[0..k, D]` to host buffer
        ops.copy_rows_bf16(batch, ts.dh.view(), ts.prefix_grad_host.view(), k, d, 0, 0)?;
        Ok(())
    }
}

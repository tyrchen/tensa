//! Zero-PyTorch LM-Head LoRA fine-tuning for Cohere Transcribe 2.0 ASR domain-term adaptation.
//!
//! Runs the frozen 24-layer FastConformer Encoder + 4-layer GQA Decoder once per audio-transcript
//! pair in teacher-forcing mode to cache decoder final-norm hidden states `h_t` and base logits
//! `z_base_t`, then trains a compact low-rank adapter `(A [r, D], B [V, r])` (~544 KiB at `r=16`)
//! optimizing:
//!
//! ```text
//! L(theta) = CE(y_t, z_base_t + s * B A h_t) + kl_coef * KL(softmax(z_base_t) || softmax(z_t))
//! ```
//!
//! The KL-to-base anchor prevents catastrophic forgetting on general speech while sharpening
//! domain-specific vocabulary, acronyms, and proper nouns. At serving time, `s * B @ A` is fused
//! directly into the GPU `lm_head` matrix with 0.00 ms runtime overhead.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    io::Write as _,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};

use crate::engine::EngineError;

const MAX_ADAPTER_BYTES: u64 = 256 * 1024 * 1024;
const ADAPTER_FILENAME: &str = "asr_lora.safetensors";

/// Hyperparameters for Cohere Transcribe 2.0 LM-Head LoRA adaptation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrLoraConfig {
    /// LoRA bottleneck rank `r` (`1..=512`).
    pub rank: usize,
    /// LoRA scaling `alpha` (effective scale is `alpha / rank`).
    pub alpha: f32,
    /// Peak AdamW learning rate.
    pub lr: f32,
    /// Decoupled AdamW weight decay.
    pub weight_decay: f32,
    /// KL-to-base regularization weight (`0.0` disables KL anchoring; `0.1` recommended).
    pub kl_coef: f32,
    /// Number of training epochs over the cached teacher-forcing dataset.
    pub epochs: usize,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables clipping).
    pub max_grad_norm: f32,
    /// Deterministic PRNG seed for Kaiming-uniform `A` initialization.
    pub seed: u64,
}

impl Default for AsrLoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            lr: 3e-3,
            weight_decay: 1e-2,
            kl_coef: 0.1,
            epochs: 30,
            max_grad_norm: 1.0,
            seed: 42,
        }
    }
}

impl AsrLoraConfig {
    /// Validates all configuration bounds.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] when any hyperparameter is invalid.
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.rank == 0 || self.rank > 512 {
            return Err(EngineError::Config(format!(
                "ASR LoRA rank must be in 1..=512, got {}",
                self.rank
            )));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(EngineError::Config(format!(
                "ASR LoRA alpha must be finite and > 0, got {}",
                self.alpha
            )));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(EngineError::Config(format!(
                "ASR LoRA lr must be finite and > 0, got {}",
                self.lr
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(EngineError::Config(format!(
                "ASR LoRA weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if !self.kl_coef.is_finite() || self.kl_coef < 0.0 {
            return Err(EngineError::Config(format!(
                "ASR LoRA kl_coef must be finite and >= 0, got {}",
                self.kl_coef
            )));
        }
        if self.epochs == 0 {
            return Err(EngineError::Config(
                "ASR LoRA epochs must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }

    /// Effective LoRA scale `alpha / rank`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }
}

/// Cached teacher-forcing decoder states for one audio-transcript training utterance.
#[derive(Debug, Clone)]
pub struct AsrTrainingSample {
    /// Supervised decoder final-norm hidden states `[num_tokens, hidden_size]`.
    pub hidden_states: Vec<f32>,
    /// Frozen base `lm_head` logits `[num_tokens, vocab_size]`.
    pub base_logits: Vec<f32>,
    /// Target next-token IDs `[num_tokens]` (including terminating EOS).
    pub target_ids: Vec<u32>,
    /// Decoder hidden dimension `D`.
    pub hidden_size: usize,
    /// Decoder vocabulary size `V`.
    pub vocab_size: usize,
}

impl AsrTrainingSample {
    /// Number of supervised next-token positions in this sample.
    #[must_use]
    pub const fn num_tokens(&self) -> usize {
        self.target_ids.len()
    }

    /// Validates tensor shapes and token ranges.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] on shape or token range mismatch.
    pub fn validate(&self, hidden_size: usize, vocab_size: usize) -> Result<(), EngineError> {
        let n = self.target_ids.len();
        if n == 0 {
            return Err(EngineError::Config(
                "ASR training sample has 0 supervised tokens".to_owned(),
            ));
        }
        if self.hidden_size != hidden_size || self.vocab_size != vocab_size {
            return Err(EngineError::Config(format!(
                "sample dims ({}, {}) do not match trainer dims ({hidden_size}, {vocab_size})",
                self.hidden_size, self.vocab_size
            )));
        }
        if self.hidden_states.len() != n * hidden_size {
            return Err(EngineError::Config(format!(
                "hidden_states len {} != {} * {hidden_size}",
                self.hidden_states.len(),
                n
            )));
        }
        if self.base_logits.len() != n * vocab_size {
            return Err(EngineError::Config(format!(
                "base_logits len {} != {} * {vocab_size}",
                self.base_logits.len(),
                n
            )));
        }
        for &tid in &self.target_ids {
            if (tid as usize) >= vocab_size {
                return Err(EngineError::Config(format!(
                    "target token id {tid} out of range for vocab_size {vocab_size}"
                )));
            }
        }
        Ok(())
    }
}

/// Exact loss and analytical gradient tensors computed over one dataset pass.
#[derive(Debug, Clone)]
pub struct AsrLoraGradStep {
    /// Mean cross-entropy NLL per token.
    pub ce_loss: f64,
    /// Mean KL divergence `D_KL(p_base || p_theta)` per token.
    pub kl_loss: f64,
    /// Top-1 next-token accuracy on the batch (`0.0..=1.0`).
    pub token_accuracy: f64,
    /// Gradient w.r.t. `A` `[rank, hidden_size]`.
    pub grad_a: Vec<f32>,
    /// Gradient w.r.t. `B` `[vocab_size, rank]`.
    pub grad_b: Vec<f32>,
}

/// Per-epoch metrics emitted by [`AsrLoraTrainer::train_epoch`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrLoraMetrics {
    /// 1-based epoch index.
    pub epoch: usize,
    /// Mean cross-entropy NLL per token.
    pub ce_loss: f64,
    /// Mean KL divergence `D_KL(p_base || p_theta)` per token.
    pub kl_loss: f64,
    /// Total objective `ce_loss + kl_coef * kl_loss`.
    pub total_loss: f64,
    /// Top-1 argmax next-token accuracy on the training set (`0.0..=1.0`).
    pub token_accuracy: f64,
    /// Global L2 gradient norm before clipping.
    pub grad_norm: f64,
}

/// Verified metadata for an exported or loaded ASR LoRA adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsrLoraInfo {
    /// Format tag (`"cohere-asr-lm-head-lora"`).
    pub adapter_type: String,
    /// Base model ID used during training.
    pub base_model: String,
    /// LoRA rank `r`.
    pub rank: usize,
    /// LoRA scaling `alpha`.
    pub alpha: f32,
    /// Decoder hidden dimension `D`.
    pub hidden_size: usize,
    /// Decoder vocabulary size `V`.
    pub vocab_size: usize,
    /// BLAKE3 hex digest of `asr_lora.safetensors`.
    pub adapter_blake3: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct AdapterConfigJson {
    adapter_type: String,
    base_model: String,
    r: usize,
    lora_alpha: f32,
    hidden_size: usize,
    vocab_size: usize,
    target_modules: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct AdapterManifestJson {
    schema_version: u32,
    adapter_file: String,
    adapter_blake3: String,
    rank: usize,
    lora_alpha: f32,
}

/// Exact analytical LM-Head LoRA trainer with KL-to-base anchoring and decoupled AdamW.
#[derive(Debug, Clone)]
pub struct AsrLoraTrainer {
    config: AsrLoraConfig,
    hidden_size: usize,
    vocab_size: usize,
    /// `[rank, hidden_size]` row-major FP32.
    a: Vec<f32>,
    /// `[vocab_size, rank]` row-major FP32 (zero-initialized so initial delta is 0).
    b: Vec<f32>,
    m_a: Vec<f32>,
    v_a: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
    step: u64,
}

impl AsrLoraTrainer {
    /// Creates a new LoRA trainer for decoder dimensions `(hidden_size, vocab_size)`.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] on invalid dimensions or hyperparameters.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(
        hidden_size: usize,
        vocab_size: usize,
        config: AsrLoraConfig,
    ) -> Result<Self, EngineError> {
        config.validate()?;
        if hidden_size == 0 || vocab_size == 0 {
            return Err(EngineError::Config(
                "hidden_size and vocab_size must both be > 0".to_owned(),
            ));
        }
        let r = config.rank;
        let bound = (3.0_f64 / (hidden_size as f64)).sqrt() * 0.5;
        let mut rng = SplitMix64::new(config.seed);
        let mut a = Vec::with_capacity(r * hidden_size);
        for _ in 0..(r * hidden_size) {
            #[allow(clippy::cast_possible_truncation)]
            let val = ((rng.next_f64() * 2.0 - 1.0) * bound) as f32;
            a.push(val);
        }
        let b = vec![0.0_f32; vocab_size * r];
        let m_a = vec![0.0_f32; a.len()];
        let v_a = vec![0.0_f32; a.len()];
        let m_b = vec![0.0_f32; b.len()];
        let v_b = vec![0.0_f32; b.len()];
        Ok(Self {
            config,
            hidden_size,
            vocab_size,
            a,
            b,
            m_a,
            v_a,
            m_b,
            v_b,
            step: 0,
        })
    }

    /// Reference to the trainer configuration.
    #[must_use]
    pub const fn config(&self) -> &AsrLoraConfig {
        &self.config
    }

    /// Current `A` matrix `[rank, hidden_size]`.
    #[must_use]
    pub fn a_weights(&self) -> &[f32] {
        &self.a
    }

    /// Current `B` matrix `[vocab_size, rank]`.
    #[must_use]
    pub fn b_weights(&self) -> &[f32] {
        &self.b
    }

    /// Computes loss and exact analytical gradients `(grad_a, grad_b)` over `samples`.
    ///
    /// # Errors
    /// Returns [`EngineError::Config`] if `samples` is empty or any sample has invalid dimensions.
    #[allow(clippy::cast_precision_loss)]
    pub fn compute_loss_and_grads(
        &self,
        samples: &[AsrTrainingSample],
    ) -> Result<AsrLoraGradStep, EngineError> {
        if samples.is_empty() {
            return Err(EngineError::Config(
                "ASR training dataset must contain at least one sample".to_owned(),
            ));
        }
        let mut total_tokens = 0_usize;
        for s in samples {
            s.validate(self.hidden_size, self.vocab_size)?;
            total_tokens += s.num_tokens();
        }

        let r = self.config.rank;
        let d = self.hidden_size;
        let v = self.vocab_size;
        let scale = self.config.scale();
        let kl_coef = self.config.kl_coef;
        let inv_n = 1.0_f32 / (total_tokens as f32);

        let mut g_a = vec![0.0_f32; r * d];
        let mut g_b = vec![0.0_f32; v * r];
        let mut u = vec![0.0_f32; r];
        let mut g_u = vec![0.0_f32; r];
        let mut p_base = vec![0.0_f32; v];
        let mut p_cur = vec![0.0_f32; v];

        let mut ce_sum = 0.0_f64;
        let mut kl_sum = 0.0_f64;
        let mut correct = 0_usize;

        for sample in samples {
            for t in 0..sample.num_tokens() {
                let h = &sample.hidden_states[t * d..(t + 1) * d];
                let z0 = &sample.base_logits[t * v..(t + 1) * v];
                let target = sample.target_ids[t] as usize;

                // 1. u = A @ h  ([r])
                for k in 0..r {
                    let a_row = &self.a[k * d..(k + 1) * d];
                    let mut acc = 0.0_f32;
                    for (av, hv) in a_row.iter().zip(h.iter()) {
                        acc += av * hv;
                    }
                    u[k] = acc;
                }

                // 2. Softmax of base logits (for KL anchor) and current logits z = z0 + scale * B u
                let mut max_z0 = f32::NEG_INFINITY;
                let mut max_z = f32::NEG_INFINITY;
                let mut best_idx = 0_usize;
                for row in 0..v {
                    let b_row = &self.b[row * r..(row + 1) * r];
                    let mut dot = 0.0_f32;
                    for (bv, uv) in b_row.iter().zip(u.iter()) {
                        dot += bv * uv;
                    }
                    let z0_val = z0[row];
                    let z_val = z0_val + scale * dot;
                    p_base[row] = z0_val;
                    p_cur[row] = z_val;
                    if z0_val > max_z0 {
                        max_z0 = z0_val;
                    }
                    if z_val > max_z {
                        max_z = z_val;
                        best_idx = row;
                    }
                }
                if best_idx == target {
                    correct += 1;
                }

                let mut sum_exp_cur = 0.0_f64;
                for val in &mut p_cur {
                    let e = f64::from(*val - max_z).exp();
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *val = e as f32;
                    }
                    sum_exp_cur += e;
                }
                let log_z_cur = f64::from(max_z) + sum_exp_cur.ln();
                let z_target = f64::from(z0[target]) + {
                    let b_row = &self.b[target * r..(target + 1) * r];
                    let mut dot = 0.0_f64;
                    for (bv, uv) in b_row.iter().zip(u.iter()) {
                        dot += f64::from(*bv) * f64::from(*uv);
                    }
                    f64::from(scale) * dot
                };
                ce_sum += log_z_cur - z_target;

                #[allow(clippy::cast_possible_truncation)]
                let inv_sum_cur = (1.0 / sum_exp_cur) as f32;
                for val in &mut p_cur {
                    *val *= inv_sum_cur;
                }

                if kl_coef > 0.0 {
                    let mut sum_exp_base = 0.0_f64;
                    for val in &mut p_base {
                        let e = f64::from(*val - max_z0).exp();
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            *val = e as f32;
                        }
                        sum_exp_base += e;
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    let inv_sum_base = (1.0 / sum_exp_base) as f32;
                    for val in &mut p_base {
                        *val *= inv_sum_base;
                    }
                    let mut kl_t = 0.0_f64;
                    for row in 0..v {
                        let pb = f64::from(p_base[row]);
                        if pb > 1e-12 {
                            let pc = f64::from(p_cur[row]).max(1e-30);
                            kl_t += pb * (pb.ln() - pc.ln());
                        }
                    }
                    kl_sum += kl_t.max(0.0);
                }

                // 3. Exact gradient w.r.t. logits: g_z[row] = ((1 + kl_coef) * p_cur[row] - kl_coef
                //    * p_base[row] - 1_{row==y}) / N
                g_u.fill(0.0);
                let one_plus_kl = 1.0 + kl_coef;
                for row in 0..v {
                    let base_term = if kl_coef > 0.0 {
                        kl_coef * p_base[row]
                    } else {
                        0.0
                    };
                    let target_ind = if row == target { 1.0_f32 } else { 0.0_f32 };
                    let gz = (one_plus_kl * p_cur[row] - base_term - target_ind) * inv_n;
                    let s_gz = scale * gz;
                    let b_row = &self.b[row * r..(row + 1) * r];
                    let gb_row = &mut g_b[row * r..(row + 1) * r];
                    for k in 0..r {
                        gb_row[k] += s_gz * u[k];
                        g_u[k] += s_gz * b_row[k];
                    }
                }

                // 4. g_A += g_u * h^T
                for k in 0..r {
                    let guk = g_u[k];
                    if guk == 0.0 {
                        continue;
                    }
                    let ga_row = &mut g_a[k * d..(k + 1) * d];
                    for (ga_val, &hv) in ga_row.iter_mut().zip(h.iter()) {
                        *ga_val += guk * hv;
                    }
                }
            }
        }

        let mean_ce = ce_sum / (total_tokens as f64);
        let mean_kl = kl_sum / (total_tokens as f64);
        let acc = (correct as f64) / (total_tokens as f64);
        Ok(AsrLoraGradStep {
            ce_loss: mean_ce,
            kl_loss: mean_kl,
            token_accuracy: acc,
            grad_a: g_a,
            grad_b: g_b,
        })
    }

    /// Runs one full-batch epoch with exact gradients, gradient clipping, and cosine-scheduled
    /// decoupled AdamW.
    ///
    /// # Errors
    /// Propagates dataset validation errors.
    #[allow(clippy::cast_precision_loss)]
    pub fn train_epoch(
        &mut self,
        samples: &[AsrTrainingSample],
        epoch_idx: usize,
        total_epochs: usize,
    ) -> Result<AsrLoraMetrics, EngineError> {
        let AsrLoraGradStep {
            ce_loss,
            kl_loss,
            token_accuracy,
            grad_a: mut g_a,
            grad_b: mut g_b,
        } = self.compute_loss_and_grads(samples)?;

        let mut norm_sq = 0.0_f64;
        for &g in g_a.iter().chain(g_b.iter()) {
            norm_sq += f64::from(g) * f64::from(g);
        }
        let grad_norm = norm_sq.sqrt();
        if self.config.max_grad_norm > 0.0 && grad_norm > f64::from(self.config.max_grad_norm) {
            #[allow(clippy::cast_possible_truncation)]
            let clip = (f64::from(self.config.max_grad_norm) / grad_norm.max(1e-12)) as f32;
            for g in g_a.iter_mut().chain(g_b.iter_mut()) {
                *g *= clip;
            }
        }

        // Cosine learning rate decay with 10% floor
        let progress = if total_epochs <= 1 {
            0.0
        } else {
            ((epoch_idx.saturating_sub(1)) as f64 / ((total_epochs - 1) as f64)).clamp(0.0, 1.0)
        };
        let cos_mult = 0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        #[allow(clippy::cast_possible_truncation)]
        let lr = (f64::from(self.config.lr) * cos_mult) as f32;

        self.step = self.step.saturating_add(1);
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let eps = 1e-8_f32;
        let t = self.step as f64;
        #[allow(clippy::cast_possible_truncation)]
        let bc1 = (1.0 - f64::from(beta1).powf(t)) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let bc2 = (1.0 - f64::from(beta2).powf(t)) as f32;
        let wd = self.config.weight_decay;

        adamw_update(
            &mut self.a,
            &g_a,
            &mut self.m_a,
            &mut self.v_a,
            lr,
            wd,
            beta1,
            beta2,
            eps,
            bc1,
            bc2,
        );
        adamw_update(
            &mut self.b,
            &g_b,
            &mut self.m_b,
            &mut self.v_b,
            lr,
            wd,
            beta1,
            beta2,
            eps,
            bc1,
            bc2,
        );

        let total_loss = ce_loss + f64::from(self.config.kl_coef) * kl_loss;
        Ok(AsrLoraMetrics {
            epoch: epoch_idx,
            ce_loss,
            kl_loss,
            total_loss,
            token_accuracy,
            grad_norm,
        })
    }

    /// Trains for `config.epochs` epochs and returns the full epoch history.
    ///
    /// # Errors
    /// Propagates validation errors.
    pub fn fit(
        &mut self,
        samples: &[AsrTrainingSample],
    ) -> Result<Vec<AsrLoraMetrics>, EngineError> {
        let total = self.config.epochs;
        let mut history = Vec::with_capacity(total);
        for ep in 1..=total {
            history.push(self.train_epoch(samples, ep, total)?);
        }
        Ok(history)
    }

    /// Atomically exports `asr_lora.safetensors`, `adapter_config.json`, and BLAKE3
    /// `manifest.json` into `out_dir`.
    ///
    /// # Errors
    /// Returns [`EngineError`] on serialization or I/O errors.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn export_adapter(
        &self,
        out_dir: &Path,
        base_model_id: &str,
    ) -> Result<AsrLoraInfo, EngineError> {
        let a_bytes = encode_f32_as_bf16(&self.a);
        let b_bytes = encode_f32_as_bf16(&self.b);

        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        views.insert(
            "lm_head.lora_A.weight".to_owned(),
            TensorView::new(
                StDtype::BF16,
                vec![self.config.rank, self.hidden_size],
                &a_bytes,
            )
            .map_err(|e| EngineError::Config(format!("failed to build A tensor view: {e}")))?,
        );
        views.insert(
            "lm_head.lora_B.weight".to_owned(),
            TensorView::new(
                StDtype::BF16,
                vec![self.vocab_size, self.config.rank],
                &b_bytes,
            )
            .map_err(|e| EngineError::Config(format!("failed to build B tensor view: {e}")))?,
        );
        let st_bytes = safetensors::serialize(&views, None)
            .map_err(|e| EngineError::Config(format!("safetensors serialize failed: {e}")))?;
        let adapter_blake3 = blake3::hash(&st_bytes).to_hex().to_string();

        let cfg_json = AdapterConfigJson {
            adapter_type: "cohere-asr-lm-head-lora".to_owned(),
            base_model: base_model_id.to_owned(),
            r: self.config.rank,
            lora_alpha: self.config.alpha,
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            target_modules: vec!["lm_head".to_owned()],
        };
        let manifest_json = AdapterManifestJson {
            schema_version: 1,
            adapter_file: ADAPTER_FILENAME.to_owned(),
            adapter_blake3: adapter_blake3.clone(),
            rank: self.config.rank,
            lora_alpha: self.config.alpha,
        };

        let parent = out_dir.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir_name = out_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("asr_lora");
        let stage_dir = parent.join(format!(".{dir_name}.tmp-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&stage_dir)?;

        let write_res = (|| -> Result<(), EngineError> {
            write_synced(&stage_dir.join(ADAPTER_FILENAME), &st_bytes)?;
            let cfg_bytes = serde_json::to_vec_pretty(&cfg_json)
                .map_err(|e| EngineError::Config(e.to_string()))?;
            write_synced(&stage_dir.join("adapter_config.json"), &cfg_bytes)?;
            let man_bytes = serde_json::to_vec_pretty(&manifest_json)
                .map_err(|e| EngineError::Config(e.to_string()))?;
            write_synced(&stage_dir.join("manifest.json"), &man_bytes)?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_dir_all(&stage_dir);
            return Err(err);
        }

        atomic_replace_dir(&stage_dir, out_dir)?;
        Ok(AsrLoraInfo {
            adapter_type: cfg_json.adapter_type,
            base_model: cfg_json.base_model,
            rank: self.config.rank,
            alpha: self.config.alpha,
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            adapter_blake3,
        })
    }
}

/// Loads and BLAKE3-verifies an exported Cohere ASR LM-Head LoRA adapter directory.
///
/// Returns `(info, a_f32 [rank, hidden_size], b_f32 [vocab_size, rank])`.
///
/// # Errors
/// Returns [`EngineError`] on missing files, tampered checksum, or shape mismatch.
#[allow(clippy::disallowed_methods)]
pub fn load_asr_lora_adapter(
    adapter_dir: &Path,
) -> Result<(AsrLoraInfo, Vec<f32>, Vec<f32>), EngineError> {
    let cfg_text = std::fs::read_to_string(adapter_dir.join("adapter_config.json"))?;
    let cfg: AdapterConfigJson = serde_json::from_str(&cfg_text)
        .map_err(|e| EngineError::Config(format!("invalid adapter_config.json: {e}")))?;
    if cfg.r == 0 || cfg.r > 512 || !cfg.lora_alpha.is_finite() || cfg.lora_alpha <= 0.0 {
        return Err(EngineError::Config(format!(
            "invalid ASR LoRA config (r={}, alpha={})",
            cfg.r, cfg.lora_alpha
        )));
    }
    let st_path = adapter_dir.join(ADAPTER_FILENAME);
    let meta = std::fs::metadata(&st_path)?;
    if !meta.is_file() || meta.len() > MAX_ADAPTER_BYTES {
        return Err(EngineError::Config(format!(
            "`{}` missing or exceeds safety limit",
            st_path.display()
        )));
    }
    let st_bytes = std::fs::read(&st_path)?;
    let actual_blake3 = blake3::hash(&st_bytes).to_hex().to_string();

    let manifest_path = adapter_dir.join("manifest.json");
    if manifest_path.is_file() {
        let m_text = std::fs::read_to_string(&manifest_path)?;
        let m: AdapterManifestJson = serde_json::from_str(&m_text)
            .map_err(|e| EngineError::Config(format!("invalid manifest.json: {e}")))?;
        if m.adapter_blake3 != actual_blake3 {
            return Err(EngineError::Config(format!(
                "ASR LoRA BLAKE3 mismatch: expected {}, got {actual_blake3}",
                m.adapter_blake3
            )));
        }
    }

    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| EngineError::Config(format!("failed to parse {ADAPTER_FILENAME}: {e}")))?;
    let a = decode_f32_tensor(&st, "lm_head.lora_A.weight", &[cfg.r, cfg.hidden_size])?;
    let b = decode_f32_tensor(&st, "lm_head.lora_B.weight", &[cfg.vocab_size, cfg.r])?;

    let info = AsrLoraInfo {
        adapter_type: cfg.adapter_type,
        base_model: cfg.base_model,
        rank: cfg.r,
        alpha: cfg.lora_alpha,
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        adapter_blake3: actual_blake3,
    };
    Ok((info, a, b))
}

#[allow(clippy::too_many_arguments)]
fn adamw_update(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    wd: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
) {
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    let decay = 1.0 - lr * wd;
    for idx in 0..params.len() {
        let g = grads[idx];
        let mi = beta1 * m[idx] + one_m_b1 * g;
        let vi = beta2 * v[idx] + one_m_b2 * g * g;
        m[idx] = mi;
        v[idx] = vi;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        params[idx] = params[idx] * decay - lr * m_hat / (v_hat.sqrt() + eps);
    }
}

fn encode_f32_as_bf16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn decode_f32_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, EngineError> {
    let t = st
        .tensor(name)
        .map_err(|e| EngineError::Config(format!("missing tensor `{name}`: {e}")))?;
    if t.shape() != expected_shape {
        return Err(EngineError::Config(format!(
            "tensor `{name}` expected shape {expected_shape:?}, got {:?}",
            t.shape()
        )));
    }
    match t.dtype() {
        StDtype::BF16 => Ok(t
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect()),
        StDtype::F32 => Ok(t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        other => Err(EngineError::Config(format!(
            "unsupported dtype {other:?} for `{name}`"
        ))),
    }
}

#[allow(clippy::disallowed_methods, clippy::disallowed_types)]
fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), EngineError> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}

#[allow(clippy::disallowed_methods)]
fn atomic_replace_dir(stage_dir: &Path, out_dir: &Path) -> Result<(), EngineError> {
    let backup = out_dir.with_file_name(format!(
        ".{}.bak-{}",
        out_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("asr_lora"),
        std::process::id()
    ));
    let had_old = out_dir.exists();
    if had_old {
        if backup.exists() {
            std::fs::remove_dir_all(&backup)?;
        }
        std::fs::rename(out_dir, &backup)?;
    }
    if let Err(err) = std::fs::rename(stage_dir, out_dir) {
        if had_old {
            let _ = std::fs::rename(&backup, out_dir);
        }
        return Err(EngineError::Io(err));
    }
    if had_old {
        let _ = std::fs::remove_dir_all(&backup);
    }
    Ok(())
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    fn synthetic_sample(d: usize, v: usize, n: usize, seed: u64) -> AsrTrainingSample {
        let mut rng = SplitMix64::new(seed);
        let hidden_states: Vec<f32> = (0..(n * d))
            .map(|_| (rng.next_f64() * 2.0 - 1.0) as f32 * 0.5)
            .collect();
        let base_logits: Vec<f32> = (0..(n * v))
            .map(|_| (rng.next_f64() * 2.0 - 1.0) as f32 * 0.8)
            .collect();
        let target_ids: Vec<u32> = (0..n).map(|i| ((i * 7 + 3) % v) as u32).collect();
        AsrTrainingSample {
            hidden_states,
            base_logits,
            target_ids,
            hidden_size: d,
            vocab_size: v,
        }
    }

    #[test]
    fn test_should_match_central_finite_difference_for_ce_and_kl_lora_gradients() {
        let d = 12;
        let v = 24;
        let cfg = AsrLoraConfig {
            rank: 4,
            alpha: 8.0,
            kl_coef: 0.25,
            seed: 7,
            ..Default::default()
        };
        let mut trainer = AsrLoraTrainer::new(d, v, cfg).expect("trainer");
        // Non-zero B so both A and B gradients are non-trivial
        let mut rng = SplitMix64::new(99);
        for val in &mut trainer.b {
            *val = (rng.next_f64() * 2.0 - 1.0) as f32 * 0.2;
        }
        let samples = vec![synthetic_sample(d, v, 5, 123)];
        let step = trainer.compute_loss_and_grads(&samples).expect("grads");
        let (g_a, g_b) = (step.grad_a, step.grad_b);

        let eps = 1e-3_f32;
        let eval_loss = |tr: &AsrLoraTrainer| -> f64 {
            let st = tr.compute_loss_and_grads(&samples).expect("loss");
            st.ce_loss + f64::from(tr.config.kl_coef) * st.kl_loss
        };

        let mut dot_a = 0.0_f64;
        let mut na_a = 0.0_f64;
        let mut nn_a = 0.0_f64;
        for idx in 0..trainer.a.len() {
            let orig = trainer.a[idx];
            trainer.a[idx] = orig + eps;
            let lp = eval_loss(&trainer);
            trainer.a[idx] = orig - eps;
            let lm = eval_loss(&trainer);
            trainer.a[idx] = orig;
            let num = (lp - lm) / (2.0 * f64::from(eps));
            let ana = f64::from(g_a[idx]);
            dot_a += ana * num;
            na_a += ana * ana;
            nn_a += num * num;
        }
        let cos_a = dot_a / (na_a.sqrt() * nn_a.sqrt());
        assert!(cos_a > 0.9999, "A gradient cosine similarity {cos_a:.6}");

        let mut dot_b = 0.0_f64;
        let mut na_b = 0.0_f64;
        let mut nn_b = 0.0_f64;
        for idx in (0..trainer.b.len()).step_by(3) {
            let orig = trainer.b[idx];
            trainer.b[idx] = orig + eps;
            let lp = eval_loss(&trainer);
            trainer.b[idx] = orig - eps;
            let lm = eval_loss(&trainer);
            trainer.b[idx] = orig;
            let num = (lp - lm) / (2.0 * f64::from(eps));
            let ana = f64::from(g_b[idx]);
            dot_b += ana * num;
            na_b += ana * ana;
            nn_b += num * num;
        }
        let cos_b = dot_b / (na_b.sqrt() * nn_b.sqrt());
        assert!(cos_b > 0.9999, "B gradient cosine similarity {cos_b:.6}");
    }

    #[test]
    fn test_should_converge_asr_lora_loss_and_roundtrip_with_blake3_tamper_check() {
        let d = 32;
        let v = 64;
        let samples = vec![synthetic_sample(d, v, 10, 42)];
        let cfg = AsrLoraConfig {
            rank: 8,
            alpha: 16.0,
            lr: 1.5e-2,
            kl_coef: 0.05,
            epochs: 40,
            ..Default::default()
        };
        let mut trainer = AsrLoraTrainer::new(d, v, cfg).expect("trainer");
        let hist = trainer.fit(&samples).expect("fit");
        let first = hist.first().expect("first");
        let last = hist.last().expect("last");
        assert!(
            last.ce_loss < first.ce_loss * 0.2,
            "CE loss should drop sharply: first={:.4}, last={:.4}",
            first.ce_loss,
            last.ce_loss
        );
        assert!(
            last.token_accuracy >= 0.9,
            "token accuracy should reach >=90%, got {:.2}",
            last.token_accuracy
        );

        let dir = std::env::temp_dir().join(format!(
            "cohere_asr_lora_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let info = trainer
            .export_adapter(&dir, "CohereLabs/cohere-transcribe-2.0-nano")
            .expect("export");
        let (loaded_info, a_loaded, b_loaded) = load_asr_lora_adapter(&dir).expect("load");
        assert_eq!(loaded_info.adapter_blake3, info.adapter_blake3);
        assert_eq!(a_loaded.len(), trainer.a.len());
        assert_eq!(b_loaded.len(), trainer.b.len());

        // Flip 1 byte in safetensors and confirm BLAKE3 tamper rejection
        let st_path = dir.join(ADAPTER_FILENAME);
        let mut bytes = std::fs::read(&st_path).expect("read st");
        let last_idx = bytes.len() - 1;
        bytes[last_idx] ^= 0xFF;
        std::fs::write(&st_path, &bytes).expect("write tampered");
        let err = load_asr_lora_adapter(&dir).expect_err("must reject tampered adapter");
        assert!(err.to_string().contains("BLAKE3 mismatch"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Truncated-depth calibrated **Model Router** recipe (`clade:RES-241`, Stage C).
//!
//! Extracts the last-token hidden representation $h^{(N)} \in \mathbb{R}^D$ after only the first
//! `N` layers (`1 <= N <= L`) of a frozen Causal LM (cutting routing latency proportionally),
//! trains a calibrated multi-model utility head predicting each candidate model's success
//! probability $p_m(x) = \sigma(z_m(x) / T)$, and routes queries via:
//! $$\hat{m}(x) = \arg\max_m \bigl(p_m(x) - \lambda \cdot c_m\bigr)$$
//! where $c_m$ is candidate model $m$'s relative cost and $\lambda \ge 0$ trades quality vs cost.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Serialize};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::SdpaFwdParams;
use tokenizers::Tokenizer;

use crate::{
    checkpoint::write_atomic_dir,
    error::{LmTrainError, Result},
    lora::{RopeCache, SplitMix64},
    model::CausalLmModel,
};

const MAX_ROUTER_DATASET_BYTES: u64 = 64 * 1024 * 1024;

/// Description of one candidate backend model in a [`ModelRouter`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterSpec {
    /// Human-readable model identifier (e.g., `"qwen2.5-1.5b"`, `"claude-sonnet"`).
    pub name: String,
    /// Relative per-query cost $c_m \ge 0$ (normalized, e.g., `0.1`, `1.0`, `10.0`).
    pub cost: f32,
}

/// One labeled routing example pairing a prompt with per-model empirical success scores `[M]` in
/// `[0.0, 1.0]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterExample {
    /// Prompt text.
    pub prompt: String,
    /// Tokenized prompt IDs.
    pub token_ids: Vec<u32>,
    /// Per-model success scores in `[0.0, 1.0]` (`len == models.len()`).
    pub scores: Vec<f32>,
}

/// Hyperparameters for training a [`ModelRouter`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelRouterConfig {
    /// Number of initial transformer layers to run (`1..=L`, e.g., `L / 2` for 2x faster routing).
    pub truncate_layers: usize,
    /// Hidden width of the MLP head (`0` = linear calibrated head, `> 0` = 1-hidden-layer GELU
    /// MLP).
    pub mlp_hidden: usize,
    /// Number of AdamW optimization epochs over extracted hidden features.
    pub epochs: usize,
    /// AdamW learning rate.
    pub lr: f32,
    /// L2 weight decay.
    pub weight_decay: f32,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for ModelRouterConfig {
    fn default() -> Self {
        Self {
            truncate_layers: 14,
            mlp_hidden: 128,
            epochs: 200,
            lr: 5e-3,
            weight_decay: 1e-2,
            seed: 42,
        }
    }
}

/// Routing decision returned by [`ModelRouter::route`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterPrediction {
    /// Selected candidate model index.
    pub selected_index: usize,
    /// Selected candidate model name.
    pub selected_model: String,
    /// Calibrated success probabilities $p_m(x) \in (0, 1)$ for all candidates.
    pub probabilities: Vec<f32>,
    /// Net utilities $p_m(x) - \lambda \cdot c_m$ for all candidates.
    pub utilities: Vec<f32>,
}

/// Evaluation metrics across a held-out set of routing queries.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterEvalMetrics {
    /// Mean binary cross-entropy loss across all `(query, model)` pairs.
    pub bce_loss: f64,
    /// Expected calibration error across 10 probability bins.
    pub ece: f64,
    /// Achieved mean quality score under the selected routing policy at `lambda`.
    pub mean_quality: f64,
    /// Oracle quality (always choosing the best model per query).
    pub oracle_quality: f64,
    /// Mean normalized cost incurred per query at `lambda`.
    pub mean_cost: f64,
    /// Top-1 match rate against the utility-optimal candidate at `lambda`.
    pub utility_top1_accuracy: f64,
}

/// Calibrated lightweight multi-model router head (typically 20–400 KiB on disk).
#[derive(Debug, Clone)]
pub struct ModelRouter {
    /// Candidate models and their normalized costs.
    pub models: Vec<RouterSpec>,
    /// Input hidden dimension `D`.
    pub hidden_size: usize,
    /// Number of truncated transformer layers used to produce `h`.
    pub truncate_layers: usize,
    /// Optional hidden layer width (`0` = linear head).
    pub mlp_hidden: usize,
    /// Layer 1 weights: `[mlp_hidden, D]` (MLP) or `[M, D]` (linear).
    w1: Vec<f32>,
    b1: Vec<f32>,
    /// Layer 2 weights (MLP only): `[M, mlp_hidden]`.
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// Post-hoc temperature scaling factor `T > 0` calibrated on validation data.
    pub temperature: f32,
}

#[derive(Debug, Deserialize)]
struct RawRouterRow {
    prompt: String,
    scores: Vec<f32>,
}

/// Loads router training/eval examples from JSONL (`{"prompt": "...", "scores": [0.9, 0.2, ...]}`).
///
/// # Errors
///
/// Returns [`LmTrainError`] on IO, schema, or score range violations.
#[allow(clippy::disallowed_methods)]
pub fn load_router_jsonl(
    path: &Path,
    tokenizer: &Tokenizer,
    num_models: usize,
    max_seq_len: usize,
) -> Result<Vec<RouterExample>> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_ROUTER_DATASET_BYTES {
        return Err(LmTrainError::InvalidInput(format!(
            "router dataset `{}` must be a regular file <= {} MiB",
            path.display(),
            MAX_ROUTER_DATASET_BYTES / (1024 * 1024)
        )));
    }
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: RawRouterRow = serde_json::from_str(trimmed).map_err(|e| {
            LmTrainError::InvalidInput(format!("router JSONL line {}: {e}", idx + 1))
        })?;
        if row.scores.len() != num_models {
            return Err(LmTrainError::InvalidInput(format!(
                "router JSONL line {} has {} scores, expected {num_models}",
                idx + 1,
                row.scores.len()
            )));
        }
        if row
            .scores
            .iter()
            .any(|&s| !s.is_finite() || !(0.0..=1.0).contains(&s))
        {
            return Err(LmTrainError::InvalidInput(format!(
                "router JSONL line {} scores must be finite and in [0, 1]",
                idx + 1
            )));
        }
        let enc = tokenizer
            .encode(row.prompt.as_str(), false)
            .map_err(|e| LmTrainError::Tokenizer(e.to_string()))?;
        let mut ids = enc.get_ids().to_vec();
        if ids.is_empty() {
            return Err(LmTrainError::InvalidInput(format!(
                "router JSONL line {} tokenized to 0 tokens",
                idx + 1
            )));
        }
        if max_seq_len > 0 && ids.len() > max_seq_len {
            ids.truncate(max_seq_len);
        }
        out.push(RouterExample {
            prompt: row.prompt,
            token_ids: ids,
            scores: row.scores,
        });
    }
    if out.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "router dataset contains zero examples".to_owned(),
        ));
    }
    Ok(out)
}

/// Extracts the normalized last-token hidden state $h^{(N)} \in \mathbb{R}^D$ after running ONLY
/// the first `truncate_layers` layers (`1..=L`) of frozen `model` on GPU (no LM-head projection,
/// no LoRA, zero gradient allocations).
///
/// # Errors
///
/// Returns [`LmTrainError`] on invalid arguments or GPU execution errors.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
pub fn extract_truncated_hidden<B: Backend>(
    model: &CausalLmModel<B>,
    prompts: &[&[u32]],
    truncate_layers: usize,
) -> Result<Vec<Vec<f32>>> {
    let cfg = model.config();
    if truncate_layers == 0 || truncate_layers > cfg.num_hidden_layers {
        return Err(LmTrainError::Config(format!(
            "truncate_layers must be in 1..={}, got {truncate_layers}",
            cfg.num_hidden_layers
        )));
    }
    if prompts.is_empty() {
        return Ok(Vec::new());
    }
    let max_s = prompts.iter().map(|p| p.len()).max().unwrap_or(1).max(1);
    let dev = model.dev.as_ref();
    let ops = &model.ops;
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let is_cuda = model.is_cuda;

    let rope = RopeCache::build(dev, cfg, max_s)?;
    let h_a = dev.alloc_buffer(max_s * d * 2, Placement::Device)?;
    let h_b = dev.alloc_buffer(max_s * d * 2, Placement::Device)?;
    let x_norm = dev.alloc_buffer(max_s * d * 2, Placement::Device)?;
    let q_raw = dev.alloc_buffer(max_s * q_dim * 2, Placement::Device)?;
    let q_normed = dev.alloc_buffer(max_s * q_dim * 2, Placement::Device)?;
    let q_rot = dev.alloc_buffer(max_s * q_dim * 2, Placement::Device)?;
    let k_raw = dev.alloc_buffer(max_s * kv_dim * 2, Placement::Device)?;
    let k_normed = dev.alloc_buffer(max_s * kv_dim * 2, Placement::Device)?;
    let k_rot = dev.alloc_buffer(max_s * kv_dim * 2, Placement::Device)?;
    let v = dev.alloc_buffer(max_s * kv_dim * 2, Placement::Device)?;
    let attn_out = dev.alloc_buffer(max_s * q_dim * 2, Placement::Device)?;
    let lse = dev.alloc_buffer(max_s * cfg.num_attention_heads * 4, Placement::Device)?;
    let o_out = dev.alloc_buffer(max_s * d * 2, Placement::Device)?;
    let h_mid = dev.alloc_buffer(max_s * d * 2, Placement::Device)?;
    let mlp_norm = dev.alloc_buffer(max_s * d * 2, Placement::Device)?;
    let gate = dev.alloc_buffer(max_s * inter * 2, Placement::Device)?;
    let up = dev.alloc_buffer(max_s * inter * 2, Placement::Device)?;
    let mlp_act = dev.alloc_buffer(max_s * inter * 2, Placement::Device)?;
    let down_out = dev.alloc_buffer(max_s * d * 2, Placement::Device)?;
    let last_host = dev.alloc_buffer(d * 2, Placement::Host)?;

    let mut features = Vec::with_capacity(prompts.len());
    for &p in prompts {
        if p.is_empty() {
            return Err(LmTrainError::InvalidInput(
                "prompt token slice must not be empty".to_owned(),
            ));
        }
        let s = p.len();
        let ids_i32: Vec<i32> = p.iter().map(|&id| id as i32).collect();
        let pos_ids: Vec<u32> = (0..s as u32).collect();
        let ids_buf = dev.device_buffer_from_slice(&ids_i32)?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;

        let mut batch = dev.begin_batch()?;
        ops.embed_lookup_bf16(
            &mut batch,
            ids_buf.view(),
            model.embed_tokens.view(),
            h_a.view(),
            s,
            d,
            cfg.vocab_size,
            1.0,
        )?;
        batch.barrier()?;

        let dummy = model.dummy_bias.view();
        for (l, layer) in model.layers.iter().enumerate().take(truncate_layers) {
            let (cur_in, cur_out) = if l % 2 == 0 {
                (h_a.view(), h_b.view())
            } else {
                (h_b.view(), h_a.view())
            };
            ops.rmsnorm_bf16(
                &mut batch,
                B::reborrow(cur_in),
                layer.input_layernorm.view(),
                x_norm.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;
            layer.q_proj.forward(
                ops,
                &mut batch,
                x_norm.view(),
                layer.q_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                q_raw.view(),
                s,
                q_dim,
                d,
                is_cuda,
            )?;
            layer.k_proj.forward(
                ops,
                &mut batch,
                x_norm.view(),
                layer.k_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                k_raw.view(),
                s,
                kv_dim,
                d,
                is_cuda,
            )?;
            layer.v_proj.forward(
                ops,
                &mut batch,
                x_norm.view(),
                layer.v_bias.as_ref().map(DeviceBuffer::view),
                B::reborrow(dummy),
                v.view(),
                s,
                kv_dim,
                d,
                is_cuda,
            )?;
            batch.barrier()?;

            let q_in = if let Some(ref qn) = layer.q_norm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    q_raw.view(),
                    qn.view(),
                    q_normed.view(),
                    s * cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
                q_normed.view()
            } else {
                q_raw.view()
            };
            let k_in = if let Some(ref kn) = layer.k_norm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    k_raw.view(),
                    kn.view(),
                    k_normed.view(),
                    s * cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
                k_normed.view()
            } else {
                k_raw.view()
            };
            if layer.q_norm.is_some() || layer.k_norm.is_some() {
                batch.barrier()?;
            }

            ops.rope_fwd_bf16(
                &mut batch,
                q_in,
                pos_buf.view(),
                rope.cos.view(),
                rope.sin.view(),
                q_rot.view(),
                s,
                cfg.num_attention_heads,
                cfg.head_dim,
            )?;
            ops.rope_fwd_bf16(
                &mut batch,
                k_in,
                pos_buf.view(),
                rope.cos.view(),
                rope.sin.view(),
                k_rot.view(),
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
                &mut batch,
                q_rot.view(),
                k_rot.view(),
                v.view(),
                attn_out.view(),
                lse.view(),
                &sdpa_p,
            )?;
            batch.barrier()?;

            layer.o_proj.forward(
                ops,
                &mut batch,
                attn_out.view(),
                None,
                B::reborrow(dummy),
                o_out.view(),
                s,
                d,
                q_dim,
                is_cuda,
            )?;
            batch.barrier()?;
            let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    o_out.view(),
                    post_attn.view(),
                    mlp_norm.view(),
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;
                batch.barrier()?;
                mlp_norm.view()
            } else {
                o_out.view()
            };
            ops.add_scaled_bf16(&mut batch, cur_in, o_post, h_mid.view(), 1.0, s * d)?;
            batch.barrier()?;

            ops.rmsnorm_bf16(
                &mut batch,
                h_mid.view(),
                layer.post_attention_layernorm.view(),
                mlp_norm.view(),
                s,
                d,
                cfg.rms_norm_eps,
            )?;
            batch.barrier()?;

            layer.gate_proj.forward(
                ops,
                &mut batch,
                mlp_norm.view(),
                None,
                B::reborrow(dummy),
                gate.view(),
                s,
                inter,
                d,
                is_cuda,
            )?;
            layer.up_proj.forward(
                ops,
                &mut batch,
                mlp_norm.view(),
                None,
                B::reborrow(dummy),
                up.view(),
                s,
                inter,
                d,
                is_cuda,
            )?;
            batch.barrier()?;
            if cfg.use_geglu() {
                ops.geglu_bf16(
                    &mut batch,
                    gate.view(),
                    up.view(),
                    mlp_act.view(),
                    s * inter,
                )?;
            } else {
                ops.swiglu_bf16(
                    &mut batch,
                    gate.view(),
                    up.view(),
                    mlp_act.view(),
                    s * inter,
                )?;
            }
            batch.barrier()?;
            layer.down_proj.forward(
                ops,
                &mut batch,
                mlp_act.view(),
                None,
                B::reborrow(dummy),
                down_out.view(),
                s,
                d,
                inter,
                is_cuda,
            )?;
            batch.barrier()?;
            let down_post = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                ops.rmsnorm_bf16(
                    &mut batch,
                    down_out.view(),
                    post_ffn.view(),
                    x_norm.view(),
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;
                batch.barrier()?;
                x_norm.view()
            } else {
                down_out.view()
            };
            ops.add_scaled_bf16(&mut batch, h_mid.view(), down_post, cur_out, 1.0, s * d)?;
            batch.barrier()?;
        }

        let final_buf = if truncate_layers % 2 == 1 { &h_b } else { &h_a };
        // Copy last token hidden vector `[s-1, 0..d]` to host buffer
        ops.copy_rows_bf16(
            &mut batch,
            final_buf.view(),
            last_host.view(),
            1,
            d,
            s - 1,
            0,
        )?;
        batch.commit_and_wait()?;

        let bytes = last_host.as_bytes()?;
        let mut vec_f32: Vec<f32> = bytes[..d * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect();
        // L2-normalize hidden feature vector so linear/MLP head conditioning is depth-invariant
        let norm = vec_f32
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            .max(1e-8) as f32;
        for v in &mut vec_f32 {
            *v /= norm;
        }
        features.push(vec_f32);
    }

    Ok(features)
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
fn silu_grad_f64(x: f64) -> f64 {
    let s = sigmoid_f64(x);
    s * (1.0 + x * (1.0 - s))
}

impl ModelRouter {
    /// Fits a calibrated multi-model router head over extracted hidden vectors `(features, labels)`
    /// using analytical gradients + AdamW + validation temperature calibration (pure Rust, zero
    /// PyTorch, completes in milliseconds).
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] on empty data or dimension mismatches.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    pub fn fit(
        models: Vec<RouterSpec>,
        train_features: &[Vec<f32>],
        train_scores: &[Vec<f32>],
        val_features: Option<&[Vec<f32>]>,
        val_scores: Option<&[Vec<f32>]>,
        cfg: &ModelRouterConfig,
    ) -> Result<Self> {
        if models.len() < 2 {
            return Err(LmTrainError::Config(
                "ModelRouter requires at least 2 candidate models".to_owned(),
            ));
        }
        if train_features.is_empty() || train_features.len() != train_scores.len() {
            return Err(LmTrainError::InvalidInput(
                "train_features and train_scores must be non-empty and equal length".to_owned(),
            ));
        }
        let d = train_features[0].len();
        let m = models.len();
        if d == 0 {
            return Err(LmTrainError::InvalidInput(
                "hidden feature dimension must be >= 1".to_owned(),
            ));
        }
        for (f, sc) in train_features.iter().zip(train_scores) {
            if f.len() != d || sc.len() != m {
                return Err(LmTrainError::InvalidInput(
                    "inconsistent feature or score dimension in router dataset".to_owned(),
                ));
            }
        }

        let h = cfg.mlp_hidden;
        let mut rng = SplitMix64::new(cfg.seed);
        let init_vec = |n: usize, fan_in: usize, r: &mut SplitMix64| -> Vec<f64> {
            let bound = (1.0 / (fan_in.max(1) as f64)).sqrt();
            (0..n).map(|_| (r.next_f64() * 2.0 - 1.0) * bound).collect()
        };

        let (mut w1, mut b1, mut w2, mut b2) = if h == 0 {
            (
                init_vec(m * d, d, &mut rng),
                vec![0.0_f64; m],
                Vec::new(),
                Vec::new(),
            )
        } else {
            (
                init_vec(h * d, d, &mut rng),
                vec![0.0_f64; h],
                init_vec(m * h, h, &mut rng),
                vec![0.0_f64; m],
            )
        };

        let mut m_w1 = vec![0.0_f64; w1.len()];
        let mut v_w1 = vec![0.0_f64; w1.len()];
        let mut m_b1 = vec![0.0_f64; b1.len()];
        let mut v_b1 = vec![0.0_f64; b1.len()];
        let mut m_w2 = vec![0.0_f64; w2.len()];
        let mut v_w2 = vec![0.0_f64; w2.len()];
        let mut m_b2 = vec![0.0_f64; b2.len()];
        let mut v_b2 = vec![0.0_f64; b2.len()];

        let n_ex = train_features.len() as f64;
        let inv_nm = 1.0 / (n_ex * (m as f64));
        let lr = f64::from(cfg.lr);
        let wd = f64::from(cfg.weight_decay);

        for step in 1..=cfg.epochs.max(1) {
            let mut g_w1 = vec![0.0_f64; w1.len()];
            let mut g_b1 = vec![0.0_f64; b1.len()];
            let mut g_w2 = vec![0.0_f64; w2.len()];
            let mut g_b2 = vec![0.0_f64; b2.len()];

            for (feat, target) in train_features.iter().zip(train_scores) {
                if h == 0 {
                    for mi in 0..m {
                        let mut z = b1[mi];
                        let row = &w1[mi * d..(mi + 1) * d];
                        for (&w, &x) in row.iter().zip(feat) {
                            z += w * f64::from(x);
                        }
                        let dz = (sigmoid_f64(z) - f64::from(target[mi])) * inv_nm;
                        g_b1[mi] += dz;
                        let grow = &mut g_w1[mi * d..(mi + 1) * d];
                        for (gw, &x) in grow.iter_mut().zip(feat) {
                            *gw += dz * f64::from(x);
                        }
                    }
                } else {
                    let mut pre = vec![0.0_f64; h];
                    let mut act = vec![0.0_f64; h];
                    for hi in 0..h {
                        let mut z = b1[hi];
                        let row = &w1[hi * d..(hi + 1) * d];
                        for (&w, &x) in row.iter().zip(feat) {
                            z += w * f64::from(x);
                        }
                        pre[hi] = z;
                        act[hi] = silu_f64(z);
                    }
                    let mut d_act = vec![0.0_f64; h];
                    for mi in 0..m {
                        let mut z = b2[mi];
                        let row = &w2[mi * h..(mi + 1) * h];
                        for (&w, &a) in row.iter().zip(&act) {
                            z += w * a;
                        }
                        let dz = (sigmoid_f64(z) - f64::from(target[mi])) * inv_nm;
                        g_b2[mi] += dz;
                        let grow2 = &mut g_w2[mi * h..(mi + 1) * h];
                        for hi in 0..h {
                            grow2[hi] += dz * act[hi];
                            d_act[hi] += dz * row[hi];
                        }
                    }
                    for hi in 0..h {
                        let d_pre = d_act[hi] * silu_grad_f64(pre[hi]);
                        g_b1[hi] += d_pre;
                        let grow1 = &mut g_w1[hi * d..(hi + 1) * d];
                        for (gw, &x) in grow1.iter_mut().zip(feat) {
                            *gw += d_pre * f64::from(x);
                        }
                    }
                }
            }

            let t = i32::try_from(step).unwrap_or(i32::MAX);
            let bc1 = 1.0 - 0.9_f64.powi(t);
            let bc2 = 1.0 - 0.999_f64.powi(t);
            adamw_update(&mut w1, &g_w1, &mut m_w1, &mut v_w1, lr, wd, bc1, bc2);
            adamw_update(&mut b1, &g_b1, &mut m_b1, &mut v_b1, lr, 0.0, bc1, bc2);
            if h > 0 {
                adamw_update(&mut w2, &g_w2, &mut m_w2, &mut v_w2, lr, wd, bc1, bc2);
                adamw_update(&mut b2, &g_b2, &mut m_b2, &mut v_b2, lr, 0.0, bc1, bc2);
            }
        }

        let mut router = Self {
            models,
            hidden_size: d,
            truncate_layers: cfg.truncate_layers,
            mlp_hidden: h,
            w1: w1.into_iter().map(|v| v as f32).collect(),
            b1: b1.into_iter().map(|v| v as f32).collect(),
            w2: w2.into_iter().map(|v| v as f32).collect(),
            b2: b2.into_iter().map(|v| v as f32).collect(),
            temperature: 1.0,
        };

        // Post-hoc 1D temperature calibration minimizing validation BCE
        if let (Some(vf), Some(vs)) = (val_features, val_scores)
            && !vf.is_empty()
            && vf.len() == vs.len()
        {
            router.calibrate_temperature(vf, vs);
        }
        Ok(router)
    }

    fn raw_logits(&self, feat: &[f32]) -> Vec<f64> {
        let d = self.hidden_size;
        let m = self.models.len();
        let h = self.mlp_hidden;
        if h == 0 {
            let mut out = vec![0.0_f64; m];
            for (mi, slot) in out.iter_mut().enumerate() {
                let mut z = f64::from(self.b1[mi]);
                for (&w, &x) in self.w1[mi * d..(mi + 1) * d].iter().zip(feat) {
                    z += f64::from(w) * f64::from(x);
                }
                *slot = z;
            }
            out
        } else {
            let mut act = vec![0.0_f64; h];
            for (hi, slot) in act.iter_mut().enumerate() {
                let mut z = f64::from(self.b1[hi]);
                for (&w, &x) in self.w1[hi * d..(hi + 1) * d].iter().zip(feat) {
                    z += f64::from(w) * f64::from(x);
                }
                *slot = silu_f64(z);
            }
            let mut out = vec![0.0_f64; m];
            for (mi, slot) in out.iter_mut().enumerate() {
                let mut z = f64::from(self.b2[mi]);
                for (&w, &a) in self.w2[mi * h..(mi + 1) * h].iter().zip(&act) {
                    z += f64::from(w) * a;
                }
                *slot = z;
            }
            out
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn calibrate_temperature(&mut self, val_features: &[Vec<f32>], val_scores: &[Vec<f32>]) {
        let cached_logits: Vec<Vec<f64>> =
            val_features.iter().map(|f| self.raw_logits(f)).collect();
        let mut best_t = 1.0_f64;
        let mut best_loss = f64::INFINITY;
        // Grid search in log-space [0.25, 4.0] (41 points, exact & guaranteed convex optimum)
        for i in 0..=40 {
            let log_t = -1.386_294 + (2.772_589 * f64::from(i) / 40.0);
            let t = log_t.exp();
            let mut loss = 0.0_f64;
            let mut cnt = 0_usize;
            for (logits, scores) in cached_logits.iter().zip(val_scores) {
                for (&z, &y) in logits.iter().zip(scores) {
                    let p = sigmoid_f64(z / t).clamp(1e-7, 1.0 - 1e-7);
                    let yf = f64::from(y);
                    loss -= yf * p.ln() + (1.0 - yf) * (1.0 - p).ln();
                    cnt += 1;
                }
            }
            let mean = loss / (cnt.max(1) as f64);
            if mean < best_loss {
                best_loss = mean;
                best_t = t;
            }
        }
        self.temperature = best_t as f32;
    }

    /// Predicts calibrated success probabilities and picks $\arg\max_m (p_m(x) - \lambda \cdot
    /// c_m)$.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::InvalidInput`] on feature length mismatch or negative `lambda`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn route(&self, feat: &[f32], lambda: f32) -> Result<RouterPrediction> {
        if feat.len() != self.hidden_size {
            return Err(LmTrainError::InvalidInput(format!(
                "feature len ({}) != hidden_size ({})",
                feat.len(),
                self.hidden_size
            )));
        }
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(LmTrainError::InvalidInput(format!(
                "lambda must be finite and >= 0, got {lambda}"
            )));
        }
        let inv_t = 1.0 / f64::from(self.temperature).max(1e-4);
        let logits = self.raw_logits(feat);
        let mut probs = Vec::with_capacity(self.models.len());
        let mut utils = Vec::with_capacity(self.models.len());
        let mut best_idx = 0_usize;
        let mut best_u = f64::NEG_INFINITY;
        for (i, (&z, spec)) in logits.iter().zip(&self.models).enumerate() {
            let p = sigmoid_f64(z * inv_t);
            let u = p - f64::from(lambda) * f64::from(spec.cost);
            if u > best_u {
                best_u = u;
                best_idx = i;
            }
            probs.push(p as f32);
            utils.push(u as f32);
        }
        Ok(RouterPrediction {
            selected_index: best_idx,
            selected_model: self.models[best_idx].name.clone(),
            probabilities: probs,
            utilities: utils,
        })
    }

    /// Evaluates BCE, ECE, quality, cost, and utility top-1 accuracy on `(features, scores)` at
    /// cost-tradeoff `lambda`.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::route`] validation errors.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn evaluate(
        &self,
        features: &[Vec<f32>],
        scores: &[Vec<f32>],
        lambda: f32,
    ) -> Result<RouterEvalMetrics> {
        if features.is_empty() || features.len() != scores.len() {
            return Err(LmTrainError::InvalidInput(
                "evaluation features and scores must be non-empty and equal length".to_owned(),
            ));
        }
        let mut bce_sum = 0.0_f64;
        let mut pair_cnt = 0_usize;
        let mut qual_sum = 0.0_f64;
        let mut oracle_sum = 0.0_f64;
        let mut cost_sum = 0.0_f64;
        let mut top1_hits = 0_usize;

        let mut bin_cnt = [0_usize; 10];
        let mut bin_conf = [0.0_f64; 10];
        let mut bin_acc = [0.0_f64; 10];

        for (feat, sc) in features.iter().zip(scores) {
            let pred = self.route(feat, lambda)?;
            qual_sum += f64::from(sc[pred.selected_index]);
            cost_sum += f64::from(self.models[pred.selected_index].cost);

            let mut best_true_q = f64::NEG_INFINITY;
            let mut best_true_u = f64::NEG_INFINITY;
            let mut best_true_u_idx = 0_usize;
            for (i, (&p, &y)) in pred.probabilities.iter().zip(sc).enumerate() {
                let pf = f64::from(p).clamp(1e-7, 1.0 - 1e-7);
                let yf = f64::from(y);
                bce_sum -= yf * pf.ln() + (1.0 - yf) * (1.0 - pf).ln();
                pair_cnt += 1;
                let bin = ((pf * 10.0) as usize).min(9);
                bin_cnt[bin] += 1;
                bin_conf[bin] += pf;
                bin_acc[bin] += yf;

                if yf > best_true_q {
                    best_true_q = yf;
                }
                let true_u = yf - f64::from(lambda) * f64::from(self.models[i].cost);
                if true_u > best_true_u {
                    best_true_u = true_u;
                    best_true_u_idx = i;
                }
            }
            oracle_sum += best_true_q;
            if pred.selected_index == best_true_u_idx {
                top1_hits += 1;
            }
        }

        let mut ece = 0.0_f64;
        for b in 0..10 {
            if bin_cnt[b] > 0 {
                let n = bin_cnt[b] as f64;
                ece +=
                    (n / (pair_cnt.max(1) as f64)) * ((bin_conf[b] / n) - (bin_acc[b] / n)).abs();
            }
        }
        let n_q = features.len() as f64;
        Ok(RouterEvalMetrics {
            bce_loss: bce_sum / (pair_cnt.max(1) as f64),
            ece,
            mean_quality: qual_sum / n_q,
            oracle_quality: oracle_sum / n_q,
            mean_cost: cost_sum / n_q,
            utility_top1_accuracy: (top1_hits as f64) / n_q,
        })
    }

    /// Atomically exports this calibrated router (`router.safetensors` + `router_config.json`)
    /// with BLAKE3 integrity verification.
    ///
    /// # Errors
    ///
    /// Propagates serialization or filesystem errors.
    pub fn save(&self, out_dir: &Path) -> Result<()> {
        let to_bytes = |v: &[f32]| -> Vec<u8> {
            let mut b = Vec::with_capacity(v.len() * 4);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let w1_b = to_bytes(&self.w1);
        let b1_b = to_bytes(&self.b1);
        let w2_b = to_bytes(&self.w2);
        let b2_b = to_bytes(&self.b2);

        let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
        let w1_shape = if self.mlp_hidden == 0 {
            vec![self.models.len(), self.hidden_size]
        } else {
            vec![self.mlp_hidden, self.hidden_size]
        };
        views.insert(
            "w1".to_owned(),
            TensorView::new(StDtype::F32, w1_shape, &w1_b).map_err(|e| LmTrainError::Weight {
                name: "w1".to_owned(),
                reason: e.to_string(),
            })?,
        );
        views.insert(
            "b1".to_owned(),
            TensorView::new(StDtype::F32, vec![self.b1.len()], &b1_b).map_err(|e| {
                LmTrainError::Weight {
                    name: "b1".to_owned(),
                    reason: e.to_string(),
                }
            })?,
        );
        if self.mlp_hidden > 0 {
            views.insert(
                "w2".to_owned(),
                TensorView::new(
                    StDtype::F32,
                    vec![self.models.len(), self.mlp_hidden],
                    &w2_b,
                )
                .map_err(|e| LmTrainError::Weight {
                    name: "w2".to_owned(),
                    reason: e.to_string(),
                })?,
            );
            views.insert(
                "b2".to_owned(),
                TensorView::new(StDtype::F32, vec![self.b2.len()], &b2_b).map_err(|e| {
                    LmTrainError::Weight {
                        name: "b2".to_owned(),
                        reason: e.to_string(),
                    }
                })?,
            );
        }
        let st_bytes = safetensors::serialize(&views, None).map_err(|e| LmTrainError::Weight {
            name: "router.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let blake3_hex = blake3::hash(&st_bytes).to_hex().to_string();
        let meta = serde_json::json!({
            "schema": "tensa.model_router/1",
            "models": self.models,
            "hiddenSize": self.hidden_size,
            "truncateLayers": self.truncate_layers,
            "mlpHidden": self.mlp_hidden,
            "temperature": self.temperature,
            "weightsBlake3": blake3_hex,
        });
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;
        write_atomic_dir(
            out_dir,
            &[
                ("router.safetensors", &st_bytes),
                ("router_config.json", &meta_bytes),
            ],
        )
    }

    /// Loads a previously saved [`ModelRouter`] directory, verifying its BLAKE3 checksum.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError`] on missing files, checksum mismatch, or corrupt tensors.
    #[allow(clippy::disallowed_methods)]
    pub fn load(dir: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Meta {
            schema: String,
            models: Vec<RouterSpec>,
            hidden_size: usize,
            truncate_layers: usize,
            mlp_hidden: usize,
            temperature: f32,
            weights_blake3: String,
        }
        let meta_text = std::fs::read_to_string(dir.join("router_config.json"))?;
        let meta: Meta = serde_json::from_str(&meta_text)?;
        if meta.schema != "tensa.model_router/1" {
            return Err(LmTrainError::Config(format!(
                "unsupported router schema `{}`",
                meta.schema
            )));
        }
        let st_bytes = std::fs::read(dir.join("router.safetensors"))?;
        let actual = blake3::hash(&st_bytes).to_hex().to_string();
        if actual != meta.weights_blake3 {
            return Err(LmTrainError::Weight {
                name: "router.safetensors".to_owned(),
                reason: format!(
                    "BLAKE3 checksum mismatch: expected {}, got {actual}",
                    meta.weights_blake3
                ),
            });
        }
        let st = SafeTensors::deserialize(&st_bytes).map_err(|e| LmTrainError::Weight {
            name: "router.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        let read_f32 = |name: &str| -> Result<Vec<f32>> {
            let t = st.tensor(name).map_err(|e| LmTrainError::Weight {
                name: name.to_owned(),
                reason: e.to_string(),
            })?;
            if t.dtype() != StDtype::F32 {
                return Err(LmTrainError::Weight {
                    name: name.to_owned(),
                    reason: "expected F32 tensor".to_owned(),
                });
            }
            Ok(t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        };
        let w1 = read_f32("w1")?;
        let b1 = read_f32("b1")?;
        let (w2, b2) = if meta.mlp_hidden > 0 {
            (read_f32("w2")?, read_f32("b2")?)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok(Self {
            models: meta.models,
            hidden_size: meta.hidden_size,
            truncate_layers: meta.truncate_layers,
            mlp_hidden: meta.mlp_hidden,
            w1,
            b1,
            w2,
            b2,
            temperature: meta.temperature,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_update(
    params: &mut [f64],
    grads: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    wd: f64,
    bc1: f64,
    bc2: f64,
) {
    for (((p, &g), mi), vi) in params
        .iter_mut()
        .zip(grads)
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        *mi = 0.9 * *mi + 0.1 * g;
        *vi = 0.999 * *vi + 0.001 * g * g;
        let m_hat = *mi / bc1;
        let v_hat = *vi / bc2;
        *p -= lr * (m_hat / (v_hat.sqrt() + 1e-8) + wd * *p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_learn_cost_aware_pareto_routing_and_roundtrip_with_blake3() {
        let models = vec![
            RouterSpec {
                name: "cheap-1.5b".to_owned(),
                cost: 0.1,
            },
            RouterSpec {
                name: "strong-32b".to_owned(),
                cost: 1.0,
            },
        ];
        // Synthetic linearly separable easy (axis 0 > 0: both succeed) vs hard (axis 0 < 0: only
        // strong succeeds)
        let mut feats = Vec::new();
        let mut scores = Vec::new();
        for i in 0..40 {
            let easy = i % 2 == 0;
            let mut f = vec![0.0_f32; 16];
            f[0] = if easy { 0.9 } else { -0.9 };
            f[1] = if easy { 0.4 } else { -0.4 };
            feats.push(f);
            scores.push(if easy {
                vec![0.95, 0.96]
            } else {
                vec![0.05, 0.95]
            });
        }

        let cfg = ModelRouterConfig {
            truncate_layers: 8,
            mlp_hidden: 32,
            epochs: 250,
            lr: 1e-2,
            weight_decay: 1e-3,
            seed: 7,
        };
        let router = ModelRouter::fit(models, &feats, &scores, Some(&feats), Some(&scores), &cfg)
            .expect("fit router");

        // At lambda=0.2, easy query picks cheap-1.5b (0.95 - 0.02 > 0.96 - 0.20), hard picks
        // strong-32b!
        let pred_easy = router.route(&feats[0], 0.2).expect("easy");
        let pred_hard = router.route(&feats[1], 0.2).expect("hard");
        assert_eq!(pred_easy.selected_model, "cheap-1.5b");
        assert_eq!(pred_hard.selected_model, "strong-32b");

        let ev = router.evaluate(&feats, &scores, 0.2).expect("eval");
        assert!(ev.utility_top1_accuracy > 0.95);
        assert!(ev.ece < 0.10);

        let tmp = tempfile::tempdir().expect("tmp");
        router.save(tmp.path()).expect("save");
        let reloaded = ModelRouter::load(tmp.path()).expect("load");
        let pred_after = reloaded.route(&feats[1], 0.2).expect("reload route");
        assert_eq!(pred_after.selected_model, "strong-32b");
    }
}

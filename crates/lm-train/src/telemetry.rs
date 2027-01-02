//! Structured training telemetry (`metrics.jsonl`), automatic Hugging Face Model Card generation
//! (`README.md` + `train_config.json`), and real-time RL / DPO collapse watchdogs.
#![forbid(unsafe_code)]

use std::{
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use tensa_core::{Backend, DeviceKind};

use crate::{
    config::CausalLmConfig, error::Result, fp8_delayed::Fp8StepTelemetry, job::BeforeAfterSample,
    step_graph::StepGraphStats,
};

/// Device peak hardware compute and memory-bandwidth envelope used to compute MFU % and HBM
/// bandwidth utilization %.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareComputeEnvelope {
    /// Peak dense BF16 Tensor Core / Matrix throughput in TFLOP/s.
    pub peak_bf16_tflops: f64,
    /// Peak device HBM / unified memory bandwidth in GB/s.
    pub peak_hbm_gbps: f64,
}

impl HardwareComputeEnvelope {
    /// Infers a realistic peak BF16 TFLOP/s and memory bandwidth envelope from `backend`'s
    /// reported device capabilities (`DeviceKind`, compute capability, compute units, wide die).
    #[must_use]
    pub fn from_backend<B: Backend>(backend: &B) -> Self {
        let caps = backend.caps();
        let cus = caps.compute_units;
        match caps.kind {
            DeviceKind::Cuda => match caps.compute_capability {
                Some((major, _)) if major >= 10 => {
                    // Blackwell: B200/B100 (>= 140 SMs) vs RTX 5090 / RTX PRO 6000 / G4
                    if cus >= 140 {
                        Self {
                            peak_bf16_tflops: 2250.0,
                            peak_hbm_gbps: 8000.0,
                        }
                    } else if cus >= 100 {
                        Self {
                            peak_bf16_tflops: 500.0,
                            peak_hbm_gbps: 1792.0,
                        }
                    } else {
                        Self {
                            peak_bf16_tflops: 360.0,
                            peak_hbm_gbps: 1200.0,
                        }
                    }
                }
                Some((9, _)) => Self {
                    // Hopper H100 / H200
                    peak_bf16_tflops: 989.0,
                    peak_hbm_gbps: 3350.0,
                },
                Some((8, 9)) => {
                    // Ada Lovelace: RTX 4090 / L40S (>= 120 SMs) vs L4 (~58 SMs)
                    if cus >= 120 {
                        Self {
                            peak_bf16_tflops: 330.0,
                            peak_hbm_gbps: 1008.0,
                        }
                    } else {
                        Self {
                            peak_bf16_tflops: 121.0,
                            peak_hbm_gbps: 300.0,
                        }
                    }
                }
                Some((8, 0)) => Self {
                    // Ampere A100
                    peak_bf16_tflops: 312.0,
                    peak_hbm_gbps: 2039.0,
                },
                Some((7, 5)) => Self {
                    // Turing T4
                    peak_bf16_tflops: 65.0,
                    peak_hbm_gbps: 300.0,
                },
                _ => {
                    if caps.is_wide_gpu {
                        Self {
                            peak_bf16_tflops: 312.0,
                            peak_hbm_gbps: 1555.0,
                        }
                    } else {
                        Self {
                            peak_bf16_tflops: 121.0,
                            peak_hbm_gbps: 360.0,
                        }
                    }
                }
            },
            DeviceKind::Metal => {
                if cus >= 60 {
                    Self {
                        peak_bf16_tflops: 54.0,
                        peak_hbm_gbps: 800.0,
                    }
                } else if caps.is_wide_gpu || cus >= 30 {
                    Self {
                        peak_bf16_tflops: 27.0,
                        peak_hbm_gbps: 400.0,
                    }
                } else if cus >= 14 {
                    Self {
                        peak_bf16_tflops: 14.0,
                        peak_hbm_gbps: 200.0,
                    }
                } else {
                    Self {
                        peak_bf16_tflops: 8.0,
                        peak_hbm_gbps: 100.0,
                    }
                }
            }
            DeviceKind::Cpu => Self {
                peak_bf16_tflops: 1.0,
                peak_hbm_gbps: 80.0,
            },
        }
    }
}

/// Real per-step efficiency telemetry derived from actual packed tokens, sequence lengths, model
/// geometry, and measured wall-clock step duration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StepComputeTelemetry {
    /// Real non-padding tokens processed in this step.
    pub active_tokens: usize,
    /// Total allocated token slots (including bin/bucket padding) processed in this step.
    pub allocated_tokens: usize,
    /// Fraction of non-padding tokens (`active_tokens / allocated_tokens`) in `[0.0, 1.0]`.
    pub effective_token_ratio: f64,
    /// Estimated achieved compute throughput in TFLOP/s.
    pub achieved_tflops: f64,
    /// Estimated Model FLOPs Utilization (MFU %) against the hardware BF16 peak.
    pub estimated_mfu_pct: f64,
    /// Estimated achieved memory bandwidth in GB/s.
    pub achieved_hbm_gbps: f64,
    /// Estimated HBM / unified memory bandwidth utilization (%) against peak.
    pub estimated_hbm_bw_pct: f64,
    /// Distinct live captured seqlen buckets resident in `TrainStepGraph`.
    #[serde(default)]
    pub cached_buckets: usize,
    /// Cumulative steady-state cache hits on captured seqlen buckets.
    #[serde(default)]
    pub bucket_hits: u64,
    /// Cumulative cache misses on seqlen buckets (warmup + capture).
    #[serde(default)]
    pub bucket_misses: u64,
    /// Cumulative gradient-accumulation CUDA Graph replays (`AccumZeroGrad` / `AccumMicroStep` /
    /// `AccumOptimizerStep`).
    #[serde(default)]
    pub accum_graph_replays: u64,
}

impl StepComputeTelemetry {
    /// Attaches multi-bucket & gradient-accumulation [`StepGraphStats`] counters to this
    /// telemetry snapshot.
    #[must_use]
    pub const fn with_step_graph_stats(mut self, stats: StepGraphStats) -> Self {
        self.cached_buckets = stats.cached_buckets;
        self.bucket_hits = stats.bucket_hits;
        self.bucket_misses = stats.bucket_misses;
        self.accum_graph_replays = stats.accum_graph_replays;
        self
    }
}

/// Computes exact per-step packing efficiency (`effective_token_ratio`), estimated MFU %, and
/// estimated HBM bandwidth utilization % for a dense Causal LM training step.
///
/// Accounts for:
/// - Exact non-embedding transformer projection FLOPs (`6 * N * T` for Full-FT, `4 * N_base * T + 6
///   * N_lora * T` for LoRA where base weights skip dW GEMMs) plus exact varlen attention quadratic
///   FLOPs `12 * L * H * D_h * sum(s_i^2)` (with optional activation-checkpointing recomputation
///   overhead when `activation_checkpointing == true`).
/// - HBM byte traffic covering weight reads (fwd + bwd + optional remat), activation traffic, and
///   trainable-parameter optimizer update traffic.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub fn estimate_step_compute_telemetry(
    cfg: &CausalLmConfig,
    seg_lens: &[usize],
    allocated_tokens: usize,
    step_secs: f64,
    envelope: HardwareComputeEnvelope,
    is_lora: bool,
    trainable_params: usize,
    base_weight_bytes: usize,
    activation_checkpointing: bool,
) -> StepComputeTelemetry {
    let active_tokens: usize = seg_lens.iter().sum();
    let alloc = allocated_tokens.max(active_tokens);
    let effective_token_ratio = if alloc == 0 {
        0.0
    } else {
        ((active_tokens as f64) / (alloc as f64)).clamp(0.0, 1.0)
    };
    let secs = step_secs.max(1e-9);

    let d = cfg.hidden_size as f64;
    let q_dim = cfg.q_dim() as f64;
    let kv_dim = cfg.kv_dim() as f64;
    let inter = cfg.intermediate_size as f64;
    let l = cfg.num_hidden_layers as f64;
    let v = cfg.vocab_size as f64;

    // Non-embedding dense projection parameter count per layer + lm_head.
    let layer_proj_params = d * q_dim + 2.0 * d * kv_dim + q_dim * d + 3.0 * d * inter;
    let non_embed_params = l * layer_proj_params + v * d;

    // Forward = 2*N*T, backward dX = 2*N*T, backward dW = 2*N*T (+ 2*N*T if rematerialized).
    let base_flop_mult = match (is_lora, activation_checkpointing) {
        (true, true) => 6.0,  // fwd + remat + dX (base skips dW)
        (true, false) => 4.0, // fwd + dX
        (false, true) => 8.0, // fwd + remat + dX + dW
        (false, false) => 6.0,
    };
    let t = active_tokens as f64;
    let proj_flops = base_flop_mult * non_embed_params * t
        + if is_lora {
            6.0 * (trainable_params as f64) * t
        } else {
            0.0
        };
    // Exact varlen causal attention FLOPs: ~2*s_i^2*H*D_h per pass (fwd + bwd ~3x, remat ~4x).
    let sum_sq: f64 = seg_lens.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let attn_mult = if activation_checkpointing { 8.0 } else { 6.0 };
    let attn_flops =
        attn_mult * l * (cfg.num_attention_heads as f64) * (cfg.head_dim as f64) * sum_sq;
    let total_flops = proj_flops + attn_flops;

    let achieved_tflops = (total_flops / secs) / 1.0e12;
    let estimated_mfu_pct = if envelope.peak_bf16_tflops > 0.0 {
        ((achieved_tflops / envelope.peak_bf16_tflops) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    // HBM traffic: weight reads (fwd + bwd + optional remat), activation R/W (~16*L*D*T*2 B),
    // and optimizer state update (~16 B/param for FP32 AdamW read+write).
    let weight_passes = if activation_checkpointing { 3.0 } else { 2.0 };
    let weight_bytes = weight_passes * (base_weight_bytes as f64);
    let act_bytes = 32.0 * l * d * (alloc as f64);
    let optim_bytes = 16.0 * (trainable_params as f64);
    let total_bytes = weight_bytes + act_bytes + optim_bytes;
    let achieved_hbm_gbps = (total_bytes / secs) / 1.0e9;
    let estimated_hbm_bw_pct = if envelope.peak_hbm_gbps > 0.0 {
        ((achieved_hbm_gbps / envelope.peak_hbm_gbps) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    StepComputeTelemetry {
        active_tokens,
        allocated_tokens: alloc,
        effective_token_ratio,
        achieved_tflops,
        estimated_mfu_pct,
        achieved_hbm_gbps,
        estimated_hbm_bw_pct,
        cached_buckets: 0,
        bucket_hits: 0,
        bucket_misses: 0,
        accum_graph_replays: 0,
    }
}

/// One structured telemetry record appended to `<out_dir>/metrics.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricRecord {
    /// Unix timestamp in milliseconds.
    pub ts_ms: u64,
    /// Global optimizer step.
    pub step: u64,
    /// 1-based epoch index.
    pub epoch: usize,
    /// Record phase (`"train"`, `"eval"`, `"dpo"`, `"grpo"`).
    pub phase: String,
    /// Mean negative log-likelihood / loss (if applicable).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
    /// Active learning rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lr: Option<f32>,
    /// Global gradient L2 norm.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_norm: Option<f64>,
    /// Measured throughput in tokens/sec.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f64>,
    /// Mean reward (GRPO / RLOO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_mean: Option<f64>,
    /// Preference reward margin `chosen - rejected` (DPO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_margin: Option<f64>,
    /// Mean KL divergence to reference policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kl: Option<f64>,
    /// Mean policy entropy in nats.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entropy: Option<f64>,
    /// Mean generated completion length in tokens (GRPO).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_gen_len: Option<f64>,
    /// Effective non-padding token ratio (`active_tokens / allocated_tokens`, `[0.0, 1.0]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_token_ratio: Option<f64>,
    /// Estimated Model FLOPs Utilization (`0.0..=100.0` %).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_mfu_pct: Option<f64>,
    /// Estimated HBM / unified memory bandwidth utilization (`0.0..=100.0` %).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_hbm_bw_pct: Option<f64>,
    /// Cumulative whole-step CUDA Graph captures as of this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graph_captures: Option<u64>,
    /// Cumulative whole-step CUDA Graph replays as of this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graph_replays: Option<u64>,
    /// Distinct live captured seqlen buckets resident in `TrainStepGraph`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graph_cached_buckets: Option<usize>,
    /// Cumulative steady-state cache hits on captured seqlen buckets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graph_bucket_hits: Option<u64>,
    /// Cumulative cache misses on seqlen buckets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graph_bucket_misses: Option<u64>,
    /// Cumulative gradient-accumulation CUDA Graph replays.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_graph_accum_replays: Option<u64>,
    /// Exact base-model VRAM saved in MiB via `SharedBaseModelBridge` weight sharing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_base_vram_saved_mb: Option<f64>,
    /// Cumulative automatic KV-cache revision invalidations across LoRA updates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_invalidations: Option<u64>,
    /// Completed `RolloutPhase -> TrainPhase` cycles on `SharedBaseModelBridge`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout_train_cycles: Option<u64>,
    /// Cumulative native SM89+ hardware FP8 Tensor Core GEMMs executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8_gemms: Option<u64>,
    /// Cumulative deterministic emulated FP8 GEMMs executed (SM80 / Metal / CPU).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8_emulated_gemms: Option<u64>,
    /// Cumulative FP8 overflow / circuit-breaker fallback count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8_overflow_count: Option<u64>,
    /// Maximum finite `amax` observed across tracked FP8 projections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8_amax_max: Option<f32>,
    /// Any health warnings triggered on this step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

impl MetricRecord {
    /// Creates a new record stamped with the current Unix time.
    #[must_use]
    pub fn new(step: u64, epoch: usize, phase: impl Into<String>) -> Self {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        Self {
            ts_ms,
            step,
            epoch,
            phase: phase.into(),
            nll: None,
            lr: None,
            grad_norm: None,
            tok_per_sec: None,
            reward_mean: None,
            reward_margin: None,
            kl: None,
            entropy: None,
            mean_gen_len: None,
            effective_token_ratio: None,
            estimated_mfu_pct: None,
            estimated_hbm_bw_pct: None,
            cuda_graph_captures: None,
            cuda_graph_replays: None,
            cuda_graph_cached_buckets: None,
            cuda_graph_bucket_hits: None,
            cuda_graph_bucket_misses: None,
            cuda_graph_accum_replays: None,
            shared_base_vram_saved_mb: None,
            kv_invalidations: None,
            rollout_train_cycles: None,
            fp8_gemms: None,
            fp8_emulated_gemms: None,
            fp8_overflow_count: None,
            fp8_amax_max: None,
            warnings: Vec::new(),
        }
    }

    /// Populates live FP8 telemetry fields from an [`Fp8StepTelemetry`] snapshot.
    pub fn apply_fp8_telemetry(&mut self, fp8: Fp8StepTelemetry) {
        self.fp8_gemms = Some(fp8.fp8_gemms);
        self.fp8_emulated_gemms = Some(fp8.fp8_emulated_gemms);
        self.fp8_overflow_count = Some(fp8.fp8_overflow_count);
        self.fp8_amax_max = fp8.fp8_amax_max;
    }
}

/// Append-only line-buffered JSONL writer for `<out_dir>/metrics.jsonl`.
#[derive(Debug)]
pub struct MetricsWriter {
    path: PathBuf,
}

impl MetricsWriter {
    /// Creates parent directories and initializes a fresh `<out_dir>/metrics.jsonl` path.
    ///
    /// # Errors
    ///
    /// Propagates filesystem directory-creation errors.
    #[allow(clippy::disallowed_methods)]
    pub fn create(out_dir: &Path) -> Result<Self> {
        fs::create_dir_all(out_dir)?;
        let path = out_dir.join("metrics.jsonl");
        fs::write(&path, "")?;
        Ok(Self { path })
    }

    /// Appends one serialized [`MetricRecord`] line and flushes immediately.
    ///
    /// # Errors
    ///
    /// Propagates serialization or filesystem I/O errors.
    #[allow(clippy::disallowed_methods, clippy::disallowed_types)]
    pub fn append(&self, rec: &MetricRecord) -> Result<()> {
        let line = serde_json::to_string(rec)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(file, "{line}")?;
        file.flush()?;
        Ok(())
    }

    /// Path to the `metrics.jsonl` file on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Snapshots current `metrics.jsonl` bytes before an atomic directory replacement
    /// (`export_peft` / `write_atomic_dir`).
    #[must_use]
    #[allow(clippy::disallowed_methods)]
    pub fn snapshot_bytes(&self) -> Option<Vec<u8>> {
        fs::read(&self.path).ok()
    }

    /// Restores previously snapshotted `metrics.jsonl` bytes after `export_peft` atomically
    /// replaces `out_dir`.
    ///
    /// # Errors
    ///
    /// Propagates filesystem write errors.
    #[allow(clippy::disallowed_methods)]
    pub fn restore_bytes(&self, bytes: &[u8]) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&self.path, bytes)?;
        Ok(())
    }
}

/// Real-time stability watchdog for GRPO / RLOO and DPO runs.
///
/// Detects the four most common silent RL/DPO failure modes:
/// 1. **KL divergence spike** (`kl > kl_warn_threshold`)
/// 2. **Policy entropy collapse** (`entropy < entropy_floor`)
/// 3. **Generation length saturation** (`mean_gen_len >= 0.95 * max_new_tokens` for 3+ steps)
/// 4. **DPO preference inversion** (`reward_margin < 0.0` for 3+ consecutive steps)
#[derive(Debug, Clone)]
pub struct RlCollapseMonitor {
    /// Warning threshold for mean KL divergence.
    pub kl_warn_threshold: f64,
    /// Floor below which policy entropy is flagged as collapsed.
    pub entropy_floor: f64,
    /// Rollout token cap used to detect length saturation.
    pub max_new_tokens: usize,
    saturated_streak: usize,
    neg_margin_streak: usize,
}

impl RlCollapseMonitor {
    /// Creates a watchdog with sensible production defaults (`kl > 0.5`, `entropy < 0.05`).
    #[must_use]
    pub const fn new(max_new_tokens: usize) -> Self {
        Self {
            kl_warn_threshold: 0.5,
            entropy_floor: 0.05,
            max_new_tokens,
            saturated_streak: 0,
            neg_margin_streak: 0,
        }
    }

    /// Audits one generative GRPO / RLOO optimizer step and returns any actionable warnings.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn check_grpo(&mut self, kl: f64, entropy: f64, mean_gen_len: f64) -> Vec<String> {
        let mut warnings = Vec::new();
        if kl.is_finite() && kl.abs() > self.kl_warn_threshold {
            warnings.push(format!(
                "KL divergence spike ({kl:.3} > {:.2}) — consider lowering --lr or increasing \
                 --kl-coef",
                self.kl_warn_threshold
            ));
        }
        if entropy.is_finite() && entropy < self.entropy_floor {
            warnings.push(format!(
                "Policy entropy collapsed ({entropy:.4} < {:.2}) — outputs may become repetitive; \
                 lower --lr or raise --temperature",
                self.entropy_floor
            ));
        }
        if self.max_new_tokens > 0 && mean_gen_len >= (self.max_new_tokens as f64) * 0.95 {
            self.saturated_streak += 1;
            if self.saturated_streak >= 3 {
                warnings.push(format!(
                    "Rollouts saturated --max-new-tokens ({mean_gen_len:.1}/{}) for {} steps — \
                     check for verbosity hacking or raise --max-new-tokens",
                    self.max_new_tokens, self.saturated_streak
                ));
            }
        } else {
            self.saturated_streak = 0;
        }
        warnings
    }

    /// Audits one DPO optimizer step and returns any actionable warnings.
    #[must_use]
    pub fn check_dpo(&mut self, reward_margin: f64) -> Vec<String> {
        let mut warnings = Vec::new();
        if reward_margin.is_finite() && reward_margin < 0.0 {
            self.neg_margin_streak += 1;
            if self.neg_margin_streak >= 3 {
                warnings.push(format!(
                    "DPO reward margin stayed negative ({reward_margin:.3}) for {} consecutive \
                     steps — check chosen/rejected labels or lower --lr",
                    self.neg_margin_streak
                ));
            }
        } else {
            self.neg_margin_streak = 0;
        }
        warnings
    }
}

/// Metadata used to render a standard Hugging Face Hub `README.md` Model Card alongside the
/// exported PEFT adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCardSpec {
    /// Training algorithm (`"sft"`, `"dpo"`, `"grpo"`).
    pub mode: String,
    /// Base model ID or architecture string.
    pub base_model: String,
    /// Quantization mode string (`"q4"`, `"q8"`, `"bf16"`).
    pub quant: String,
    /// LoRA rank `r`.
    pub rank: usize,
    /// LoRA alpha.
    pub alpha: f32,
    /// Completed epochs.
    pub epochs: usize,
    /// Completed optimizer steps.
    pub steps: u64,
    /// Peak learning rate.
    pub lr: f32,
    /// Number of training examples.
    pub train_examples: usize,
    /// Number of validation examples (`0` if none).
    pub val_examples: usize,
    /// Initial training NLL / loss.
    pub initial_loss: f64,
    /// Final training NLL / loss.
    pub final_loss: f64,
    /// Best held-out validation NLL (if evaluated).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_val_nll: Option<f64>,
    /// Total elapsed wall-clock seconds.
    pub elapsed_secs: f64,
    /// Optional Before vs After comparison samples.
    #[serde(default)]
    pub comparisons: Vec<BeforeAfterSample>,
}

/// Writes both a standard Hugging Face Hub Model Card (`<out_dir>/README.md`) with YAML
/// frontmatter and a machine-readable reproducibility snapshot (`<out_dir>/train_config.json`).
///
/// # Errors
///
/// Propagates filesystem write or JSON serialization errors.
#[allow(clippy::disallowed_methods)]
pub fn write_model_card(out_dir: &Path, spec: &ModelCardSpec) -> Result<()> {
    fs::create_dir_all(out_dir)?;

    // 1. Machine-readable reproducibility record
    let cfg_bytes = serde_json::to_vec_pretty(spec)?;
    fs::write(out_dir.join("train_config.json"), cfg_bytes)?;

    // 2. HuggingFace Hub YAML frontmatter + concise summary Model Card
    let mut md = String::new();
    let _ = writeln!(md, "---");
    let _ = writeln!(md, "library_name: peft");
    let _ = writeln!(md, "base_model: {}", spec.base_model);
    let _ = writeln!(md, "tags:");
    let _ = writeln!(md, "  - tensa");
    let _ = writeln!(md, "  - lora");
    let _ = writeln!(md, "  - {}", spec.mode);
    let _ = writeln!(md, "---\n");

    let _ = writeln!(
        md,
        "# Tensa Fine-Tuned LoRA Adapter ({})\n",
        spec.mode.to_uppercase()
    );
    let _ = writeln!(
        md,
        "Trained on a single GPU with zero Python using [`tensa`](https://github.com/tyrchen/tensa).\n"
    );

    let _ = writeln!(md, "## Training Summary\n");
    let _ = writeln!(md, "| Parameter | Value |");
    let _ = writeln!(md, "| :--- | :--- |");
    let _ = writeln!(md, "| Base model | `{}` |", spec.base_model);
    let _ = writeln!(md, "| Method | `{}` |", spec.mode);
    let _ = writeln!(md, "| Base quantization | `{}` |", spec.quant);
    let _ = writeln!(
        md,
        "| LoRA rank / alpha | `r={}`, `alpha={:.1}` |",
        spec.rank, spec.alpha
    );
    let _ = writeln!(md, "| Learning rate | `{:.2e}` |", spec.lr);
    let _ = writeln!(
        md,
        "| Examples | {} train / {} val |",
        spec.train_examples, spec.val_examples
    );
    let _ = writeln!(
        md,
        "| Epochs / Steps | {} epochs / {} steps |",
        spec.epochs, spec.steps
    );
    let _ = writeln!(
        md,
        "| Training loss | `{:.4}` -> `{:.4}` |",
        spec.initial_loss, spec.final_loss
    );
    if let Some(bv) = spec.best_val_nll {
        let _ = writeln!(
            md,
            "| Best validation NLL | `{bv:.4}` (ppl `{:.2}`) |",
            bv.exp()
        );
    }
    let _ = writeln!(md, "| Wall time | `{:.1}s` |\n", spec.elapsed_secs);

    if !spec.comparisons.is_empty() {
        let _ = writeln!(md, "## Before vs After (Held-Out Samples)\n");
        for (idx, c) in spec.comparisons.iter().enumerate() {
            let _ = writeln!(md, "### Sample {}\n", idx + 1);
            let _ = writeln!(md, "- **Prompt**: {}", c.prompt.replace('\n', " "));
            let _ = writeln!(md, "- **Expected**: {}", c.expected.replace('\n', " "));
            let _ = writeln!(md, "- **Base**: {}", c.base_output.replace('\n', " "));
            let _ = writeln!(
                md,
                "- **Fine-tuned**: {}\n",
                c.tuned_output.replace('\n', " ")
            );
        }
    }

    let _ = writeln!(md, "## Quick Usage\n");
    let _ = writeln!(md, "```bash");
    let _ = writeln!(
        md,
        "tensa chat --lm-model {} --adapter . \"Your prompt here\"",
        spec.base_model
    );
    let _ = writeln!(
        md,
        "tensa serve --lm-model {} --lm-adapter tuned=.",
        spec.base_model
    );
    let _ = writeln!(md, "```");

    fs::write(out_dir.join("README.md"), md)?;
    // If the artifact directory was already cryptographically sealed (`tensa_artifact.json`),
    // re-hash the directory so `README.md`, `train_config.json`, `metrics.jsonl`, and
    // `eval_report.json` are registered cleanly (`clade:DES-563`).
    crate::artifact::reseal_artifact_files(out_dir)?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_write_metrics_jsonl_and_huggingface_model_card() {
        let dir = tempfile::tempdir().unwrap();
        let writer = MetricsWriter::create(dir.path()).unwrap();
        let mut rec = MetricRecord::new(1, 1, "train");
        rec.nll = Some(1.42);
        rec.lr = Some(3e-4);
        writer.append(&rec).unwrap();

        let lines = fs::read_to_string(writer.path()).unwrap();
        assert_eq!(lines.lines().count(), 1);
        assert!(lines.contains("\"nll\":1.42"));

        let spec = ModelCardSpec {
            mode: "sft".to_owned(),
            base_model: "Qwen/Qwen3-1.7B".to_owned(),
            quant: "q4".to_owned(),
            rank: 16,
            alpha: 32.0,
            epochs: 3,
            steps: 24,
            lr: 3e-4,
            train_examples: 90,
            val_examples: 10,
            initial_loss: 2.1,
            final_loss: 0.65,
            best_val_nll: Some(0.72),
            elapsed_secs: 18.4,
            comparisons: vec![BeforeAfterSample {
                prompt: "Hello".to_owned(),
                expected: "World".to_owned(),
                base_output: "Hi".to_owned(),
                tuned_output: "World".to_owned(),
            }],
        };
        write_model_card(dir.path(), &spec).unwrap();
        let readme = fs::read_to_string(dir.path().join("README.md")).unwrap();
        assert!(readme.starts_with("---\nlibrary_name: peft\nbase_model: Qwen/Qwen3-1.7B"));
        assert!(readme.contains("Before vs After"));
        assert!(dir.path().join("train_config.json").is_file());
    }

    #[test]
    fn test_should_trigger_rl_and_dpo_collapse_warnings() {
        let mut mon = RlCollapseMonitor::new(64);
        let w1 = mon.check_grpo(0.8, 0.01, 63.0);
        assert!(w1.iter().any(|w| w.contains("KL divergence spike")));
        assert!(w1.iter().any(|w| w.contains("entropy collapsed")));

        let _ = mon.check_grpo(0.05, 0.4, 62.0);
        let w3 = mon.check_grpo(0.05, 0.4, 63.5);
        assert!(w3.iter().any(|w| w.contains("saturated --max-new-tokens")));

        assert!(mon.check_dpo(-0.1).is_empty());
        assert!(mon.check_dpo(-0.2).is_empty());
        let dpo_w = mon.check_dpo(-0.3);
        assert!(
            dpo_w
                .iter()
                .any(|w| w.contains("DPO reward margin stayed negative"))
        );
    }
}

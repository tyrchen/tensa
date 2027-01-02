//! Declarative `train.yaml v2` unified multi-modal / full-FT / QAT / distillation / alignment
//! recipe schema with automatic silent `V1 -> V2` boundary migration (`clade:DES-545` §5.1,
//! `clade:PLAN-125` PR-2.2).
//!
//! Downstream trainers consume **only** [`TrainRecipeV2`]; legacy v1 YAML/JSON files (missing
//! `schemaVersion` or `schemaVersion: 1`) are transparently migrated at load time via
//! `TryFrom<TrainRecipeConfig> for TrainRecipeV2`.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    composable::{ParamGroupRule, QatRecipe},
    dus::DusSpec,
    error::{LmTrainError, Result},
    fp8_delayed::Fp8TrainConfig,
    recipe_config::TrainRecipeConfig,
};

/// Current declarative training recipe schema version (`2`).
pub const TRAIN_RECIPE_SCHEMA_VERSION: u32 = 2;

/// Training method selector covering all Tensa tracks (`clade:DES-545` §5.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainMethodV2 {
    /// Automatic method selection based on dataset inspection.
    #[default]
    Auto,
    /// Parameter-efficient LoRA / QLoRA SFT.
    SftLora,
    /// Weight-Decomposed Low-Rank Adaptation (`DoRA`) SFT.
    SftDora,
    /// Full-parameter BF16 fine-tuning / continued pre-training.
    FullFt,
    /// Full-parameter BF16 + Group-STE QAT fine-tuning.
    FullQat,
    /// Online/offline Top-K KL knowledge distillation.
    Distill,
    /// Direct Preference Optimization (standard / weighted / NLL-anchored).
    Dpo,
    /// Reference-free SimPO.
    Simpo,
    /// Reference-free ORPO.
    Orpo,
    /// Unpaired binary-feedback KTO.
    Kto,
    /// Generative RLOO / GRPO / Dr.GRPO.
    Grpo,
    /// Clipped PPO Actor-Critic.
    Ppo,
    /// Context Cartridge prefix distillation.
    Cartridge,
    /// Audio/ASR encoder+projector+decoder multi-modal fine-tuning.
    Asr,
    /// Bidirectional cross-encoder / listwise candidate reranker fine-tuning.
    Reranker,
    /// Vision-Language multi-modal fine-tuning.
    Vlm,
    /// Vision Diffusion / DiT / LoRA / Flow-Matching training.
    Diffusion,
    /// Audio Conditional Flow-Matching / TTS / Codec training.
    AudioCfm,
}

/// Per-submodule training policy for multimodal wrappers (`clade:DES-545` §4.4, §5.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubmodulePolicy {
    /// Freeze all parameters in this submodule.
    Freeze,
    /// Train LoRA adapters on this submodule.
    #[default]
    Lora,
    /// Train DoRA adapters on this submodule.
    Dora,
    /// Train full parameters with Group-STE QAT.
    Qat,
    /// Train full parameters in BF16/FP32.
    Full,
}

/// Model source, optional DUS expansion, and adapter/submodule settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct ModelSpecV2 {
    /// Base model preset, local checkpoint directory, or HuggingFace `owner/repo`.
    pub path: String,
    /// Optional architecture family hint (`"auto"` infers from `config.json`).
    pub family: String,
    /// Base weight quantization for PEFT (`"bf16"`, `"q4"`, `"q8"`).
    pub quant: String,
    /// Group size for base quantization (`32`, `64`, `128`).
    pub group_size: u32,
    /// LoRA / DoRA rank `r`.
    pub rank: usize,
    /// Optional LoRA / DoRA alpha (defaults to `2 * rank`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f32>,
    /// LoRA+ B-matrix LR multiplier.
    pub lora_plus: f32,
    /// Adapter target modules (`"all"`, `"attn"`, `"mlp"`, or comma-separated list).
    pub targets: String,
    /// Optional Zero-Init Depth Up-Scaling (`DUS`) layer interpolation spec.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dus: Option<DusSpec>,
    /// Per-submodule training policies (e.g., `audio_tower: lora`, `projector: full`, `llm:
    /// freeze`).
    pub submodules: BTreeMap<String, SubmodulePolicy>,
    /// Optional warm-start PEFT adapter directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub init_adapter: Option<PathBuf>,
    /// Optional backbone layer count cap (e.g., truncated bidirectional reranker depth).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_layers: Option<usize>,
}

impl Default for ModelSpecV2 {
    fn default() -> Self {
        Self {
            path: "qwen3-1.7b".to_owned(),
            family: "auto".to_owned(),
            quant: "bf16".to_owned(),
            group_size: 64,
            rank: 16,
            alpha: None,
            lora_plus: 4.0,
            targets: "all".to_owned(),
            dus: None,
            submodules: BTreeMap::new(),
            init_adapter: None,
            num_layers: None,
        }
    }
}

/// Precision, FP8 scaling, and Group-STE QAT settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct PrecisionSpecV2 {
    /// Compute dtype (`"bf16"`, `"fp16"`, `"fp8"`, `"fp8_e4m3"`, `"mxfp8"`, `"nvfp4"`, `"f32"`).
    pub dtype: String,
    /// FP8 delayed-scaling amax history window length (`>= 1`).
    pub fp8_amax_history: usize,
    /// Optional detailed Delayed-Scaling FP8 configuration (`amax_history_len`, `margin`,
    /// `first_last_bf16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8: Option<Fp8TrainConfig>,
    /// Optional per-module Group-STE QAT recipe.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qat: Option<QatRecipe>,
}

impl Default for PrecisionSpecV2 {
    fn default() -> Self {
        Self {
            dtype: "bf16".to_owned(),
            fp8_amax_history: 16,
            fp8: None,
            qat: None,
        }
    }
}

impl PrecisionSpecV2 {
    /// Resolves and validates the effective [`Fp8TrainConfig`] implied by `dtype`,
    /// `fp8_amax_history`, and optional `fp8` overrides.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid precision dtype, `fp8_amax_history == 0`,
    /// invalid [`Fp8TrainConfig`] fields, or conflicting `fp8` + `qat`.
    pub fn resolve_fp8_config(&self) -> Result<Fp8TrainConfig> {
        crate::fp8_delayed::resolve_precision_spec_fp8(
            &self.dtype,
            self.fp8_amax_history,
            self.fp8,
            self.qat.is_some(),
        )
    }
}

/// Declarative loss term entry inside `losses:` (`clade:DES-545` §4.1 & §5.1).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    tag = "kind",
    deny_unknown_fields
)]
pub enum LossTermSpecV2 {
    /// Standard 1 MiB CCE SFT cross-entropy.
    SftCce {
        /// Weight in total loss.
        #[serde(default = "default_one")]
        weight: f32,
        /// Optional label smoothing.
        #[serde(default)]
        label_smoothing: f32,
        /// Optional logit softcap (`0.0` disables).
        #[serde(default)]
        softcap: f32,
    },
    /// 1 MiB Chunked Top-K KL distillation.
    ChunkedTopkKd {
        /// Weight in total loss.
        #[serde(default = "default_one")]
        weight: f32,
        /// Distillation temperature `T`.
        #[serde(default = "default_one")]
        temperature: f32,
        /// Top-K teacher vocabulary entries per token.
        #[serde(default = "default_top_k")]
        top_k: usize,
    },
    /// Frozen initial-checkpoint self-KL anchor.
    AnchorSelfKl {
        /// Weight in total loss.
        #[serde(default = "default_small")]
        weight: f32,
        /// KL temperature.
        #[serde(default = "default_one")]
        temperature: f32,
    },
    /// Self-normalized partition-function `log Z` L2 anchor (Andreas & Klein 2015):
    /// `weight * mean((logsumexp(z) - target)^2)` over valid supervised tokens.
    LogZAnchor {
        /// Weight in total loss.
        #[serde(default = "default_z_weight")]
        weight: f32,
        /// Target constant for `log Z = logsumexp(logits)`.
        #[serde(default, alias = "targetC", alias = "target_c")]
        target: f32,
    },
    /// Pairwise hinge margin ranking loss.
    PairwiseMargin {
        /// Weight in total loss.
        #[serde(default = "default_one")]
        weight: f32,
        /// Hinge margin.
        #[serde(default = "default_half")]
        margin: f32,
    },
    /// Weighted / NLL-anchored DPO.
    WeightedDpo {
        /// Weight in total loss.
        #[serde(default = "default_one")]
        weight: f32,
        /// DPO beta.
        #[serde(default = "default_small")]
        beta: f32,
        /// NLL anchor coefficient on chosen responses.
        #[serde(default)]
        nll_anchor_weight: f32,
    },
    /// Reference-free SimPO.
    Simpo {
        /// Weight in total loss.
        #[serde(default = "default_one")]
        weight: f32,
        /// SimPO beta.
        #[serde(default = "default_two")]
        beta: f32,
        /// SimPO margin gamma.
        #[serde(default = "default_half")]
        gamma: f32,
    },
    /// Reference-free ORPO.
    Orpo {
        /// Weight in total loss.
        #[serde(default = "default_one")]
        weight: f32,
        /// Odds-ratio lambda.
        #[serde(default = "default_small")]
        lambda_or: f32,
    },
    /// Unpaired binary-feedback KTO.
    Kto {
        /// Weight in total loss.
        #[serde(default = "default_one")]
        weight: f32,
        /// KTO beta.
        #[serde(default = "default_small")]
        beta: f32,
        /// Desirable weight.
        #[serde(default = "default_one")]
        lambda_d: f32,
        /// Undesirable weight.
        #[serde(default = "default_one")]
        lambda_u: f32,
    },
    /// Listwise cross-encoder reranking loss with optional teacher KL distillation and base-score
    /// residual weighting.
    ListwiseRerank {
        /// Weight on hard-label listwise cross-entropy.
        #[serde(default = "default_one")]
        weight: f32,
        /// Weight on teacher-score KL divergence (`0.0` disables).
        #[serde(default)]
        teacher_kl_weight: f32,
        /// Softmax temperature for teacher KL divergence (`> 0`).
        #[serde(default = "default_one")]
        temperature: f32,
        /// Residual weight added from optional input `base_scores` (`0.0` disables).
        #[serde(default)]
        base_score_weight: f32,
    },
}

const fn default_one() -> f32 {
    1.0
}
const fn default_two() -> f32 {
    2.0
}
const fn default_half() -> f32 {
    0.5
}
const fn default_small() -> f32 {
    0.1
}
const fn default_z_weight() -> f32 {
    1e-4
}
const fn default_top_k() -> usize {
    64
}

/// Optional teacher specification for online or offline distillation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TeacherSpecV2 {
    /// Teacher checkpoint path/repo (online) or offline cache path (`.safetensors` / `.jsonl`).
    pub source: String,
    /// `true` for offline precomputed Top-K cache, `false` for online teacher forward.
    #[serde(default)]
    pub offline_cache: bool,
    /// Optional independent weight quantization for online teacher loading (`"bf16"`, `"q8"`,
    /// `"q4"`, `"dynamic_q4"`). When omitted, inherits `model.quant`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    /// Optional independent quantization group size for online teacher loading (`32`, `64`,
    /// `128`). When omitted, inherits `model.group_size`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<u32>,
    /// Top-K logits per token.
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    /// Distillation temperature `T`.
    #[serde(default = "default_one")]
    pub temperature: f32,
    /// Optional path to generic JSON [`crate::composable::VocabIndexMap`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_map_path: Option<PathBuf>,
    /// Optional path to generic JSON [`crate::composable::SubspaceWeightTable`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subspace_weights_path: Option<PathBuf>,
}

/// Optimizer and LR scheduler specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct OptimizerSpecV2 {
    /// Optimizer kind (`"adamw"`, `"adamw_8bit"`, `"muon"`, `"lion"`, `"adafactor"`, `"sgd"`,
    /// `"hybrid_muon_adamw"`).
    pub kind: String,
    /// Base peak learning rate.
    pub lr: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Global L2 gradient clipping threshold (`<= 0.0` disables).
    pub grad_clip_norm: f32,
    /// LR scheduler kind (`"cosine"`, `"wsd"`, `"linear"`, `"constant"`, `"onecycle"`,
    /// `"sequential"`).
    pub scheduler: String,
    /// Warmup step count.
    pub warmup_steps: usize,
    /// Per-module glob overrides (`lr_scale`, `weight_decay`, `freeze`).
    pub param_groups: Vec<ParamGroupRule>,
}

impl Default for OptimizerSpecV2 {
    fn default() -> Self {
        Self {
            kind: "adamw_8bit".to_owned(),
            lr: 3e-4,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            scheduler: "cosine".to_owned(),
            warmup_steps: 0,
            param_groups: Vec::new(),
        }
    }
}

/// Execution graph, rematerialization, offload, and JIT compilation settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct GraphSpecV2 {
    /// Whole-step CUDA Graph mode (`"auto"`, `"on"`, `"off"`).
    pub cuda_graph: String,
    /// Optional VRAM budget in GiB driving automatic `RematBudgetPlanner` activation
    /// checkpointing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remat_budget_gib: Option<f32>,
    /// Enable pinned async CPU offloading for optimizer states / activations.
    pub cpu_offload: bool,
    /// Enable transparent JIT region fusion.
    pub jit_fusion: bool,
}

impl Default for GraphSpecV2 {
    fn default() -> Self {
        Self {
            cuda_graph: "auto".to_owned(),
            remat_budget_gib: None,
            cpu_offload: false,
            jit_fusion: false,
        }
    }
}

/// Data loading, bucketing, packing, and deterministic cursor settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct DataSpecV2 {
    /// Primary training dataset path or `hf:` URI.
    pub train_path: String,
    /// Optional held-out validation dataset path or `hf:` URI.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_path: Option<String>,
    /// Format (`"auto"`, `"jsonl"`, `"parquet"`, `"webdataset"`, `"audio"`, `"lance"`).
    pub format: String,
    /// Optional sequence-length bucket boundaries for fixed-shape CUDA Graph capture.
    pub bucket_boundaries: Vec<usize>,
    /// Token-budget packing cap (`0` disables).
    pub pack_tokens: usize,
    /// Enable strict zero-cross-document-leakage Varlen BFD packing (`clade:DES-556` §6).
    pub varlen_packing: bool,
    /// Maximum sequence length.
    pub max_seq_len: usize,
    /// Enable pinned double-buffered async H2D prefetch.
    pub pinned_prefetch: bool,
    /// Optional system prompt prepended consistently.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    /// Optional cap on number of training examples.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_examples: Option<usize>,
}

impl Default for DataSpecV2 {
    fn default() -> Self {
        Self {
            train_path: "train.jsonl".to_owned(),
            eval_path: None,
            format: "auto".to_owned(),
            bucket_boundaries: Vec::new(),
            pack_tokens: 2048,
            varlen_packing: true,
            max_seq_len: 512,
            pinned_prefetch: true,
            system: None,
            max_examples: None,
        }
    }
}

/// Distributed training configuration (`clade:DES-545` §5.3).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct DistSpecV2 {
    /// Strategy (`"single"`, `"ddp"`, `"zero1"`, `"zero2"`).
    pub strategy: String,
    /// Gradient AllReduce bucket capacity in MiB.
    pub bucket_cap_mb: usize,
}

impl Default for DistSpecV2 {
    fn default() -> Self {
        Self {
            strategy: "single".to_owned(),
            bucket_cap_mb: 25,
        }
    }
}

/// Profiling, anomaly detection, and zero-sync audit settings (`clade:DES-545` §5.4).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct ProfileSpecV2 {
    /// Optional output path for Perfetto / Chrome Trace JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chrome_trace_path: Option<PathBuf>,
    /// Enable first-NaN/Inf backward anomaly tracebacks.
    pub detect_anomaly: bool,
    /// Sync audit mode (`"off"`, `"count"`, `"warn"`, `"error"`).
    pub sync_audit: String,
}

/// Training loop budget, checkpointing, and export controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct TrainLoopSpecV2 {
    /// Output directory for exported model/adapter and telemetry.
    pub out: PathBuf,
    /// Number of training epochs.
    pub epochs: usize,
    /// Effective mini-batch size.
    pub batch: usize,
    /// Packed GPU micro-batch size.
    pub micro_batch: usize,
    /// Early stopping patience in epochs (`0` disables).
    pub early_stop_patience: usize,
    /// Intra-epoch eval interval in optimizer steps (`0` = end of epoch only).
    pub eval_every_steps: usize,
    /// Intra-epoch atomic checkpoint interval in optimizer steps (`0` = end of epoch only).
    pub save_every_steps: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Optional NEFTune uniform embedding noise magnitude (`0.0` disables).
    pub neftune_alpha: f32,
    /// RL advantage algorithm (`"grpo"`, `"rloo"`, `"dr_grpo"`).
    pub rl_algo: String,
    /// RL rollouts per prompt.
    pub rl_group_size: usize,
    /// RL max newly generated tokens per rollout.
    pub rl_max_new_tokens: usize,
    /// RL KL penalty coefficient.
    pub rl_kl_coef: f32,
    /// Optional RL rule verifier specification.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rl_reward: Option<String>,
    /// Context Cartridge soft-prefix slot count.
    pub cartridge_slots: usize,
    /// Optional resumable checkpoint directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checkpoint_dir: Option<PathBuf>,
    /// Optional existing checkpoint directory to resume from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume: Option<PathBuf>,
    /// Export bit-exact MLX-affine quantized checkpoint alongside BF16 when `precision.qat` is
    /// set.
    pub export_quantized: bool,
    /// Optional HuggingFace repo (`owner/name`) for auto-publish.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub push_to_hub: Option<String>,
    /// Create `push_to_hub` repo as private.
    pub private: bool,
}

impl Default for TrainLoopSpecV2 {
    fn default() -> Self {
        Self {
            out: PathBuf::from("./train_out"),
            epochs: 3,
            batch: 4,
            micro_batch: 4,
            early_stop_patience: 2,
            eval_every_steps: 0,
            save_every_steps: 0,
            seed: 42,
            neftune_alpha: 0.0,
            rl_algo: "grpo".to_owned(),
            rl_group_size: 4,
            rl_max_new_tokens: 128,
            rl_kl_coef: 0.04,
            rl_reward: None,
            cartridge_slots: 64,
            checkpoint_dir: None,
            resume: None,
            export_quantized: false,
            push_to_hub: None,
            private: true,
        }
    }
}

/// Unified declarative `train.yaml v2` recipe (`clade:DES-545` §5.1, `clade:PLAN-125` PR-2.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct TrainRecipeV2 {
    /// Schema version (always `2` after migration).
    #[serde(alias = "schema_version")]
    pub schema_version: u32,
    /// Training method.
    pub method: TrainMethodV2,
    /// Model source, adapter config, optional DUS, and submodule policies.
    pub model: ModelSpecV2,
    /// Compute precision, FP8 settings, and optional per-module QAT recipe.
    pub precision: PrecisionSpecV2,
    /// Composable loss terms (empty defaults to method-appropriate loss).
    pub losses: Vec<LossTermSpecV2>,
    /// Optional teacher provider for online/offline distillation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub teacher: Option<TeacherSpecV2>,
    /// Optimizer, LR schedule, and per-module `ParamGroupRule`s.
    pub optimizer: OptimizerSpecV2,
    /// Graph execution, CUDA Graph, remat, offload, and JIT knobs.
    pub graph: GraphSpecV2,
    /// Dataset, bucketing, packing, and prefetching knobs.
    pub data: DataSpecV2,
    /// Multi-GPU distribution knobs.
    pub dist: DistSpecV2,
    /// Profiler, anomaly detection, and zero-sync audit knobs.
    pub profile: ProfileSpecV2,
    /// Training loop budget, checkpointing, and export knobs.
    pub train: TrainLoopSpecV2,
}

impl Default for TrainRecipeV2 {
    fn default() -> Self {
        Self {
            schema_version: TRAIN_RECIPE_SCHEMA_VERSION,
            method: TrainMethodV2::Auto,
            model: ModelSpecV2::default(),
            precision: PrecisionSpecV2::default(),
            losses: Vec::new(),
            teacher: None,
            optimizer: OptimizerSpecV2::default(),
            graph: GraphSpecV2::default(),
            data: DataSpecV2::default(),
            dist: DistSpecV2::default(),
            profile: ProfileSpecV2::default(),
            train: TrainLoopSpecV2::default(),
        }
    }
}

impl TryFrom<TrainRecipeConfig> for TrainRecipeV2 {
    type Error = LmTrainError;

    /// Automatic, lossless, silent migration from legacy `v1` [`TrainRecipeConfig`] to
    /// [`TrainRecipeV2`] (`clade:DES-545` §5.1).
    fn try_from(v1: TrainRecipeConfig) -> Result<Self> {
        let method = match v1.mode.to_ascii_lowercase().as_str() {
            "auto" => TrainMethodV2::Auto,
            "sft" => TrainMethodV2::SftLora,
            "dpo" => TrainMethodV2::Dpo,
            "grpo" => TrainMethodV2::Grpo,
            "cartridge" => TrainMethodV2::Cartridge,
            other => {
                return Err(LmTrainError::Config(format!(
                    "unsupported legacy v1 mode '{other}'"
                )));
            }
        };
        let losses = match method {
            TrainMethodV2::Dpo => vec![LossTermSpecV2::WeightedDpo {
                weight: 1.0,
                beta: v1.beta,
                nll_anchor_weight: 0.0,
            }],
            _ => Vec::new(),
        };
        let fp8_cfg = v1.resolved_fp8_config()?;
        let has_fp8_cfg = v1.fp8_config.is_some();
        let effective_quant = if fp8_cfg.enabled {
            "bf16".to_owned()
        } else if let Some(ref prec) = v1.precision {
            let parsed = crate::fp8_delayed::TrainPrecision::parse_with_options(
                prec,
                v1.group_size,
                None,
                None,
            )?;
            parsed.as_str().to_owned()
        } else {
            v1.quant
        };
        let recipe = Self {
            schema_version: TRAIN_RECIPE_SCHEMA_VERSION,
            method,
            model: ModelSpecV2 {
                path: v1.model.unwrap_or_else(|| "auto".to_owned()),
                family: "auto".to_owned(),
                quant: effective_quant,
                group_size: v1.group_size,
                rank: v1.rank,
                alpha: v1.alpha,
                lora_plus: v1.lora_plus,
                targets: v1.targets,
                dus: None,
                submodules: BTreeMap::new(),
                init_adapter: v1.init_adapter,
                num_layers: None,
            },
            precision: PrecisionSpecV2 {
                dtype: if fp8_cfg.enabled {
                    "fp8".to_owned()
                } else {
                    "bf16".to_owned()
                },
                fp8_amax_history: fp8_cfg.amax_history_len,
                fp8: if fp8_cfg.enabled || has_fp8_cfg {
                    Some(fp8_cfg)
                } else {
                    None
                },
                qat: None,
            },
            losses,
            teacher: None,
            optimizer: OptimizerSpecV2 {
                kind: if v1.optim_8bit {
                    "adamw_8bit".to_owned()
                } else {
                    "adamw".to_owned()
                },
                lr: v1.lr,
                weight_decay: v1.weight_decay,
                grad_clip_norm: 1.0,
                scheduler: "cosine".to_owned(),
                warmup_steps: 0,
                param_groups: Vec::new(),
            },
            graph: GraphSpecV2::default(),
            data: DataSpecV2 {
                train_path: v1.data,
                eval_path: v1.eval_data,
                format: "auto".to_owned(),
                bucket_boundaries: Vec::new(),
                pack_tokens: v1.pack_tokens,
                varlen_packing: true,
                max_seq_len: v1.max_seq_len,
                pinned_prefetch: true,
                system: v1.system,
                max_examples: v1.max_examples,
            },
            dist: DistSpecV2::default(),
            profile: ProfileSpecV2::default(),
            train: TrainLoopSpecV2 {
                out: v1.out,
                epochs: v1.epochs,
                batch: v1.batch,
                micro_batch: v1.micro_batch,
                early_stop_patience: v1.early_stop_patience,
                eval_every_steps: v1.eval_every_steps,
                save_every_steps: v1.save_every_steps,
                seed: v1.seed,
                neftune_alpha: v1.neftune_alpha,
                rl_algo: v1.algo,
                rl_group_size: v1.group_size_rl,
                rl_max_new_tokens: v1.max_new_tokens,
                rl_kl_coef: v1.kl_coef,
                rl_reward: v1.reward,
                cartridge_slots: v1.slots,
                checkpoint_dir: v1.checkpoint_dir,
                resume: v1.resume,
                export_quantized: false,
                push_to_hub: v1.push_to_hub,
                private: v1.private,
            },
        };
        recipe.validate()?;
        Ok(recipe)
    }
}

impl TrainRecipeV2 {
    /// Loads a `train.yaml` or `.json` file, automatically and silently migrating legacy `v1`
    /// recipes (missing `schemaVersion` or `schemaVersion: 1`) into [`TrainRecipeV2`].
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] or [`LmTrainError::InvalidInput`] on parse/validation
    /// failure.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            LmTrainError::InvalidInput(format!("failed to read recipe `{}`: {e}", path.display()))
        })?;
        let is_json = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let val: serde_json::Value = if is_json {
            serde_json::from_str(&raw)
                .map_err(|e| LmTrainError::InvalidInput(format!("invalid JSON recipe: {e}")))?
        } else {
            let cfg = config::Config::builder()
                .add_source(config::File::from_str(&raw, config::FileFormat::Yaml))
                .build()
                .map_err(|e| LmTrainError::InvalidInput(format!("invalid YAML recipe: {e}")))?;
            cfg.try_deserialize::<serde_json::Value>()
                .map_err(|e| LmTrainError::InvalidInput(format!("recipe deserialize error: {e}")))?
        };

        let schema_ver = val
            .get("schemaVersion")
            .or_else(|| val.get("schema_version"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1);

        if schema_ver <= 1 {
            let v1 = TrainRecipeConfig::from_file(path)?;
            return Self::try_from(v1);
        }
        if schema_ver != u64::from(TRAIN_RECIPE_SCHEMA_VERSION) {
            return Err(LmTrainError::Config(format!(
                "unsupported train recipe schemaVersion={schema_ver} (expected 1 or 2)"
            )));
        }

        let v2: Self = serde_json::from_value(val)
            .map_err(|e| LmTrainError::InvalidInput(format!("invalid TrainRecipeV2: {e}")))?;
        v2.validate()?;
        Ok(v2)
    }

    /// Validates all cross-field invariants across precision, QAT, optimizer, data, and loop specs.
    ///
    /// # Errors
    /// Returns [`LmTrainError::Config`] on invalid configuration.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != TRAIN_RECIPE_SCHEMA_VERSION {
            return Err(LmTrainError::Config(format!(
                "schemaVersion must be {TRAIN_RECIPE_SCHEMA_VERSION}, got {}",
                self.schema_version
            )));
        }
        if !self.optimizer.lr.is_finite() || self.optimizer.lr <= 0.0 {
            return Err(LmTrainError::Config(format!(
                "optimizer.lr must be positive finite, got {}",
                self.optimizer.lr
            )));
        }
        if !self.optimizer.weight_decay.is_finite() || self.optimizer.weight_decay < 0.0 {
            return Err(LmTrainError::Config(format!(
                "optimizer.weight_decay must be finite >= 0, got {}",
                self.optimizer.weight_decay
            )));
        }
        if self.train.epochs == 0 || self.train.batch == 0 || self.train.micro_batch == 0 {
            return Err(LmTrainError::Config(
                "train.epochs, train.batch, and train.micro_batch must be >= 1".to_owned(),
            ));
        }
        let _ = self.precision.resolve_fp8_config()?;
        if let Some(ref qat) = self.precision.qat {
            qat.validate()?;
        }
        for rule in &self.optimizer.param_groups {
            rule.validate()?;
        }
        for loss in &self.losses {
            if let LossTermSpecV2::LogZAnchor { weight, target } = loss {
                if !weight.is_finite() || *weight < 0.0 {
                    return Err(LmTrainError::Config(format!(
                        "logZAnchor.weight must be finite >= 0, got {weight}"
                    )));
                }
                if !target.is_finite() {
                    return Err(LmTrainError::Config(format!(
                        "logZAnchor.target must be finite, got {target}"
                    )));
                }
            }
        }
        if self.method == TrainMethodV2::Distill && self.teacher.is_none() {
            return Err(LmTrainError::Config(
                "method 'distill' requires `teacher` section to be configured".to_owned(),
            ));
        }
        if let Some(ref teacher) = self.teacher {
            if let Some(ref q) = teacher.quant {
                match q.trim().to_ascii_lowercase().as_str() {
                    "bf16" | "q8" | "q4" | "dynamic_q4" | "dq4" => {}
                    other => {
                        return Err(LmTrainError::Config(format!(
                            "teacher.quant `{other}` invalid (expected bf16, q8, q4, or \
                             dynamic_q4)"
                        )));
                    }
                }
            }
            if let Some(gs) = teacher.group_size
                && !matches!(gs, 32 | 64 | 128)
            {
                return Err(LmTrainError::Config(format!(
                    "teacher.groupSize must be 32, 64, or 128, got {gs}"
                )));
            }
            if teacher.top_k == 0 {
                return Err(LmTrainError::Config("teacher.topK must be >= 1".to_owned()));
            }
            if !teacher.temperature.is_finite() || teacher.temperature <= 0.0 {
                return Err(LmTrainError::Config(format!(
                    "teacher.temperature must be positive finite, got {}",
                    teacher.temperature
                )));
            }
        }
        if self.method == TrainMethodV2::FullQat && self.precision.qat.is_none() {
            return Err(LmTrainError::Config(
                "method 'full_qat' requires `precision.qat` to be configured".to_owned(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn test_should_silently_migrate_v1_yaml_to_v2_and_validate_native_v2() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let v1_path = tmp.path().join("legacy_v1.yaml");
        std::fs::write(
            &v1_path,
            "mode: dpo\nmodel: qwen3-1.7b\ndata: prefs.jsonl\nlr: 0.0001\nbeta: 0.2\noptim_8bit: \
             true\n",
        )?;
        let migrated = TrainRecipeV2::load_from_path(&v1_path)?;
        assert_eq!(migrated.schema_version, 2);
        assert_eq!(migrated.method, TrainMethodV2::Dpo);
        assert_eq!(migrated.optimizer.kind, "adamw_8bit");
        assert!((migrated.optimizer.lr - 1e-4).abs() < 1e-7);
        assert_eq!(migrated.losses.len(), 1);

        let v2_path = tmp.path().join("native_v2.json");
        let v2_json = serde_json::json!({
            "schemaVersion": 2,
            "method": "full_qat",
            "model": { "path": "qwen3-1.7b", "quant": "bf16" },
            "precision": {
                "dtype": "bf16",
                "qat": {
                    "defaultScheme": { "scheme": "mlxAffine", "bits": 4, "groupSize": 64 },
                    "warmupSteps": 10
                }
            },
            "losses": [
                { "kind": "sftCce", "weight": 1.0 },
                { "kind": "logZAnchor", "weight": 0.0005, "targetC": 0.0 },
                { "kind": "pairwiseMargin", "weight": 0.5, "margin": 0.5 }
            ],
            "optimizer": {
                "kind": "adamw_8bit",
                "lr": 1e-4,
                "paramGroups": [
                    { "pattern": "*embed*", "lrScale": 0.1, "weightDecay": 0.0 }
                ]
            },
            "data": { "trainPath": "train.jsonl", "packTokens": 4096 },
            "train": { "out": "./out_qat", "epochs": 2, "batch": 8, "microBatch": 4, "exportQuantized": true }
        });
        std::fs::write(&v2_path, serde_json::to_vec_pretty(&v2_json)?)?;
        let loaded = TrainRecipeV2::load_from_path(&v2_path)?;
        assert_eq!(loaded.schema_version, 2);
        assert_eq!(loaded.method, TrainMethodV2::FullQat);
        assert_eq!(loaded.losses.len(), 3);
        assert!(loaded.train.export_quantized);

        // Verify canonical `target` field for `logZAnchor` parses cleanly alongside legacy
        // `targetC`.
        let distill_v2_path = tmp.path().join("distill_logz_v2.json");
        let distill_json = serde_json::json!({
            "schemaVersion": 2,
            "method": "distill",
            "model": { "path": "qwen3-0.6b", "quant": "bf16" },
            "teacher": { "source": "qwen3-1.7b", "topK": 32, "temperature": 2.0 },
            "losses": [
                { "kind": "chunkedTopkKd", "weight": 0.5, "temperature": 2.0, "topK": 32 },
                { "kind": "sftCce", "weight": 0.5 },
                { "kind": "logZAnchor", "target": 12.5, "weight": 0.1 }
            ],
            "data": { "trainPath": "train.jsonl" },
            "train": { "out": "./out_distill" }
        });
        std::fs::write(&distill_v2_path, serde_json::to_vec_pretty(&distill_json)?)?;
        let loaded_distill = TrainRecipeV2::load_from_path(&distill_v2_path)?;
        assert_eq!(loaded_distill.method, TrainMethodV2::Distill);
        assert!(loaded_distill.losses.iter().any(|l| matches!(
            l,
            LossTermSpecV2::LogZAnchor { target, weight }
                if (*target - 12.5).abs() < 1e-6 && (*weight - 0.1).abs() < 1e-6
        )));
        assert!(
            loaded_distill
                .teacher
                .as_ref()
                .is_some_and(|t| { t.quant.is_none() && t.group_size.is_none() })
        );
        Ok(())
    }

    #[test]
    fn test_should_roundtrip_independent_teacher_quant_and_group_size_json_and_yaml() -> Result<()>
    {
        let tmp = tempfile::tempdir()?;

        // JSON round-trip: BF16 student + Q4 teacher with group_size 64
        let json_path = tmp.path().join("distill_q4_teacher.json");
        let recipe_json = serde_json::json!({
            "schemaVersion": 2,
            "method": "distill",
            "model": { "path": "qwen3-0.6b", "quant": "bf16", "groupSize": 64 },
            "teacher": {
                "source": "qwen3-1.7b",
                "quant": "q4",
                "groupSize": 32,
                "topK": 64,
                "temperature": 1.5
            },
            "data": { "trainPath": "train.jsonl" },
            "train": { "out": "./out_q4_kd" }
        });
        std::fs::write(&json_path, serde_json::to_vec_pretty(&recipe_json)?)?;
        let loaded = TrainRecipeV2::load_from_path(&json_path)?;
        assert_eq!(loaded.model.quant, "bf16");
        assert_eq!(loaded.model.group_size, 64);
        let teacher = loaded
            .teacher
            .as_ref()
            .ok_or_else(|| LmTrainError::Config("missing teacher".to_owned()))?;
        assert_eq!(teacher.quant.as_deref(), Some("q4"));
        assert_eq!(teacher.group_size, Some(32));

        let serialized = serde_json::to_string(&loaded)?;
        let reparsed: TrainRecipeV2 = serde_json::from_str(&serialized)?;
        assert_eq!(
            reparsed.teacher.as_ref().and_then(|t| t.quant.as_deref()),
            Some("q4")
        );
        assert_eq!(
            reparsed.teacher.as_ref().and_then(|t| t.group_size),
            Some(32)
        );

        // YAML round-trip: BF16 student + Q8 teacher
        let yaml_path = tmp.path().join("distill_q8_teacher.yaml");
        std::fs::write(
            &yaml_path,
            r#"schemaVersion: 2
method: distill
model:
  path: qwen3-0.6b
  quant: bf16
teacher:
  source: qwen3-1.7b
  quant: q8
  groupSize: 128
  topK: 32
  temperature: 2.0
data:
  trainPath: train.jsonl
train:
  out: ./out_q8_kd
"#,
        )?;
        let loaded_yaml = TrainRecipeV2::load_from_path(&yaml_path)?;
        let t_yaml = loaded_yaml
            .teacher
            .as_ref()
            .ok_or_else(|| LmTrainError::Config("missing yaml teacher".to_owned()))?;
        assert_eq!(t_yaml.quant.as_deref(), Some("q8"));
        assert_eq!(t_yaml.group_size, Some(128));

        // Omitting quant/groupSize omits them from JSON output
        let omitted_json = serde_json::json!({
            "schemaVersion": 2,
            "method": "distill",
            "model": { "path": "qwen3-0.6b", "quant": "bf16" },
            "teacher": { "source": "qwen3-1.7b" },
            "data": { "trainPath": "train.jsonl" },
            "train": { "out": "./out_inherit" }
        });
        let omitted: TrainRecipeV2 = serde_json::from_value(omitted_json)?;
        omitted.validate()?;
        let omitted_val = serde_json::to_value(&omitted)?;
        assert!(omitted_val["teacher"].get("quant").is_none());
        assert!(omitted_val["teacher"].get("groupSize").is_none());

        // Invalid teacher.quant / teacher.groupSize rejected by validate()
        let mut bad_q = loaded.clone();
        if let Some(ref mut t) = bad_q.teacher {
            t.quant = Some("int2_bogus".to_owned());
        }
        assert!(bad_q.validate().is_err());

        let mut bad_gs = loaded;
        if let Some(ref mut t) = bad_gs.teacher {
            t.group_size = Some(48);
        }
        assert!(bad_gs.validate().is_err());
        Ok(())
    }
}

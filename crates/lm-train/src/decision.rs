//! Smart single-GPU training method advisor (`clade:DES-553` §3, `clade:PLAN-126` Phase 3).
//!
//! Automatically selects between `QLoRA Q4/Q8`, `Full-FT BF16`, `Full-FT + Group-STE QAT`,
//! `1 MiB Top-K Distillation`, `DPO`, `GRPO`, and `ASR` based on dataset kind, dataset size,
//! model parameter count, local VRAM budget, deployment target, and teacher availability.
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::data::DetectedDatasetKind;

/// Intended deployment target for the trained model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeploymentTarget {
    /// Cloud or workstation GPU BF16 serving.
    #[default]
    CloudBf16,
    /// Hot-swappable lightweight PEFT LoRA adapter.
    Adapter,
    /// Edge / Apple Silicon / mobile 4-bit quantized deployment (prefers QAT).
    EdgeQ4,
    /// Edge / workstation 8-bit quantized deployment (prefers QAT).
    EdgeQ8,
}

/// Recommended training methodology chosen by [`SmartTrainAdvisor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedMethod {
    /// 4-bit QLoRA supervised fine-tuning.
    QloraQ4,
    /// 8-bit QLoRA supervised fine-tuning.
    QloraQ8,
    /// Full-parameter BF16 fine-tuning with zero-sync optimizer.
    FullBf16,
    /// Full-parameter BF16 fine-tuning with Group-STE 4-bit QAT and bit-exact Q4 export.
    FullQatQ4,
    /// Full-parameter BF16 fine-tuning with Group-STE 8-bit QAT and bit-exact Q8 export.
    FullQatQ8,
    /// 1 MiB chunked online Top-K KL distillation from a stronger teacher model.
    #[serde(rename = "distill_1mib_online")]
    Distill1MibOnline,
    /// 1 MiB chunked offline Top-K KL distillation from cached teacher logprobs.
    #[serde(rename = "distill_1mib_offline")]
    Distill1MibOffline,
    /// Direct Preference Optimization (`(prompt, chosen, rejected)`).
    Dpo,
    /// Group Relative Policy Optimization with rule verifier.
    Grpo,
    /// Domain vocabulary ASR LoRA / multimodal fine-tuning.
    Asr,
    /// Bidirectional cross-encoder listwise candidate reranker fine-tuning.
    Reranker,
    /// Soft-prefix Context Cartridge document injection.
    Cartridge,
}

/// Whether the recommended run fits comfortably on the local single GPU or should be dispatched
/// to a larger remote single-GPU worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeAdvice {
    /// Fits within local GPU VRAM budget with safe headroom.
    RunLocal,
    /// Exceeds local GPU VRAM budget; offload to remote single-GPU compute (`--compute auto`).
    OffloadCloud,
}

/// Input specification for [`SmartTrainAdvisor::recommend`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SmartTrainRequest {
    /// Auto-detected or explicitly supplied dataset kind.
    pub dataset_kind: DetectedDatasetKind,
    /// Number of training examples.
    pub num_examples: usize,
    /// 95th-percentile sequence length in tokens.
    pub p95_seq_len: usize,
    /// Approximate base model parameter count (e.g. `600_000_000` for 0.6B, `7_000_000_000` for
    /// 7B).
    pub model_params: u64,
    /// Local GPU VRAM budget in bytes (`0` if unknown / CPU-only).
    pub local_vram_bytes: u64,
    /// Desired deployment format.
    #[serde(default)]
    pub deployment: DeploymentTarget,
    /// Whether an online teacher model is supplied for distillation.
    #[serde(default)]
    pub has_online_teacher: bool,
    /// Whether an offline teacher Top-K logprobs cache is supplied.
    #[serde(default)]
    pub has_offline_teacher_cache: bool,
    /// Whether the target GPU natively supports FP8 Tensor Core training (e.g.
    /// Ada/Hopper/Blackwell).
    #[serde(default)]
    pub supports_fp8: bool,
}

/// Concrete pre-flight bill of materials and method recommendation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SmartTrainRecommendation {
    /// Selected training method.
    pub method: RecommendedMethod,
    /// Local vs. cloud compute advice.
    pub compute_advice: ComputeAdvice,
    /// Recommended base weight quantization (`"q4"`, `"q8"`, or `"bf16"`).
    pub quant: String,
    /// Recommended LoRA rank (`0` for Full-FT / QAT / Distill).
    pub rank: usize,
    /// Recommended QAT bit width (`Some(4)` / `Some(8)` / `None`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qat_bits: Option<u32>,
    /// Whether 8-bit block-quantized AdamW is recommended.
    pub optim_8bit: bool,
    /// Whether FP8 mixed precision is recommended.
    pub fp8: bool,
    /// Recommended epochs.
    pub epochs: usize,
    /// Recommended effective batch size.
    pub batch_size: usize,
    /// Recommended GPU micro-batch size.
    pub micro_batch: usize,
    /// Recommended peak learning rate.
    pub lr: f32,
    /// Recommended `max_seq_len`.
    pub max_seq_len: usize,
    /// Estimated peak GPU VRAM required in bytes.
    pub estimated_peak_vram_bytes: u64,
    /// Estimated total optimizer steps.
    pub estimated_steps: usize,
    /// Plain-language rationale explaining every choice.
    pub rationale: String,
}

/// Stateless smart training advisor.
#[derive(Debug, Default)]
pub struct SmartTrainAdvisor;

impl SmartTrainAdvisor {
    /// Computes an optimal single-GPU training plan and compute placement recommendation.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn recommend(req: &SmartTrainRequest) -> SmartTrainRecommendation {
        const GIB: u64 = 1024 * 1024 * 1024;
        let max_seq_len = if req.p95_seq_len > 0 {
            req.p95_seq_len
                .clamp(256, 4096)
                .next_power_of_two()
                .clamp(256, 4096)
        } else {
            1024
        };
        let n = req.num_examples.max(1);
        let params = req.model_params.max(100_000_000);

        // Estimate memory footprints (1 MiB Apple CCE removes giant logits allocation!).
        let bf16_weights = params.saturating_mul(2);
        let q4_weights = (params / 2).saturating_add(params / 16);
        let q8_weights = params.saturating_add(params / 16);
        let act_overhead = (max_seq_len as u64)
            .saturating_mul(256 * 1024)
            .saturating_add(GIB / 2);
        // Full-FT + 8-bit AdamW: BF16 weights (2B) + FP32 master (4B) + Q8 states (2B) + grads (2B)
        // ~ 10B/param.
        let full_vram_q8 = params.saturating_mul(10).saturating_add(act_overhead);
        let qlora_q4_vram = q4_weights
            .saturating_add(params / 16)
            .saturating_add(act_overhead);
        let qlora_q8_vram = q8_weights
            .saturating_add(params / 16)
            .saturating_add(act_overhead);

        let budget = req.local_vram_bytes;
        let fits = |need: u64| budget > 0 && need.saturating_mul(115) / 100 <= budget;

        let (method, quant, rank, qat_bits, optim_8bit, lr, est_vram, why) = match req.dataset_kind
        {
            DetectedDatasetKind::Asr => (
                RecommendedMethod::Asr,
                "bf16".to_owned(),
                16,
                None,
                true,
                3e-3_f32,
                (bf16_weights / 2).saturating_add(act_overhead),
                "Detected ASR audio-transcript dataset -> multimodal AuT / Cohere ASR fine-tuning."
                    .to_owned(),
            ),
            DetectedDatasetKind::Reranker => {
                let qat_bits = match req.deployment {
                    DeploymentTarget::EdgeQ4 => Some(4),
                    DeploymentTarget::EdgeQ8 => Some(8),
                    _ => None,
                };
                (
                    RecommendedMethod::Reranker,
                    "bf16".to_owned(),
                    0,
                    qat_bits,
                    true,
                    1e-4_f32,
                    (full_vram_q8 / 4).saturating_add(act_overhead),
                    "Detected candidate-group reranking JSONL -> bidirectional cross-encoder \
                     listwise reranker."
                        .to_owned(),
                )
            }
            DetectedDatasetKind::Dpo => {
                let (q, v) = if fits(qlora_q8_vram) {
                    ("q8".to_owned(), qlora_q8_vram)
                } else {
                    ("q4".to_owned(), qlora_q4_vram)
                };
                (
                    RecommendedMethod::Dpo,
                    q,
                    16,
                    None,
                    true,
                    5e-5_f32,
                    v,
                    "Detected (prompt, chosen, rejected) preference pairs -> zero-extra-ref-VRAM \
                     DPO."
                        .to_owned(),
                )
            }
            DetectedDatasetKind::Grpo => (
                RecommendedMethod::Grpo,
                "q4".to_owned(),
                16,
                None,
                true,
                2e-5_f32,
                qlora_q4_vram.saturating_add(GIB / 2),
                "Detected rule-verifiable prompts -> single-process zero-copy GRPO/RLOO."
                    .to_owned(),
            ),
            DetectedDatasetKind::TextCorpus => (
                RecommendedMethod::Cartridge,
                "q4".to_owned(),
                0,
                None,
                true,
                2e-3_f32,
                qlora_q4_vram,
                "Detected documents directory -> <2 MiB Context Cartridge soft-prefix compression."
                    .to_owned(),
            ),
            DetectedDatasetKind::Sft => {
                if req.has_offline_teacher_cache {
                    (
                        RecommendedMethod::Distill1MibOffline,
                        "bf16".to_owned(),
                        0,
                        match req.deployment {
                            DeploymentTarget::EdgeQ4 => Some(4),
                            DeploymentTarget::EdgeQ8 => Some(8),
                            _ => None,
                        },
                        true,
                        5e-5_f32,
                        full_vram_q8,
                        "Offline teacher Top-K cache provided -> 1 MiB chunked Top-K KL \
                         distillation (117x lower logits VRAM)."
                            .to_owned(),
                    )
                } else if req.has_online_teacher {
                    (
                        RecommendedMethod::Distill1MibOnline,
                        "bf16".to_owned(),
                        0,
                        match req.deployment {
                            DeploymentTarget::EdgeQ4 => Some(4),
                            DeploymentTarget::EdgeQ8 => Some(8),
                            _ => None,
                        },
                        true,
                        5e-5_f32,
                        full_vram_q8.saturating_add(q4_weights),
                        "Online teacher model provided -> 1 MiB chunked online Top-K KL \
                         distillation."
                            .to_owned(),
                    )
                } else if req.deployment == DeploymentTarget::EdgeQ4 {
                    (
                        RecommendedMethod::FullQatQ4,
                        "bf16".to_owned(),
                        0,
                        Some(4),
                        true,
                        5e-5_f32,
                        full_vram_q8,
                        "Edge 4-bit deployment requested -> Full-FT + bit-exact Group-STE 4-bit \
                         QAT for lossless Q4 inference export."
                            .to_owned(),
                    )
                } else if req.deployment == DeploymentTarget::EdgeQ8 {
                    (
                        RecommendedMethod::FullQatQ8,
                        "bf16".to_owned(),
                        0,
                        Some(8),
                        true,
                        5e-5_f32,
                        full_vram_q8,
                        "Edge 8-bit deployment requested -> Full-FT + bit-exact Group-STE 8-bit \
                         QAT for lossless Q8 inference export."
                            .to_owned(),
                    )
                } else if req.deployment == DeploymentTarget::CloudBf16
                    && n >= 2_000
                    && fits(full_vram_q8)
                {
                    (
                        RecommendedMethod::FullBf16,
                        "bf16".to_owned(),
                        0,
                        None,
                        true,
                        3e-5_f32,
                        full_vram_q8,
                        format!(
                            "Large SFT dataset ({n} rows) fits in local VRAM -> Full-FT BF16 with \
                             8-bit AdamW & 1 MiB Apple CCE."
                        ),
                    )
                } else if fits(qlora_q8_vram) && req.deployment != DeploymentTarget::Adapter {
                    (
                        RecommendedMethod::QloraQ8,
                        "q8".to_owned(),
                        if n >= 500 { 32 } else { 16 },
                        None,
                        true,
                        1.5e-4_f32,
                        qlora_q8_vram,
                        format!(
                            "SFT dataset ({n} rows) -> Q8 QLoRA (higher accuracy than Q4, fits \
                             comfortably in local VRAM)."
                        ),
                    )
                } else {
                    (
                        RecommendedMethod::QloraQ4,
                        "q4".to_owned(),
                        if n >= 500 { 32 } else { 16 },
                        None,
                        true,
                        2e-4_f32,
                        qlora_q4_vram,
                        format!(
                            "SFT dataset ({n} rows) -> Q4 QLoRA + 8-bit AdamW + 1 MiB Apple CCE \
                             for minimal single-GPU VRAM."
                        ),
                    )
                }
            }
        };

        let compute_advice = if fits(est_vram) {
            ComputeAdvice::RunLocal
        } else {
            ComputeAdvice::OffloadCloud
        };
        let batch_size = if n < 64 { 4 } else { 8 };
        let micro_batch = if est_vram > 24 * GIB { 1 } else { 2 }.min(batch_size);
        let epochs = if n < 200 {
            3
        } else if n < 2_000 {
            2
        } else {
            1
        };
        let steps_per_epoch = n.div_ceil(batch_size);
        let estimated_steps = steps_per_epoch.saturating_mul(epochs).max(1);
        let fp8 = req.supports_fp8
            && matches!(
                method,
                RecommendedMethod::FullBf16
                    | RecommendedMethod::Distill1MibOnline
                    | RecommendedMethod::Distill1MibOffline
            );

        let vram_gib = est_vram as f64 / GIB as f64;
        let budget_gib = budget as f64 / GIB as f64;
        let compute_note = match compute_advice {
            ComputeAdvice::RunLocal => {
                format!("Fits locally (~{vram_gib:.1} GiB est vs {budget_gib:.1} GiB budget).")
            }
            ComputeAdvice::OffloadCloud => format!(
                "Needs ~{vram_gib:.1} GiB (exceeds local {budget_gib:.1} GiB budget) -> recommend \
                 remote single-GPU dispatch (`--compute auto`)."
            ),
        };

        SmartTrainRecommendation {
            method,
            compute_advice,
            quant,
            rank,
            qat_bits,
            optim_8bit,
            fp8,
            epochs,
            batch_size,
            micro_batch,
            lr,
            max_seq_len,
            estimated_peak_vram_bytes: est_vram,
            estimated_steps,
            rationale: format!("{why} {compute_note}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn test_should_recommend_qat_distill_full_and_cloud_offload_correctly() {
        // Edge Q4 deployment -> FullQatQ4, offloads to cloud on 16 GiB Mac for 7B model.
        let rec = SmartTrainAdvisor::recommend(&SmartTrainRequest {
            dataset_kind: DetectedDatasetKind::Sft,
            num_examples: 1_000,
            p95_seq_len: 1024,
            model_params: 7_000_000_000,
            local_vram_bytes: 16 * GIB,
            deployment: DeploymentTarget::EdgeQ4,
            has_online_teacher: false,
            has_offline_teacher_cache: false,
            supports_fp8: false,
        });
        assert_eq!(rec.method, RecommendedMethod::FullQatQ4);
        assert_eq!(rec.qat_bits, Some(4));
        assert_eq!(rec.compute_advice, ComputeAdvice::OffloadCloud);

        // Online teacher on 96 GiB G4 with FP8 -> Distill1MibOnline + RunLocal + fp8.
        let rec_dist = SmartTrainAdvisor::recommend(&SmartTrainRequest {
            dataset_kind: DetectedDatasetKind::Sft,
            num_examples: 5_000,
            p95_seq_len: 1024,
            model_params: 3_000_000_000,
            local_vram_bytes: 96 * GIB,
            deployment: DeploymentTarget::CloudBf16,
            has_online_teacher: true,
            has_offline_teacher_cache: false,
            supports_fp8: true,
        });
        assert_eq!(rec_dist.method, RecommendedMethod::Distill1MibOnline);
        assert_eq!(
            serde_json::to_string(&RecommendedMethod::Distill1MibOnline).unwrap(),
            "\"distill_1mib_online\""
        );
        assert_eq!(
            serde_json::to_string(&RecommendedMethod::Distill1MibOffline).unwrap(),
            "\"distill_1mib_offline\""
        );
        assert_eq!(rec_dist.compute_advice, ComputeAdvice::RunLocal);
        assert!(rec_dist.fp8);

        // Large SFT on 64 GiB Mac for 1.7B model -> FullBf16 + RunLocal.
        let rec_full = SmartTrainAdvisor::recommend(&SmartTrainRequest {
            dataset_kind: DetectedDatasetKind::Sft,
            num_examples: 4_000,
            p95_seq_len: 512,
            model_params: 1_700_000_000,
            local_vram_bytes: 64 * GIB,
            deployment: DeploymentTarget::CloudBf16,
            has_online_teacher: false,
            has_offline_teacher_cache: false,
            supports_fp8: false,
        });
        assert_eq!(rec_full.method, RecommendedMethod::FullBf16);
        assert_eq!(rec_full.compute_advice, ComputeAdvice::RunLocal);
    }
}

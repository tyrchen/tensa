//! Zero-PyTorch native GPU dense Causal LM training engine (`tensa-lm-train`, `clade:RES-233`,
//! Stage A).
//!
//! Supports HuggingFace dense decoder architectures (`qwen2`, `qwen3`, `llama`, `mistral`) across
//! Apple Metal (2.4 / 3.1 / 4.0 NAX) and NVIDIA CUDA (`sm_75 / 80 / 89 / 90`):
//! - Full-sequence Causal SFT with assistant-only loss masking and `1.00 MiB` Apple Cut
//!   Cross-Entropy (`chunked_ce_bwd_bf16`) for 151k/262k vocabularies
//! - Zero-materialization `Q4` / `Q8` QLoRA, `LoRA+`, and `8-bit` block-quantized AdamW
//! - Single-process zero-copy KV-cached autoregressive rollout generation with exact per-token
//!   `sampling_logprob`, Shannon `entropy`, and `kl_sample_train` numerical hygiene
//! - Generative `GRPO` / `RLOO` / `Dr. GRPO` and `DPO` post-training
//! - In-memory adapter snapshots (`snapshot` / `restore_snapshot`), atomic full-state checkpoints
//!   (`save_state` / `load_state`), and GPU OOM automatic `micro_batch` backoff
//!
//! All modules except the single isolated read-only `mmap` helper in [`tok_cache`] remain strictly
//! `#![forbid(unsafe_code)]`.
#![deny(unsafe_code)]

pub mod agent_rl;
pub mod alignment;
pub mod artifact;
pub mod asr_train;
pub mod backbone_dispatch;
pub mod backbone_registry;
pub mod batch_jsonl;
pub mod checkpoint;
pub mod checkpointing;
pub mod composable;
pub mod compute;
pub mod config;
pub mod continuous_batch;
pub mod data;
pub mod decision;
mod decoder;
pub mod diagnostics;
pub mod dus;
pub mod error;
pub mod eval;
pub mod eval_harness;
pub mod fp8_delayed;
pub mod full;
pub mod gemma4_train;
pub mod gguf_export;
pub mod infer;
pub mod inspect;
pub mod job;
pub mod lora;
pub mod merge;
pub mod merge_ensemble;
pub mod model;
pub mod moe_recipes;
pub mod multimodal;
pub mod nemotron_train;
pub mod packing;
pub mod paged_kv;
pub mod plan;
pub mod prefix_cache;
pub mod probe;
pub mod qwen4_train;
pub mod recipe_config;
pub mod recipe_v2;
pub mod recipes;
pub mod reranker;
pub mod reranker_teacher;
pub mod reward;
pub mod reward_py;
pub mod rl;
pub mod rl_policy;
pub mod sampler;
pub mod shared_bridge;
pub mod shared_rl;
pub mod step_graph;
pub mod synth_factory;
pub mod telemetry;
pub mod template;
pub mod tok_cache;
pub mod token_microscope;
pub mod trace_import;

pub use agent_rl::{
    AllowlistSubprocessTool, CalculatorTool, EpisodeSpan, EpisodeSpanRole, GroupAdvantageKind,
    JsonStoreTool, MultiTurnEpisode, RegexValidateTool, RolloutBatchPlan, ToolCall, ToolEnv,
    ToolExecutionResult, ToolRegistry, build_assistant_only_loss_mask, compute_group_advantages,
    format_tool_response, parse_tool_call, plan_batched_rollouts, run_multi_turn_episode,
    run_multi_turn_episode_with_counter,
};
pub use alignment::{
    DistillationConfig, PpoMetrics, RewardModel, bradley_terry_reward_loss, distillation_loss,
    kto_loss, orpo_loss, ppo_actor_critic_loss, simpo_loss,
};
pub use artifact::{
    ARTIFACT_MANIFEST_FILE, ARTIFACT_SCHEMA_V1, ArtifactEvalSummary, ArtifactFileEntry,
    ArtifactKind, ArtifactManifestV1, ArtifactProbe, ArtifactVerifyOptions, ArtifactVerifyReport,
    SealArtifactParams, build_artifact_probe, canonical_probe_messages, compute_template_digests,
    encode_text_with_tokenizer_file, read_artifact_manifest, reseal_artifact_files,
    seal_artifact_dir, sha256_hex_bytes, sha256_hex_file, verify_artifact_dir,
};
pub use asr_train::{
    AsrArchKind, AsrPairExample, AutAsrAudioSource, AutAsrEpochMetrics, AutAsrExportDtype,
    AutAsrExportReport, AutAsrModelSpec, AutAsrSample, AutAsrStepMetrics, AutAsrTeacher,
    AutAsrTextDecoder, AutAsrTrainConfig, AutAsrTrainPlan, AutAsrTrainer, LoraFoldReport,
    MultimodalSequence, WHISPER_HOP_LENGTH, WHISPER_N_FFT, WHISPER_SAMPLE_RATE,
    WhisperMelExtractor, build_multimodal_sequence, compute_response_topk_kl, detect_asr_arch,
    encode_asr_target_tokens, estimate_aut_asr_plan, extract_asr_mel_tensor,
    extract_whisper_mel_f32, find_assistant_response_start, fold_lora_into_parameters,
    format_asr_colt_metric_line, format_asr_response_text, internal_to_adapter_key,
    internal_to_hf_full_key, load_asr_pairs_jsonl, load_asr_samples_for_model_dir,
    load_asr_tokenizer_from_dir, parse_submodule_policy, parse_wav_bytes_mono_16k,
    read_wav_mono_16k, step_warmup_cosine_lr,
};
pub use backbone_dispatch::{
    DetectedBackboneSpec, MoeTrainBackbone, UnifiedBackboneTrainConfig, UnifiedBackboneTrainReport,
    detect_backbone_spec_from_config_json, export_unified_backbone_artifact,
    load_unified_backbone_weights, train_unified_backbone,
};
pub use backbone_registry::{
    BackboneCapabilities, BackboneFamily, BackboneRegistry, TrainableBackbone,
};
pub use batch_jsonl::{
    BatchInferColtMetric, BatchJsonlInputRecord, BatchJsonlOutputRecord, ResumableJsonlWriter,
    ResumeRecoveryReport, format_batch_infer_colt_metric, load_batch_jsonl_inputs,
    prepare_resumable_jsonl_output,
};
pub use checkpoint::{
    AsyncCheckpointStats, AsyncCheckpointWriter, TrainingResumeMeta, run_with_oom_backoff,
    write_atomic_dir, write_atomic_dir_with,
};
pub use checkpointing::{
    CheckpointingMode, estimate_layer_full_activation_bytes,
    estimate_layer_selective_activation_bytes,
};
pub use composable::{
    AnchorSelfKlLoss, ChunkedTopkKdLoss, CompositeLoss, KtoLoss, LogZAnchorLoss, LossContext,
    LossOutput, LossTerm, OfflineTopkCacheTeacher, OfflineTopkRecord, OnlineChunkedTeacher,
    OrpoLoss, PairwiseMarginLoss, ParamGroupRule, QatModuleRule, QatModuleSpec, QatRecipe,
    QatRuleAction, QatSchemeConfig, ResolvedParamGroupPolicy, SftCceLoss, SimPoLoss,
    SubspaceWeightGroup, SubspaceWeightTable, TeacherProvider, TeacherTopKBatch, VocabIndexMap,
    WeightedDpoLoss, glob_match,
};
pub use compute::{
    ComputeTarget, ResolvedComputePlan, format_colt_metric_line, format_colt_metric_line_with_fp8,
    render_colt_queue_spec, resolve_compute_target,
};
pub use config::{CausalLmConfig, CausalLmFamily, LayerAttnKind, LayerAttnSpec};
pub use continuous_batch::{
    BatchRequest, CompletedRequest, ContinuousBatchConfig, ContinuousBatchEngine,
    ContinuousBatchStats, DECODE_BATCH_BUCKETS, FinishReason, select_decode_bucket,
};
pub use data::{
    CausalExample, ChatMessage, DatasetSamplePreview, DetectedDatasetKind, DpoExample,
    GrpoPromptExample, count_parquet_rows, detect_dataset_kind, load_dpo_dataset, load_dpo_jsonl,
    load_grpo_dataset, load_grpo_jsonl, load_sft_dataset, load_sft_jsonl,
    load_sft_jsonl_with_template, pack_examples_by_token_budget, pack_indices_by_token_budget,
    preview_dataset_samples, tokenize_chat_messages,
};
pub use decision::{
    ComputeAdvice, DeploymentTarget, RecommendedMethod, SmartTrainAdvisor,
    SmartTrainRecommendation, SmartTrainRequest, count_model_params_from_config_json,
    count_model_params_from_value,
};
pub use diagnostics::{
    DatasetHealthReport, HealthDiagnostic, HealthSeverity, StabilityAction, StabilityGuard,
    audit_dataset_health,
};
pub use dus::{
    DusLayerSource, DusReport, DusSpec, apply_dus_to_safetensors, verify_dus_step0_identity,
};
pub use error::{LmTrainError, Result};
pub use eval::{
    EvalCandidateSpec, EvalCandidateSummary, EvalRegressionItem, EvalSampleOutcome,
    EvalSuiteReport, JudgeChoice, JudgePairOutcome, JudgeSummary, JudgeVerdict,
    aggregate_judge_verdict, build_judge_prompt, parse_judge_response, run_eval_suite,
    run_eval_suite_with_baseline, summarize_judge_outcomes,
};
pub use eval_harness::{
    CurriculumExportReport, EvalCaseStatus, TagEvalSummary, TaskEvalCase, TaskEvalCaseDiff,
    TaskEvalGateConfig, TaskEvalGateReport, compute_wer, evaluate_task_gate,
    export_failed_cases_to_curriculum, load_task_eval_cases_jsonl,
};
pub use fp8_delayed::{
    Fp8DelayedState, Fp8ProjKind, Fp8ProjScaleSnapshot, Fp8StepTelemetry, Fp8TrainConfig,
    Fp8TrainPath, Fp8TrainStats, TrainPrecision,
};
pub use full::{
    BlockPrecisionMode, BlockQuantStats, CausalFullConfig, CausalFullTrainer, ChunkedDistillConfig,
    DeviceTeacherTopK, DistillStepStats, EmbeddedSpan, EmbeddedSpanBackwardOutput,
    FullWeightSnapshot, MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE, TeacherForwardScratch,
    extract_teacher_topk_from_model_1mib, extract_teacher_topk_with_scratch_1mib,
    quantize_dequantize_mxfp8_block32, quantize_dequantize_nvfp4_block16,
};
pub use gemma4_train::{
    Gemma4DecoderLayer, Gemma4TrainConfig, Gemma4TrainModel, Gemma4VisionTrainConfig,
    Gemma4VisionTrainTower,
};
pub use gguf_export::{
    GgufExportConfig, GgufExportReport, GgufHeaderSummary, GgufQuantType,
    export_safetensors_to_gguf, map_hf_name_to_gguf, parse_gguf_header, quantize_q4_0_blocks,
    quantize_q8_0_blocks,
};
pub use infer::{AdapterInfo, CartridgeInfo, CausalLmInferenceEngine, validate_registry_name};
pub use inspect::{
    CleanDatasetSummary, DatasetInspectionReport, LeakageReport, analyze_tokenized_examples,
    check_train_eval_leakage, clean_sft_dataset_to_jsonl, dedup_jsonl_file,
    estimate_auto_max_seq_len, inspect_sft_dataset, inspect_sft_dataset_from_model_dir,
    inspect_sft_dataset_with_eval_from_model_dir,
};
pub use job::{
    AutoSftPlan, BeforeAfterSample, SftJobConfig, SftJobReport, TrainJobEvent,
    derive_auto_sft_config, run_sft_job, run_sft_job_dataset, split_train_val,
    split_train_val_indices,
};
pub use lora::{
    CausalForwardOutput, CausalLoraConfig, CausalLoraTrainer, CausalStepStats, LoraAdapterSnapshot,
    LoraTarget, OptimStepStats, SplitMix64, read_peft_adapter_metadata,
};
pub use merge::{MergeReport, merge_peft_to_safetensors};
pub use merge_ensemble::{
    DareConfig, EnsembleMergeReport, NullspaceGraftConfig, TiesConfig, merge_dare,
    merge_model_soup, merge_nullspace_graft, merge_ties, nullspace_orthogonal_graft_matrix,
};
pub use model::{
    BaseQuantMode, CausalDecoderLayer, CausalLmModel, LinearWeight, should_keep_bf16_for_dynamic_q4,
};
pub use moe_recipes::{
    DoraLinearLayer, MoeCausalLm, MoeLmConfig, MoeLmForwardOutput, MoeTransformerBlock,
};
pub use multimodal::{
    AuTAudioTower, AuTAudioTowerConfig, DecodedRgbImage, HARD_MAX_IMAGES_PER_EXAMPLE, ImageGridThw,
    ImagePreprocessConfig, LlmTrainPolicy, ModalityEncoder, MultimodalProjector, MultimodalWrapper,
    MultimodalWrapperConfig, NamedOptimParam, NamedTrainableParam, PatchEmbedMode, PolicyLinear,
    PreprocessedImage, ProjectorTrainPolicy, VisionArchKind, VisionMlpKind, VisionNormKind,
    VisionPosEmbKind, VisionTowerConfig, VisionTowerEncoder, VisionTrainPolicy, VlmDataConfig,
    VlmEpochMetrics, VlmExportReport, VlmImageSpan, VlmModelSpec, VlmSftConfig, VlmSftExample,
    VlmSftTrainer, VlmStepMetrics, VlmSubmoduleConfig, VlmTrainReport, build_mrope_3d_positions,
    build_sinusoidal_2d_pos_emb, compute_dynamic_resolution, decode_base64, decode_data_uri_image,
    decode_image_bytes, encode_rgb8_png, format_vlm_colt_metric_line, load_vlm_sft_jsonl,
    load_vlm_sft_jsonl_for_model_dir, parse_vlm_jsonl_line, preprocess_image,
    resolve_image_sandbox_root, validate_and_load_image_source,
};
pub use nemotron_train::{NemotronBlockKind, NemotronTrainConfig, NemotronTrainModel};
pub use packing::{
    PackedVarlenBin, VarlenPackConfig, VarlenPackSummary, build_block_diagonal_causal_mask,
    pack_varlen_sequences, verify_zero_cross_doc_leakage,
};
pub use paged_kv::{
    BlockId, BlockLease, KvCacheDType, PagedKvCache, PagedKvStats, compute_auto_kv_blocks,
};
pub use plan::{
    RecommendedTarget, TrainPlanMode, TrainPlanRequest, TrainingPlan, count_jsonl_examples,
    estimate_training_plan,
};
pub use prefix_cache::{BlockHash, RadixPrefixCache};
pub use probe::{
    LrFinderPoint, PreFlightProbeConfig, PreFlightProbeReport, recommend_lr_from_curve,
    run_preflight_probe,
};
pub use qwen4_train::{
    Qwen4LayerKind, Qwen4TrainConfig, Qwen4TrainModel, Qwen4VisionTrainConfig,
    Qwen4VisionTrainTower,
};
pub use recipe_config::{
    MAX_SWEEP_TRIALS, SweepGrid, SweepReport, SweepTrialOutcome, SweepTrialSpec, TrainRecipeConfig,
};
pub use recipe_v2::{
    DataSpecV2, DistSpecV2, GraphSpecV2, LossTermSpecV2, ModelSpecV2, OptimizerSpecV2,
    PrecisionSpecV2, ProfileSpecV2, SubmodulePolicy, TRAIN_RECIPE_SCHEMA_VERSION, TeacherSpecV2,
    TrainLoopSpecV2, TrainMethodV2, TrainRecipeV2,
};
pub use recipes::{
    CartridgeConfig, CartridgeExample, CartridgeStepStats, CartridgeTrainer, ModelRouter,
    ModelRouterConfig, RouterEvalMetrics, RouterExample, RouterPrediction, RouterSpec,
    TopKTeacherTarget, extract_truncated_hidden, load_router_jsonl,
};
pub use reranker::{
    BidirectionalRerankerModel, RerankerConfig, RerankerEpochMetrics, RerankerEvalMetrics,
    RerankerExportReport, RerankerGroupRecord, RerankerTrainConfig, RerankerTrainer,
    TokenizedRerankerGroup, load_reranker_jsonl, load_reranker_jsonl_with_model_dir,
    load_reranker_records_jsonl, tokenize_reranker_group,
};
pub use reranker_teacher::{
    TeacherScoreConfig, normalize_and_blend_teacher_scores, save_reranker_records_jsonl,
    score_reranker_records_with_teacher,
};
pub use reward::{ExternalRewardVerifier, RewardVerifier};
pub use reward_py::PyScriptReward;
pub use rl::{
    AdvantageMode, DpoBatchStats, DpoEvalStats, DpoPairGrad, GenerativeGrpoConfig,
    GenerativeGrpoStats, GenerativeGrpoTrainer, GrpoEvalStats, GrpoSeqGrad, compute_advantages,
    compute_dpo_token_coeffs, compute_grpo_token_coeffs, dpo_step_batch, dpo_step_batch_with_ref,
    eval_dpo_dataset, eval_dpo_dataset_with_ref,
};
pub use rl_policy::{
    OverlongShapingConfig, PolicyLossKind, apply_overlong_soft_shaping, compute_policy_token_coeffs,
};
pub use sampler::{
    CausalSampler, GeneratedRollout, SampledToken, SamplingParams, sample_from_logits_f64,
};
pub use shared_bridge::{
    RolloutPhase, SharedBaseModelBridge, SharedBridgeMemoryReport, SharedLayerLora,
    SharedLoraOverlay, SharedLoraProj, TrainPhase,
};
pub use shared_rl::{
    OnPolicyDistillConfig, SharedGrpoStepStats, SharedGrpoTrainer, SharedOnPolicyDistillStats,
    SharedOnPolicyDistillTrainer, eval_teacher_token_logprobs_1mib,
};
pub use step_graph::{
    ACCUM_MICRO_STEP_GRAPH_MODE, ACCUM_OPTIM_STEP_GRAPH_MODE, ACCUM_ZERO_GRAD_GRAPH_MODE,
    DEFAULT_MAX_CACHED_BUCKETS, DEFAULT_STEP_GRAPH_BUCKETS, FULL_STEP_SFT_GRAPH_MODE, StepGraphKey,
    StepGraphStats, TrainStepGraph, TrainStepGraphConfig, TrainStepGraphState, TrainStepOutcome,
    bucket_token_len, select_bucket_len,
};
pub use synth_factory::{
    SynthCandidate, SynthFactoryConfig, SynthFactoryReport, SynthPromptBatch, cosine_similarity,
    deterministic_text_embedding, load_synth_batches_jsonl, run_synth_factory,
};
pub use telemetry::{
    HardwareComputeEnvelope, MetricRecord, MetricsWriter, ModelCardSpec, RlCollapseMonitor,
    StepComputeTelemetry, estimate_step_compute_telemetry, write_model_card,
};
pub use template::ChatTemplate;
pub use tensa_autograd::Fp8ScaleSnapshot;
pub use tok_cache::{
    SftDataset, TOK_CACHE_FORMAT_VERSION, TokenizedDataset, TokenizedDatasetMeta,
    compute_source_fingerprint, compute_tokenizer_fingerprint, default_tok_cache_dir,
    is_tok_safetensors_path, load_or_build_tokenized_dataset, pack_sft_dataset_from_model_dir,
};
pub use token_microscope::{
    TokenMaskInspection, TokenMaskSpan, inspect_token_loss_mask,
    inspect_token_loss_mask_from_model_dir,
};
pub use trace_import::{TraceImportConfig, TraceImportReport, import_production_traces};

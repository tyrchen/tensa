//! Looped Qwen3.5-2B language model, exact FP32 sampler, three-stage FSM, and `DSpark`
//! speculative drafter running on native Apple Metal 3/4 (`clade:DES-438`).

pub mod dspark;
pub mod dspark_model;
pub mod error;
pub mod model;
pub mod sampler;
pub mod stages;

pub use dspark::{DSparkConfig, VerifyOutcome, verify_speculative_block};
pub use dspark_model::{DSparkDrafter, DSparkLayerWeights, DSparkState};
pub use error::{LmError, LmResult};
pub use model::{
    FullAttnLayerWeights, GdnLayerWeights, LmState, LoopBoundaryWeights, LoopedQwen35Config,
    LoopedQwen35Model, PhysicalLayerWeights, SpecVerifyCapture, StageBlockLogits,
};
pub use sampler::{
    DeterministicRng, VocabLayout, apply_stage_vocab_mask, apply_window_repetition_penalty,
    sample_from_distribution, sample_from_logits, sample_music_sliced, truncated_distribution,
    truncated_music_distribution,
};
pub use stages::{
    MAX_ABC_TOKENS, MAX_PLAN_RETRIES, MAX_PLAN_TOKENS, MIN_AUTOMATIC_DURATION_SECS,
    PLAN_RETRY_SEED_STRIDE, PlanMetadata, PlanOverrides, SYSTEM_PROMPT, apply_plan_overrides,
    build_chat_prompt, build_music_stage_prefix, build_plan_prefix, completed_abc_prefix,
    parse_plan_yaml, plan_retry_seed,
};

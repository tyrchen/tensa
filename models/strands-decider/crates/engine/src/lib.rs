//! Native Metal 4 / CUDA Gemma 4 Strands Decider v2 System-1 structured decision engine
//! (`E2B` / `E4B` / `12B` / `31B`) for `tensa` (`clade:RFC-135`).
#![forbid(unsafe_code)]

pub mod codes;
pub mod config;
pub mod error;
pub mod head_train;
pub mod kernels;
pub mod lora_train;
pub mod model;
pub mod params;
pub mod prompt;
pub mod readout;
pub mod request;
pub mod rl_train;
pub mod vision;

pub use config::{
    DecisionConfig, Gemma4DeciderTextConfig, Gemma4VisionConfig, LayerAttentionType,
    StrandsDeciderConfig,
};
pub use error::{Result, StrandsDeciderError};
pub use head_train::{
    EvalMetrics, HeadArch, HeadExample, HeadFitReport, HeadInit, HeadTarget, HeadTrainConfig,
    HeadWeights, QuestionFeatures, TrainedHead, compute_metrics, evaluate_zero_shot, fit_head,
};
pub use kernels::{Gemma4DeciderKernels, StrandsDeciderBackend};
pub use lora_train::{
    LoraConfig, LoraEvalOutput, LoraExample, LoraStepStats, LoraTarget, LoraTrainer, OptimStepStats,
};
pub use model::{BaseQuantMode, StrandsDeciderModel};
pub use prompt::{RenderedQuestion, RenderedRequest, render_content, render_request};
pub use readout::{code_probabilities, derive_confidence, derive_score_confidence, format_answer};
pub use request::{
    CriteriaValue, DecideRequest, DecideResponse, DecideUsage, DecisionAnswer, NormalisedQuestion,
    OrderedMap, QuestionKind, QuestionSpec,
};
pub use rl_train::{
    AdvantageMode, GrpoGradOutput, RlBatchStats, RlConfig, RlTrainer, RolloutGroup,
    exact_expected_reward_loss_and_grad, grpo_loss_and_grad,
};
pub use vision::{PreparedImage, decode_and_prepare_image, resized_size, soft_tokens};

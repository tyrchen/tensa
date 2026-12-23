//! High-ROI lightweight post-training recipes (`Model Router` and `Context Cartridge`, Stage C).
#![forbid(unsafe_code)]

pub mod cartridge;
pub mod router;

pub use cartridge::{
    CartridgeConfig, CartridgeExample, CartridgeStepStats, CartridgeTrainer, TopKTeacherTarget,
};
pub use router::{
    ModelRouter, ModelRouterConfig, RouterEvalMetrics, RouterExample, RouterPrediction, RouterSpec,
    extract_truncated_hidden, load_router_jsonl,
};

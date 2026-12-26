//! Pure-Rust GPU `Kokoro-CFM-Vocos24k` bilingual voice cloning & synthesis engine on `tensa`.
//!
//! Combines:
//! 1. Frozen pretrained `Kokoro-82M-v1.1-zh` bilingual frontend (`ALBERT` + `TextEncoder` +
//!    `ProsodyPredictor`) for authentic Mandarin tones, English stress, and sentence-level prosody;
//! 2. Jointly trained bidirectional `PriorNet` + `tensa-audio-train::CfmMelNet` (OT-CFM + CFG + GPU
//!    EMA) with multi-domain speaker isolation;
//! 3. Pretrained `tensa-audio-train::Vocos24k` zero-buzz 24 kHz neural vocoder.
#![forbid(unsafe_code)]

pub mod data;
pub mod kokoro_frontend;
pub mod model;

pub use data::{
    KokoroCfmClip, KokoroCfmDataset, KokoroFeatureCache, ProsodyStats, TrainingBatch, build_batch,
    build_inference_features, frame_positions, rescale_durs_to_hop256,
};
pub use kokoro_frontend::{
    FrontendProsody, KOKORO_HIDDEN_D, KOKORO_STYLE_D, KokoroFrontend, VoicepackBank,
};
pub use model::{
    IN_FEAT_DIM, KokoroCfmConfig, KokoroCfmModel, N_POS_FEAT, N_PROSODY_FEAT, PRIOR_DIM, SPK_DIM,
};

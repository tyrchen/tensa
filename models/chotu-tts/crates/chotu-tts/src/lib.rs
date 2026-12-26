//! Pure-Rust native GPU Chotu-TTS v0.3 / Pro 80 Hz streaming TTS model, 3-stage GAN+perceptual
//! trainer, and evaluator on `tensa` (Apple Metal & NVIDIA CUDA).
#![forbid(unsafe_code)]

pub mod cfm;
pub mod config;
pub mod data;
pub mod error;
pub mod eval;
pub mod losses;
pub mod predictor;
pub mod train;
pub mod vocoder;
pub mod vocos24k;
pub mod wespeaker;

pub use cfm::CfmMelNet;
pub use config::{PredictorConfig, VocoderConfig};
pub use data::{ChotuClip, ChotuDataset, pack_manifest_to_lance};
pub use error::{ChotuError, Result};
pub use predictor::ChotuV03Predictor;
pub use vocoder::ChotuV03Vocoder;
pub use vocos24k::Vocos24k;
pub use wespeaker::WeSpeakerResNet34;

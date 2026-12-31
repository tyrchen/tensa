//! Multimodal `AuT` (`Qwen3-ASR` style) Audio-Encoder + Projector + LLM Fine-Tuning Pipeline
//! (`clade:DES-545` §4.4).
//!
//! Wires [`crate::multimodal::AuTAudioTower`], [`crate::multimodal::MultimodalProjector`],
//! [`crate::multimodal::MultimodalWrapper`], and a policy-controlled LLM projection head into a
//! complete, generic ASR fine-tuning engine supporting:
//! - Automatic architecture detection (`auto`, `cohere`, `aut-asr`) from `config.json` /
//!   `voice_config.json`
//! - Independent per-submodule policies (`freeze | lora | dora | qat | full`) and per-submodule LR
//!   scaling across `(encoder, projector, llm)`
//! - Warm-starting from an existing adapter (`init_adapter`) and KL-to-base regularization
//!   (`kl_coef`)
//! - Pure-Rust RIFF/WAVE PCM decoding + 16 kHz log-Mel spectrogram extraction via `tensa-autograd`
//! - Zero-GPU static planning (`--plan` / `--dry-run`) and standard Safetensors export/reload.
#![forbid(unsafe_code)]

mod audio;
mod plan;
mod spec;
#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests;
mod trainer;

pub use audio::{
    AsrPairExample, AutAsrSample, encode_asr_target_tokens, extract_asr_mel_tensor,
    load_asr_pairs_jsonl, load_asr_samples_for_model_dir, parse_wav_bytes_mono_16k,
    read_wav_mono_16k,
};
pub use plan::{
    AutAsrEpochMetrics, AutAsrExportReport, AutAsrTrainConfig, AutAsrTrainPlan,
    estimate_aut_asr_plan,
};
pub use spec::{AsrArchKind, AutAsrModelSpec, detect_asr_arch, parse_submodule_policy};
pub use trainer::AutAsrTrainer;
pub(crate) use trainer::decode_safetensor_to_f32;

use crate::error::LmTrainError;

fn map_ag(e: tensa_autograd::AutogradError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_t(e: tensa_tensor::TensorError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

fn map_opt(e: tensa_optim::OptimError) -> LmTrainError {
    LmTrainError::Config(e.to_string())
}

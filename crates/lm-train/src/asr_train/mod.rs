//! Multimodal `AuT` (`Qwen3-ASR` style) Audio-Encoder + Projector + Full-Depth Causal Qwen3
//! Decoder Fine-Tuning, Mixed-Precision Delayed STE-QAT, and Cross-Model KD Pipeline
//! (`clade:DES-545` §4.4).
//!
//! Wires [`crate::multimodal::AuTAudioTower`], [`crate::multimodal::MultimodalProjector`],
//! [`crate::multimodal::MultimodalWrapper`], [`AutAsrTextDecoder`], and [`AutAsrTeacher`] into a
//! complete, generic ASR training engine supporting:
//! - Automatic architecture detection (`auto`, `cohere`, `aut-asr`) from `config.json` /
//!   `voice_config.json`
//! - Full N-layer causal Qwen3 decoder (GQA, RoPE, QK-Norm, SwiGLU MLP, RMSNorm, tied
//!   `embed_tokens`/`lm_head`) with differentiable `<|audio_pad|>` feature injection and strict
//!   assistant-response-only shifted causal CE masking
//! - Independent per-submodule policies (`freeze | lora | dora | qat | full`), per-submodule LR
//!   scaling, and mixed-precision delayed STE-QAT (`encoder_qat_bits`, `embed_qat_bits`,
//!   `llm_qat_bits`, `qat_group_size`, `qat_start_step`)
//! - Cross-model Teacher→Student online Top-K logit KL distillation with FP32 LoRA folding and
//!   per-example `skip_kd` silence masking
//! - Real HuggingFace `thinker.*` Safetensors weight loading and clean unwrapped FP16/BF16 or
//!   `tensa-qwen3-asr` LoRA export/reload.
#![forbid(unsafe_code)]

mod audio;
mod decoder;
mod distill;
mod io;
mod mel;
#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod parity_ref_tests;
#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod parity_tests;
#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod perf_tests;
mod plan;
mod spec;
#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used, clippy::expect_used)]
mod tests;
mod tokenizer;
mod trainer;

pub use audio::{
    AsrPairExample, AutAsrAudioSource, AutAsrSample, MultimodalSequence, build_multimodal_sequence,
    encode_asr_target_tokens, find_assistant_response_start, format_asr_response_text,
    load_asr_pairs_jsonl, load_asr_samples_for_model_dir, parse_wav_bytes_mono_16k,
    read_wav_mono_16k,
};
pub use decoder::AutAsrTextDecoder;
pub use distill::{AutAsrTeacher, compute_response_topk_kl, compute_weighted_response_topk_kl};
pub(crate) use io::decode_safetensor_to_f32;
pub use io::{
    LoraFoldReport, fold_lora_into_parameters, internal_to_adapter_key, internal_to_hf_full_key,
};
pub use mel::{
    WHISPER_HOP_LENGTH, WHISPER_N_FFT, WHISPER_SAMPLE_RATE, WhisperMelExtractor,
    extract_asr_mel_tensor, extract_whisper_mel_f32,
};
pub use plan::{
    AutAsrEpochMetrics, AutAsrExportDtype, AutAsrExportReport, AutAsrStepMetrics,
    AutAsrTrainConfig, AutAsrTrainPlan, estimate_aut_asr_plan, format_asr_colt_metric_line,
};
pub use spec::{
    AsrArchKind, AutAsrModelSpec, DEFAULT_AUDIO_END_TOKEN_ID, DEFAULT_AUDIO_START_TOKEN_ID,
    DEFAULT_AUDIO_TOKEN_ID, DEFAULT_IM_END_TOKEN_ID, DEFAULT_IM_START_TOKEN_ID, detect_asr_arch,
    parse_submodule_policy,
};
pub use tokenizer::load_asr_tokenizer_from_dir;
pub use trainer::{AutAsrTrainer, step_warmup_cosine_lr};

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

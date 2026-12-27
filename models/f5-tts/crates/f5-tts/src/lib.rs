//! Pure-Rust GPU `F5-TTS` (`SWivid/F5-TTS` v1 Base) Diffusion Transformer (OT-CFM) inference
//! and LoRA fine-tuning engine on `tensa` (Metal 4 NAX & CUDA), built directly on `tensa-nn`
//! and `tensa-autograd` fused super-ops and paired with `tensa-audio-train::Vocos24k`.
#![forbid(unsafe_code)]

pub mod audio;
pub mod dit;
pub mod tokenizer;
pub mod voices;

pub use audio::{
    TARGET_RMS, TARGET_SR, compute_total_duration, decode_wav_bytes_24k_normalized,
    encode_wav_pcm16_24k_bytes, linear_resample, load_wav_24k_normalized, normalize_ref_text,
    normalize_rms_24k, synthesize_f5_clip,
};
pub use dit::{
    F5Config, F5DiT, MEL_LOG_FLOOR, PreparedRef, SampleProfile, epss_timesteps, vocos_mel_f5,
};
pub use tensa_nn::{LoraConfig, LoraLinear};
pub use tokenizer::{F5Tokenizer, normalize_zh_numbers};
pub use voices::{
    F5VoiceMeta, F5VoiceName, F5VoiceSnapshot, F5VoiceStore, LoadedF5Voice, MAX_LORA_BYTES,
    MAX_LORA_RANK, MAX_REF_TEXT_BYTES, MAX_REF_WAV_BYTES, SaveF5VoiceInput,
};

//! Backend-generic **Fun-CosyVoice 3.0** (`Fun-CosyVoice3-0.5B-2512`) native Rust inference
//! engine on `tensa-core` and `tensa-ops` (`clade:DES-526`, `clade:PLAN-120`).
//!
//! Zero Python, zero ONNX Runtime, `#![forbid(unsafe_code)]`, with deterministic Chinese/English
//! text normalization, protected `[pinyin]` / `[CMU]` pronunciation inpainting, portable
//! `CAMPPlus` speaker encoding, `SpeechTokenizerV3` (12L FSMN + FSQ 6561), `CosyVoice3LM`
//! (Qwen2.5-0.5B + RAS sampling), `CausalMaskedDiffWithDiT` (22L DiT + 10-step Euler ODE CFG),
//! `CausalHiFTGenerator` (24 kHz NSF + iSTFT), and atomic `.cv3_voice` profile caching.
#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]

pub mod audio;
pub mod config;
pub mod engine;
pub mod error;
pub mod flow;
pub mod frontend;
pub mod gpu;
mod gpu_accel;
mod gpu_conv;
pub mod gpu_flow;
pub mod gpu_flow_cache;
pub mod gpu_hift;
mod gpu_hift_weights;
pub mod gpu_lm;
pub mod hift;
pub mod lm;
pub mod special_tokens;
pub mod speech_tokenizer;
pub mod streaming;
pub mod voice_cache;
pub mod weights;

pub use config::{
    COSYVOICE3_ENDOFPROMPT_TOKEN_ID, COSYVOICE3_EOS_TOKEN_ID, COSYVOICE3_FILL_TOKEN_ID,
    COSYVOICE3_SAMPLE_RATE, COSYVOICE3_SOS_TOKEN_ID, COSYVOICE3_SPEECH_VOCAB,
    COSYVOICE3_TASK_ID_TOKEN_ID, CosyVoice3Config,
};
pub use engine::{CosyVoice3Engine, SynthesisRequest, SynthesisStats};
pub use error::{CosyVoice3Error, Result};
pub use flow::CausalMaskedDiffWithDiT;
pub use frontend::{
    ENDOFPROMPT_MARKER, MAX_INSTRUCT_BYTES, MAX_TEXT_BYTES, PromptTemplate, ValidatedInstruct,
    ValidatedText, normalize_text, split_sentences,
};
pub use gpu::{CosyGpuAccelerator, CosyGpuRuntime, GpuEngineOps};
pub use gpu_flow_cache::FlowStreamCache;
pub use hift::{CausalHiFTGenerator, HiFtStreamState};
pub use lm::{CosyVoice3Lm, HARD_MAX_SPEECH_TOKENS, LmGenerationOutput, LmKvCache, ras_sampling};
pub use speech_tokenizer::{FsqQuantizer, SpeechTokenizerV3};
pub use streaming::{
    AudioChunk, BiStreamSession, CloseReason, SessionId, SessionPhase, StreamEvent,
};
pub use voice_cache::{VoiceProfile, VoiceProfileCache, audio_sha256_hex, validate_voice_id};
pub use weights::{F32Tensor, QuantizedMatrix, RawLinear, WeightStore};

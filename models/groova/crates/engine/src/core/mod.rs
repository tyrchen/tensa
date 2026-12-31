//! Core domain configuration, error, request validation, tokenizer, and 48 kHz stereo WAV modules.

pub mod config;
pub mod error;
pub mod tokenizer;
pub mod types;
pub mod wav;

pub use config::{
    AudioEncoderConfig, CfmConfig, DiTConfig, GROOVA_AUDIO_CHANNELS, GROOVA_FRAME_RATE,
    GROOVA_SAMPLE_RATE, GROOVA_SAMPLES_PER_FRAME, GroovaConfig, GroovaSpecialTokens, MsvaeConfig,
    Qwen25Config, ResolvedCheckpoint, RootManifest, safe_join,
};
pub use error::{GroovaError, Result};
pub use tokenizer::{GroovaTokenizer, QWEN25_BASE_VOCAB_LIMIT};
pub use types::{
    GenerationOutput, GenerationRequest, MAX_INFERENCE_TIMESTEPS, MAX_LYRICS_BYTES,
    MAX_STYLE_PROMPT_BYTES, OdeSolver, Precision, ProgressEvent, StageTimings, StreamAudioChunk,
};
pub use wav::{
    encode_stereo_pcm16, encode_stereo_wav_bytes, pcm16_to_wav_bytes, write_stereo_wav_file,
};

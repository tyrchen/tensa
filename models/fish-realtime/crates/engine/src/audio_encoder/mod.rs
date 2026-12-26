//! Shared 16 kHz streaming log-mel frontend and 0.6B causal streaming audio encoder for Fish Audio
//! Realtime1-Mini (`clade:RFC-134`).
//!
//! Used by both `fish-atd` (`output_dim = 2560`) and `fish-thinker` (`output_dim = 2048`) on both
//! Apple Metal and NVIDIA CUDA.
pub mod config;
pub mod encoder;
pub mod error;
pub mod kernels;
pub mod mel;
pub mod params;

pub use config::{FishAudioEncoderConfig, feat_extract_output_len};
pub use encoder::{EncodedAudio, FishAudioEncoder};
pub use error::{FishAudioError, Result};
pub use kernels::{FishAudioBackend, FishAudioKernels, FishLinear, load_bf16_tensor};
pub use mel::{
    CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, DEFAULT_LOG10_FLOOR, F_MAX, F_MIN,
    HOP_LENGTH, LogMelSpectrogram, MelCalibration, N_FFT, N_FREQS, N_MELS, SAMPLE_RATE,
    StreamingLogMel, WIN_LENGTH, build_slaney_mel_fbanks, chunk_available_at_samples,
    frames_available, samples_needed,
};
pub use params::{
    AudioRopeParams, AudioSdpaParams, Conv2dParams, ConvPackParams, ElemParams, LayerNormParams,
    LinearParams,
};

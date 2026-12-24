//! Zero-PyTorch native GPU multimodal audio & edge neural TTS training engine
//! (`clade:RFC-146`, `clade:DES-481`).
//!
//! Runs identically on Apple Metal (2/3/4 NAX) and NVIDIA CUDA (`--features cuda`):
//! - [`VocosMini`]: 256x6 ConvNeXt + 512-pt shared-memory iSTFT pure neural vocoder (~2.66M params)
//! - [`AcousticMini`]: 4+4 bidirectional Pre-RMSNorm + RoPE + SwiGLU Transformer + Duration Conv1d
//!   + LengthRegulator (~3.82M params)
//! - [`GpuMelExtractor`] & [`GpuMultiResSpecLoss`]: GPU 24 kHz 80-Mel + 4-scale STFT spectral loss
//! - Native AdamW + global grad-norm clipping via `SharedTrainOps`
#![forbid(unsafe_code)]

pub mod acoustic;
pub mod data;
pub mod disc;
pub mod error;
pub mod param;
pub mod spectral;
pub mod trainer;
pub mod vocos;

pub use acoustic::{AcousticConfig, AcousticMini, build_length_reg_tables};
pub use data::{AudioExample, load_tcdat, write_wav_24k};
pub use disc::{CombinedDisc, DiscWorkspace};
pub use error::{AudioTrainError, Result};
pub use param::{
    AdamWWorkspace, DeviceAdamWWorkspace, GpuParam, adamw_clip_step, read_f32_tensor,
    save_params_safetensors,
};
pub use spectral::{
    GpuMelExtractor, GpuMultiResSpecLoss, HOP, MEL_NFFT, MelWorkspace, N_MEL, SR,
    SpecLossWorkspace, hann_window, make_mel_fb,
};
pub use trainer::{
    StageReport, TierCTrainConfig, TierCTrainReport, run_tierc_training,
    run_tierc_training_with_progress, synthesize_tierc_wav,
};
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub use trainer::{run_tierc_training_default, synthesize_tierc_wav_default};
pub use vocos::{VocosConfig, VocosMini, VocosWorkspace};

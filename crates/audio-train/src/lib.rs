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
pub mod acoustic_cfm;
pub mod data;
pub mod disc;
pub mod error;
pub mod kokoro;
pub mod kokoro_train;
pub mod mel_adapter;
pub mod nsf_vocoder;
pub mod param;
pub mod spectral;
pub mod trainer;
pub mod trainer_v2;
pub mod utmos;
pub mod verify;
pub mod vocos;
pub mod vocos24k;

pub use acoustic::{AcousticConfig, AcousticMini, build_length_reg_tables};
pub use acoustic_cfm::{
    AcousticCfm, AcousticCfmConfig, AcousticCfmLosses, denorm_f0_host, interpolate_f0_host,
};
pub use data::{
    AudioExample, Mel256Dataset, Mel256Example, load_mel256, load_tcdat, write_wav_24k,
};
pub use disc::{CombinedDisc, DiscWorkspace};
pub use error::{AudioTrainError, Result};
pub use nsf_vocoder::{
    GEN_HOP, GEN_NFFT, GEN_NFREQ, N_HARMONICS, NsfIstftNetMini, NsfVocWorkspace,
    compute_har_spec_host,
};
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
pub use trainer_v2::{
    AcousticCfmTrainConfig, NsfVocTrainConfig, run_acoustic_cfm_mel256_training,
    run_acoustic_cfm_training, run_nsf_voc_training,
};
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub use trainer_v2::{
    run_acoustic_cfm_mel256_training_default, run_acoustic_cfm_training_default,
    run_nsf_voc_training_default, synthesize_v2_wav_default,
};
#[cfg(feature = "cuda")]
/// Default GPU backend for `tensa-audio-train` convenience entrypoints (`CudaContext` when
/// `--features cuda` is enabled).
pub type DefaultAudioBackend = tensa_cuda::CudaContext;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
/// Default GPU backend for `tensa-audio-train` convenience entrypoints (`MetalContext` on macOS).
pub type DefaultAudioBackend = tensa_metal::MetalContext;

#[cfg(any(target_os = "macos", feature = "cuda"))]
pub(crate) fn default_audio_device() -> Result<std::sync::Arc<DefaultAudioBackend>> {
    #[cfg(feature = "cuda")]
    let dev = std::sync::Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = std::sync::Arc::new(tensa_metal::MetalContext::new()?);
    Ok(dev)
}

pub use vocos::{VocosConfig, VocosMini, VocosWorkspace};

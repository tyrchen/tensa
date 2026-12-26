//! Zero-PyTorch native GPU audio training building blocks & verification primitives
//! (`clade:RFC-146`, `clade:DES-481`).
//!
//! Runs identically on Apple Metal and NVIDIA CUDA (`--features cuda`), providing
//! model-agnostic audio primitives:
//! - [`GpuMelExtractor`] & [`GpuMultiResSpecLoss`]: GPU 24 kHz 80-Mel + 4-scale STFT spectral loss
//! - [`CombinedDisc`] & [`DiscWorkspace`]: standard HiFi-GAN MPD `[2,3,5,7,11]` + MRD `(512, 1024,
//!   2048)` discriminators with WeightNorm Conv2d, Hinge/LSGAN, and feature matching
//! - [`utmos::Utmos22`]: native GPU Wav2Vec2-Base + BiLSTM neural MOS evaluator
//! - [`verify`]: Welch PSD spectral buzz/spike audit, YIN F0 & cadence audit, normalized CER
//! - [`GpuParam`] & [`DeviceAdamWWorkspace`]: GPU parameter and zero-sync AdamW wrappers
#![forbid(unsafe_code)]

pub mod data;
pub mod disc;
pub mod error;
pub mod param;
pub mod spectral;
pub mod utmos;
pub mod verify;

pub use data::{AudioExample, load_tcdat, write_wav_24k, write_wav_mono};
pub use disc::{CombinedDisc, DiscWorkspace};
pub use error::{AudioTrainError, Result};
pub use param::{
    AdamWWorkspace, DeviceAdamWWorkspace, GpuParam, adamw_clip_step, read_f32_tensor,
    save_params_safetensors,
};
pub use spectral::{
    GpuMelExtractor, GpuMultiResSpecLoss, HOP, MEL_NFFT, MelConfig, MelWorkspace,
    MultiResSpecConfig, N_MEL, SR, SpecLossWorkspace, StftResConfig, hann_window, make_mel_fb,
};

#[cfg(feature = "cuda")]
/// Default GPU backend for `tensa-audio-train` convenience entrypoints (`CudaContext` when
/// `--features cuda` is enabled).
pub type DefaultAudioBackend = tensa_cuda::CudaContext;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
/// Default GPU backend for `tensa-audio-train` convenience entrypoints (`MetalContext` on macOS).
pub type DefaultAudioBackend = tensa_metal::MetalContext;

/// Creates the default GPU backend device (`CudaContext` with `--features cuda`, `MetalContext` on
/// macOS).
///
/// # Errors
/// Propagates GPU context initialization errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn default_audio_device() -> Result<std::sync::Arc<DefaultAudioBackend>> {
    #[cfg(feature = "cuda")]
    let dev = std::sync::Arc::new(tensa_cuda::CudaContext::with_ordinal(0)?);
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = std::sync::Arc::new(tensa_metal::MetalContext::new()?);
    Ok(dev)
}

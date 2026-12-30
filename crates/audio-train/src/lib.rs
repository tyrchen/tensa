//! Zero-PyTorch native GPU audio training building blocks & verification primitives
//! (`clade:RFC-146`, `clade:DES-481`).
//!
//! Runs identically on Apple Metal and NVIDIA CUDA (`--features cuda`), providing
//! model-agnostic audio primitives:
//! - [`GpuMelExtractor`] & [`GpuMultiResSpecLoss`]: GPU 24 kHz 80-Mel + 4-scale STFT spectral loss
//! - [`AutogradSpecMelLoss`] & [`DiscGenBridgeFn`]: `tensa-autograd::Variable` differentiable
//!   Multi-Resolution STFT + Log-Mel loss and zero-copy [`CombinedDisc`] autograd bridge
//! - [`CombinedDisc`] & [`DiscWorkspace`]: standard HiFi-GAN MPD `[2,3,5,7,11]` + MRD `(512, 1024,
//!   2048)` discriminators with WeightNorm Conv2d, Hinge/LSGAN, and feature matching
//! - [`vocos24k::Vocos24k`]: native GPU `Vocos-mel-24khz` neural vocoder & 100-bin Mel extractor
//! - [`cfm::CfmMelNet`] & [`cfm::ConvNeXtBlockFilm`]: Optimal-Transport Conditional Flow Matching
//!   (OT-CFM) velocity field with CFG, sway-scheduled Euler ODE sampling, and GPU EMA updates
//! - [`wespeaker::WeSpeakerResNet34`]: differentiable GPU speaker embedder & cosine similarity loss
//! - [`utmos::Utmos22`]: native GPU Wav2Vec2-Base + BiLSTM neural MOS evaluator
//! - [`verify`]: Welch PSD spectral buzz/spike audit, YIN F0 & cadence audit, normalized CER
//! - [`GpuParam`] & [`DeviceAdamWWorkspace`]: GPU parameter and zero-sync AdamW wrappers
#![forbid(unsafe_code)]

pub mod augment;
pub mod autograd_loss;
pub mod cfm;
pub mod data;
pub mod disc;
pub mod error;
pub mod flywheel;
pub mod param;
pub mod spectral;
pub mod utmos;
pub mod verify;
pub mod vocos24k;
pub mod wespeaker;

pub use augment::{
    KALDI_FBANK_FLOOR, RealMicAugConfig, SpecAugmentConfig, real_mic_augment_fbank,
    spec_augment_fbank,
};
pub use autograd_loss::{
    AutogradSpecMelConfig, AutogradSpecMelLoss, DiscGenBridgeFn, delta_std_loss,
    make_unnormalized_mel_fb, masked_bce_logits, masked_l1, masked_mse,
};
pub use cfm::{
    CFM_SIGMA_MIN, CfmMelNet, ConvNeXtBlockFilm, MEL_NORM_MEAN, MEL_NORM_STD, denormalize_mel_var,
    ema_update, normalize_mel,
};
pub use data::{AudioExample, load_tcdat, write_wav_24k, write_wav_mono};
pub use disc::{CombinedDisc, DiscWorkspace};
pub use error::{AudioTrainError, Result};
pub use flywheel::{
    AudioRewardWeights, SynthesizedAsrCandidate, TtsRewardCandidate, TtsRewardFlywheelReport,
    TtsRewardGroup, TtsSynthJobSpec, TtsToAsrConfig, TtsToAsrReport, build_asr_dataset_from_tts,
    mine_tts_preference_dataset, plan_tts_synthesis_jobs, score_tts_candidate,
};
pub use param::{
    AdamWWorkspace, DeviceAdamWWorkspace, GpuParam, adamw_clip_step, read_f32_tensor,
    save_params_safetensors,
};
pub use spectral::{
    GpuMelExtractor, GpuMultiResSpecLoss, HOP, MEL_NFFT, MelConfig, MelWorkspace,
    MultiResSpecConfig, N_MEL, SR, SpecLossWorkspace, StftResConfig, hann_window, make_mel_fb,
};
pub use tensa_autograd::{
    CtcLossConfig, FusedBiasNormFn, FusedCtcLossFn, FusedDepthwiseConv1dFn, FusedLinearTdtLossFn,
    FusedRelPosSdpaFn, FusedSwooshFn, FusedTdtLossFn, FusedVq4dQatFn, RelPosSdpaConfig,
    SeqLossReduction, TdtLossConfig, Vq4dQatConfig, bias_norm, ctc_loss, depthwise_conv1d_btc,
    fake_quantize_vq4d_ste, linear_tdt_loss, rel_pos_sdpa, swash, swoosh_l, swoosh_r, tdt_loss,
};
pub use tensa_ops::{
    BiasNormParams, CtcLossParams, DepthwiseConv1dParams, RelPosSdpaParams, SharedSeqBlockFwdOps,
    SharedSeqBlockOps, SharedSeqLossOps, SwooshMode, SwooshParams, TdtLossParams, Vq4dQatParams,
};
pub use vocos24k::{
    VOCOS_DIM, VOCOS_HOP, VOCOS_INTER, VOCOS_LAYERS, VOCOS_NBINS, VOCOS_NFFT, VOCOS_NMELS,
    Vocos24k, VocosConvNeXtBlock, verify_vocos_golden,
};
pub use wespeaker::WeSpeakerResNet34;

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

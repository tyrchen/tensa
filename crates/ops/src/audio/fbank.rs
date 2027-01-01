//! Pure-Rust 16 kHz Kaldi Povey 80-bin Filterbank for `CAMPPlus` speaker encoding
//! (`clade:DES-526`, `clade:DES-605`).
//!
//! Delegates the zero-`libm` 512-point FFT and Kaldi Povey Mel filterbank extraction to
//! [`tensa_cpu_kernels::audio::KaldiFbank80`] so host and edge/WASM runtimes share one exact
//! implementation.
#![forbid(unsafe_code)]

use std::sync::LazyLock;

use tensa_core::{BackendError, Result};
use tensa_cpu_kernels::audio::{
    KALDI_FRAME_LEN, KALDI_FRAME_SHIFT, KALDI_MEL_FLOOR, KALDI_NUM_MELS, KALDI_PREEMPH,
    KALDI_SAMPLE_RATE, KaldiFbank80, N_BINS, N_FFT,
};

/// Input sample rate for Kaldi filterbank extraction (`16000` Hz).
pub const CAMP_FBANK_SAMPLE_RATE: u32 = KALDI_SAMPLE_RATE;
/// Frame window length in samples (`25 ms @ 16 kHz = 400`).
pub const CAMP_FBANK_FRAME_LEN: usize = KALDI_FRAME_LEN;
/// Frame hop length in samples (`10 ms @ 16 kHz = 160`).
pub const CAMP_FBANK_FRAME_SHIFT: usize = KALDI_FRAME_SHIFT;
/// Power-of-two FFT length (`512`).
pub const CAMP_FBANK_FFT_LEN: usize = N_FFT;
/// One-sided RFFT bin count (`512 / 2 + 1 = 257`).
pub const CAMP_FBANK_FREQ_BINS: usize = N_BINS;
/// Number of Kaldi Mel bins (`80`).
pub const CAMP_FBANK_NUM_MELS: usize = KALDI_NUM_MELS;
/// Kaldi preemphasis coefficient (`0.97`).
pub const CAMP_FBANK_PREEMPH: f64 = KALDI_PREEMPH;
/// Kaldi energy floor (`f32::EPSILON`).
pub const CAMP_FBANK_MEL_FLOOR: f64 = KALDI_MEL_FLOOR;

static KALDI_FBANK_80: LazyLock<KaldiFbank80> = LazyLock::new(KaldiFbank80::default);

/// Utterance-mean-normalized `CAMPPlus` filterbank matrix of shape `[1, num_frames, 80]`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CampPlusFbank {
    /// Row-major `f32` values of length `num_frames * num_mels`.
    pub data: Vec<f32>,
    /// Number of extracted time frames (`T`).
    pub num_frames: usize,
    /// Number of Mel bins (`80`).
    pub num_mels: usize,
}

/// Computes `campplus_fbank`: 80-bin Kaldi Povey log-Mel filterbank followed by utterance-level
/// cepstral mean normalization (`feat - mean(feat, axis=0)`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `audio_16k` has fewer than 400 samples (25 ms) or
/// contains non-finite values.
pub fn campplus_fbank(audio_16k: &[f32]) -> Result<CampPlusFbank> {
    if audio_16k.len() < CAMP_FBANK_FRAME_LEN {
        return Err(BackendError::InvalidArgs {
            kernel: "campplus_fbank",
            reason: format!(
                "16 kHz audio length {} is shorter than 1 frame ({CAMP_FBANK_FRAME_LEN} samples)",
                audio_16k.len()
            ),
        });
    }
    if audio_16k.iter().any(|s| !s.is_finite()) {
        return Err(BackendError::InvalidArgs {
            kernel: "campplus_fbank",
            reason: "16 kHz audio contains NaN or Inf".to_owned(),
        });
    }

    let (data, num_frames) =
        KALDI_FBANK_80
            .extract(audio_16k, true)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "campplus_fbank",
                reason: "fbank frame slice out of bounds".to_owned(),
            })?;

    Ok(CampPlusFbank {
        data,
        num_frames,
        num_mels: CAMP_FBANK_NUM_MELS,
    })
}

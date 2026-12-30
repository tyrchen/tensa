//! Strict float32 centered 4096-point inverse STFT matching EAR-VAE2 (`clade:RES-186` §5.1).

use std::sync::Arc;

use rayon::prelude::*;
#[cfg(test)]
use realfft::RealToComplex;
use realfft::{ComplexToReal, RealFftPlanner, num_complex::Complex32};

use crate::decoder::error::{DecoderError, DecoderResult};

/// Default EAR-VAE2 FFT size (`4096`).
pub const EAR_FFT_SIZE: usize = 4_096;
/// Default EAR-VAE2 hop size (`480`, 4 STFT frames = 1920 samples = 1 latent frame at 48 kHz).
pub const EAR_HOP_SIZE: usize = 480;

/// Reusable strict-FP32 centered iSTFT engine with periodic Hann windowing.
pub struct CenteredIstft {
    fft_size: usize,
    hop_size: usize,
    window: Vec<f32>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    #[cfg(test)]
    r2c: Arc<dyn RealToComplex<f32>>,
}

impl std::fmt::Debug for CenteredIstft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CenteredIstft")
            .field("fft_size", &self.fft_size)
            .field("hop_size", &self.hop_size)
            .finish_non_exhaustive()
    }
}

impl CenteredIstft {
    /// Constructs a centered iSTFT processor (`fft_size` must be even and `>= 16`, `hop_size > 0`).
    ///
    /// # Errors
    /// Returns [`DecoderError::Shape`] if parameters are invalid.
    pub fn new(fft_size: usize, hop_size: usize) -> DecoderResult<Self> {
        if fft_size < 16 || !fft_size.is_multiple_of(2) || hop_size == 0 || hop_size > fft_size {
            return Err(DecoderError::Shape(format!(
                "invalid iSTFT params: fft_size={fft_size}, hop_size={hop_size}"
            )));
        }
        let mut planner = RealFftPlanner::<f32>::new();
        let c2r = planner.plan_fft_inverse(fft_size);
        #[cfg(test)]
        let r2c = planner.plan_fft_forward(fft_size);

        // Periodic Hann window: `0.5 - 0.5 * cos(2 * pi * n / N)` for `n in 0..N`.
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let window: Vec<f32> = (0..fft_size)
            .map(|n| {
                let phase = 2.0 * std::f64::consts::PI * (n as f64) / (fft_size as f64);
                (0.5 - 0.5 * phase.cos()) as f32
            })
            .collect();

        Ok(Self {
            fft_size,
            hop_size,
            window,
            c2r,
            #[cfg(test)]
            r2c,
        })
    }

    /// Configured STFT hop size in samples.
    #[must_use]
    pub const fn hop_size(&self) -> usize {
        self.hop_size
    }

    /// Synthesizes mono FP32 PCM from NHWC real/imag spectrum `[stft_frames, n_bins, 2]` where
    /// `n_bins` is either `fft_size / 2` (2048, Nyquist zero-appended automatically) or
    /// `fft_size / 2 + 1` (2049).
    ///
    /// Returns exact `output_samples = stft_frames * hop_size` samples after trimming the centered
    /// `fft_size / 2` leading padding (`clade:RES-186` §5.1).
    ///
    /// # Errors
    /// Returns [`DecoderError`] on shape mismatch or FFT failure.
    pub fn inverse(
        &self,
        spec_ri: &[f32],
        stft_frames: usize,
        n_bins: usize,
    ) -> DecoderResult<Vec<f32>> {
        let half_bins = self.fft_size / 2;
        let full_bins = half_bins + 1;
        if n_bins != half_bins && n_bins != full_bins {
            return Err(DecoderError::Shape(format!(
                "expected n_bins={half_bins} or {full_bins}, got {n_bins}"
            )));
        }
        let expected_len = stft_frames.saturating_mul(n_bins).saturating_mul(2);
        if spec_ri.len() != expected_len {
            return Err(DecoderError::Shape(format!(
                "spectrum len {} != {stft_frames} * {n_bins} * 2 ({expected_len})",
                spec_ri.len()
            )));
        }
        if stft_frames == 0 {
            return Ok(Vec::new());
        }

        let pad = half_bins;
        let total_len = self.fft_size + (stft_frames - 1) * self.hop_size;
        let mut out = vec![0.0f32; total_len];
        let mut win_sq = vec![0.0f32; total_len];

        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0f32 / (self.fft_size as f32);
        let fft_size = self.fft_size;
        let c2r = Arc::clone(&self.c2r);

        // Compute all per-frame inverse FFTs in parallel across CPU cores, then overlap-add.
        let mut all_time_frames = vec![0.0f32; stft_frames * fft_size];
        all_time_frames
            .par_chunks_exact_mut(fft_size)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![Complex32::new(0.0, 0.0); full_bins],
                        c2r.make_scratch_vec(),
                    )
                },
                |(spectrum, scratch), (frame_idx, time_frame)| -> DecoderResult<()> {
                    let base = frame_idx * n_bins * 2;
                    for (bin, dst) in spectrum.iter_mut().take(n_bins).enumerate() {
                        let re = spec_ri.get(base + bin * 2).copied().unwrap_or(0.0);
                        let im = spec_ri.get(base + bin * 2 + 1).copied().unwrap_or(0.0);
                        *dst = Complex32::new(re, im);
                    }
                    if n_bins == half_bins
                        && let Some(nyq) = spectrum.last_mut()
                    {
                        *nyq = Complex32::new(0.0, 0.0);
                    }
                    if let Some(dc) = spectrum.first_mut() {
                        dc.im = 0.0;
                    }
                    if let Some(nyq) = spectrum.last_mut() {
                        nyq.im = 0.0;
                    }
                    c2r.process_with_scratch(spectrum, time_frame, scratch)
                        .map_err(|e| DecoderError::Istft(e.to_string()))?;
                    Ok(())
                },
            )?;

        for (frame_idx, time_frame) in all_time_frames.chunks_exact(fft_size).enumerate() {
            let dst_start = frame_idx * self.hop_size;
            if let (Some(o_slice), Some(w_slice)) = (
                out.get_mut(dst_start..dst_start + fft_size),
                win_sq.get_mut(dst_start..dst_start + fft_size),
            ) {
                for (((o, ws), &t), &w) in o_slice
                    .iter_mut()
                    .zip(w_slice.iter_mut())
                    .zip(time_frame.iter())
                    .zip(self.window.iter())
                {
                    *o += (t * inv_n) * w;
                    *ws += w * w;
                }
            }
        }

        for (o, &ws) in out.iter_mut().zip(win_sq.iter()) {
            if ws > 1e-11 {
                *o /= ws;
            }
        }

        let target_samples = stft_frames * self.hop_size;
        let mut trimmed = vec![0.0f32; target_samples];
        let avail = total_len.saturating_sub(pad).min(target_samples);
        if let (Some(dst), Some(src)) = (trimmed.get_mut(..avail), out.get(pad..pad + avail)) {
            dst.copy_from_slice(src);
        }
        Ok(trimmed)
    }

    #[cfg(test)]
    fn forward_for_test(&self, signal: &[f32]) -> Vec<f32> {
        let pad = self.fft_size / 2;
        let n_frames = signal.len() / self.hop_size;
        let padded_len = self.fft_size + (n_frames - 1) * self.hop_size;
        let mut padded = vec![0.0f32; padded_len];
        let copy_len = signal.len().min(padded_len - pad);
        if let (Some(dst), Some(src)) =
            (padded.get_mut(pad..pad + copy_len), signal.get(..copy_len))
        {
            dst.copy_from_slice(src);
        }

        let full_bins = self.fft_size / 2 + 1;
        let mut out = vec![0.0f32; n_frames * full_bins * 2];
        let mut frame_buf = vec![0.0f32; self.fft_size];
        let mut spec = vec![Complex32::new(0.0, 0.0); full_bins];
        let mut scratch = self.r2c.make_scratch_vec();

        for f in 0..n_frames {
            let start = f * self.hop_size;
            if let Some(src) = padded.get(start..start + self.fft_size) {
                for ((dst, &s), &w) in frame_buf.iter_mut().zip(src.iter()).zip(self.window.iter())
                {
                    *dst = s * w;
                }
            }
            let _ = self
                .r2c
                .process_with_scratch(&mut frame_buf, &mut spec, &mut scratch);
            let base = f * full_bins * 2;
            for (bin, c) in spec.iter().enumerate() {
                if let Some(slot) = out.get_mut(base + bin * 2) {
                    *slot = c.re;
                }
                if let Some(slot) = out.get_mut(base + bin * 2 + 1) {
                    *slot = c.im;
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    #[test]
    fn test_should_reconstruct_multitone_audio_through_centered_4096_istft() {
        let istft = CenteredIstft::new(EAR_FFT_SIZE, EAR_HOP_SIZE);
        assert!(istft.is_ok());
        if let Ok(istft) = istft {
            let stft_frames = 32usize; // 8 latent frames = 15,360 samples
            let n_samples = stft_frames * EAR_HOP_SIZE;
            let signal: Vec<f32> = (0..n_samples)
                .map(|i| {
                    let t = i as f64 / 48_000.0;
                    (0.4 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                        + 0.3 * (2.0 * std::f64::consts::PI * 1320.0 * t).cos())
                        as f32
                })
                .collect();

            let spec = istft.forward_for_test(&signal);
            let recon = istft.inverse(&spec, stft_frames, EAR_FFT_SIZE / 2 + 1);
            assert!(recon.is_ok());
            if let Ok(recon) = recon {
                assert_eq!(recon.len(), n_samples);
                // Exclude boundary half-window frames where zero-padded forward STFT tapers.
                let inner_start = EAR_FFT_SIZE;
                let inner_end = n_samples - EAR_FFT_SIZE;
                let max_err = signal
                    .get(inner_start..inner_end)
                    .into_iter()
                    .flatten()
                    .zip(recon.get(inner_start..inner_end).into_iter().flatten())
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "centered iSTFT max reconstruction err={max_err}"
                );
            }
        }
    }
}

//! Spectral transforms: 1D real FFT/iFFT and windowed STFT/iSTFT (`clade:DES-504`).
#![forbid(unsafe_code)]

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;

use super::Tensor;
use crate::error::{Result, TensorError};

impl<B: crate::prim_ops::PrimBackend> Tensor<B> {
    // ---- Spectral ops: rfft, irfft, stft, istft ----

    /// 1D real-to-complex FFT along the last axis, returning `[..., N/2 + 1, 2]` `(re, im)` pairs.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `self.rank() == 0` or last axis is `0`.
    pub fn rfft(&self) -> Result<Self> {
        if self.rank() == 0 {
            return Err(TensorError::Shape("rfft requires rank >= 1".to_owned()));
        }
        let n = self.dims()[self.rank() - 1];
        if n == 0 {
            return Err(TensorError::Shape("rfft last dim must be > 0".to_owned()));
        }
        let rows = self.numel() / n;
        let freq_bins = n / 2 + 1;
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let mut out = vec![0.0_f32; rows * freq_bins * 2];
        let mut in_buf = vec![0.0_f32; n];
        let mut spec = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();

        for r in 0..rows {
            in_buf.copy_from_slice(&src[r * n..(r + 1) * n]);
            fft.process_with_scratch(&mut in_buf, &mut spec, &mut scratch)
                .map_err(|e| TensorError::InvalidArg(format!("rfft failed: {e}")))?;
            let dst_base = r * freq_bins * 2;
            for (k, c) in spec.iter().enumerate() {
                out[dst_base + 2 * k] = c.re;
                out[dst_base + 2 * k + 1] = c.im;
            }
        }
        let mut out_dims = self.dims()[..self.rank() - 1].to_vec();
        out_dims.push(freq_bins);
        out_dims.push(2);
        Self::from_slice_f32(&self.device, &out, out_dims)
    }

    /// 1D complex-to-real inverse FFT (`[..., N/2 + 1, 2] -> [..., n]`) with `1/n` normalization
    /// matching PyTorch `torch.fft.irfft`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if the trailing axes are not `[freq_bins, 2]`.
    pub fn irfft(&self, n: Option<usize>) -> Result<Self> {
        if self.rank() < 2 || self.dims()[self.rank() - 1] != 2 {
            return Err(TensorError::Shape(format!(
                "irfft expects trailing shape [freq_bins, 2], got {:?}",
                self.dims()
            )));
        }
        let freq_bins = self.dims()[self.rank() - 2];
        let out_n = n.unwrap_or_else(|| 2 * freq_bins.saturating_sub(1));
        if out_n == 0 || out_n / 2 + 1 != freq_bins {
            return Err(TensorError::Shape(format!(
                "irfft n={out_n} incompatible with freq_bins={freq_bins}"
            )));
        }
        let rows = self.numel() / (freq_bins * 2);
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(out_n);
        let mut spec = ifft.make_input_vec();
        let mut time = ifft.make_output_vec();
        let mut scratch = ifft.make_scratch_vec();
        let mut out = vec![0.0_f32; rows * out_n];
        let scale = 1.0_f32 / (out_n as f32);

        for r in 0..rows {
            let base = r * freq_bins * 2;
            for k in 0..freq_bins {
                spec[k] = Complex::new(src[base + 2 * k], src[base + 2 * k + 1]);
            }
            // realfft requires DC and Nyquist imaginary components to be exactly zero.
            spec[0].im = 0.0;
            if out_n.is_multiple_of(2) {
                spec[freq_bins - 1].im = 0.0;
            }
            ifft.process_with_scratch(&mut spec, &mut time, &mut scratch)
                .map_err(|e| TensorError::InvalidArg(format!("irfft failed: {e}")))?;
            let dst_base = r * out_n;
            for (j, &v) in time.iter().enumerate() {
                out[dst_base + j] = v * scale;
            }
        }
        let mut out_dims = self.dims()[..self.rank() - 2].to_vec();
        out_dims.push(out_n);
        Self::from_slice_f32(&self.device, &out, out_dims)
    }

    /// Short-Time Fourier Transform (`[B?, T] -> [B?, frames, n_fft/2 + 1, 2]`) with optional
    /// Hann windowing (`window = None` uses periodic Hann window of length `n_fft`).
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] on invalid `n_fft` / `hop_length` or input shorter than
    /// `n_fft`.
    pub fn stft(&self, n_fft: usize, hop_length: usize, window: Option<&[f32]>) -> Result<Self> {
        if n_fft == 0 || hop_length == 0 {
            return Err(TensorError::InvalidArg(
                "stft n_fft and hop_length must be > 0".to_owned(),
            ));
        }
        if self.rank() != 1 && self.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "stft expects 1D [T] or 2D [B, T], got {:?}",
                self.dims()
            )));
        }
        let win: Vec<f32> = match window {
            Some(w) => {
                if w.len() != n_fft {
                    return Err(TensorError::InvalidArg(format!(
                        "stft window len {} != n_fft {n_fft}",
                        w.len()
                    )));
                }
                w.to_vec()
            }
            None => (0..n_fft)
                .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / (n_fft as f32)).cos()))
                .collect(),
        };
        let is_1d = self.rank() == 1;
        let (batch, sig_len) = if is_1d {
            (1, self.dims()[0])
        } else {
            (self.dims()[0], self.dims()[1])
        };
        if sig_len < n_fft {
            return Err(TensorError::Shape(format!(
                "stft signal len {sig_len} < n_fft {n_fft}"
            )));
        }
        let frames = (sig_len - n_fft) / hop_length + 1;
        let freq_bins = n_fft / 2 + 1;
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut in_buf = vec![0.0_f32; n_fft];
        let mut spec = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        let mut out = vec![0.0_f32; batch * frames * freq_bins * 2];

        for b in 0..batch {
            let b_off = b * sig_len;
            for f in 0..frames {
                let start = b_off + f * hop_length;
                for j in 0..n_fft {
                    in_buf[j] = src[start + j] * win[j];
                }
                fft.process_with_scratch(&mut in_buf, &mut spec, &mut scratch)
                    .map_err(|e| TensorError::InvalidArg(format!("stft failed: {e}")))?;
                let dst_base = (b * frames + f) * freq_bins * 2;
                for (k, c) in spec.iter().enumerate() {
                    out[dst_base + 2 * k] = c.re;
                    out[dst_base + 2 * k + 1] = c.im;
                }
            }
        }
        if is_1d {
            Self::from_slice_f32(&self.device, &out, [frames, freq_bins, 2])
        } else {
            Self::from_slice_f32(&self.device, &out, [batch, frames, freq_bins, 2])
        }
    }

    /// Overlap-add inverse STFT (`[B?, frames, n_fft/2 + 1, 2] -> [B?, length]`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] or [`TensorError::InvalidArg`] on malformed spectrogram.
    pub fn istft(
        &self,
        n_fft: usize,
        hop_length: usize,
        window: Option<&[f32]>,
        length: Option<usize>,
    ) -> Result<Self> {
        if n_fft == 0 || hop_length == 0 {
            return Err(TensorError::InvalidArg(
                "istft n_fft and hop_length must be > 0".to_owned(),
            ));
        }
        let freq_bins = n_fft / 2 + 1;
        let (is_1d, batch, frames) = match self.dims() {
            [f, fb, 2] if *fb == freq_bins => (true, 1, *f),
            [b, f, fb, 2] if *fb == freq_bins => (false, *b, *f),
            other => {
                return Err(TensorError::Shape(format!(
                    "istft expects [B?, frames, {freq_bins}, 2], got {other:?}"
                )));
            }
        };
        let win: Vec<f32> = match window {
            Some(w) => {
                if w.len() != n_fft {
                    return Err(TensorError::InvalidArg(format!(
                        "istft window len {} != n_fft {n_fft}",
                        w.len()
                    )));
                }
                w.to_vec()
            }
            None => (0..n_fft)
                .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / (n_fft as f32)).cos()))
                .collect(),
        };
        let full_len = n_fft + (frames.saturating_sub(1)) * hop_length;
        let out_len = length.unwrap_or(full_len);
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(n_fft);
        let mut spec = ifft.make_input_vec();
        let mut time = ifft.make_output_vec();
        let mut scratch = ifft.make_scratch_vec();
        let inv_n = 1.0_f32 / (n_fft as f32);

        let mut win_env = vec![0.0_f32; full_len];
        for f in 0..frames {
            let start = f * hop_length;
            for j in 0..n_fft {
                win_env[start + j] += win[j] * win[j];
            }
        }

        let mut out = vec![0.0_f32; batch * out_len];
        let mut sig = vec![0.0_f32; full_len];
        for b in 0..batch {
            sig.fill(0.0);
            for f in 0..frames {
                let base = (b * frames + f) * freq_bins * 2;
                for k in 0..freq_bins {
                    spec[k] = Complex::new(src[base + 2 * k], src[base + 2 * k + 1]);
                }
                spec[0].im = 0.0;
                if n_fft.is_multiple_of(2) {
                    spec[freq_bins - 1].im = 0.0;
                }
                ifft.process_with_scratch(&mut spec, &mut time, &mut scratch)
                    .map_err(|e| TensorError::InvalidArg(format!("istft failed: {e}")))?;
                let start = f * hop_length;
                for j in 0..n_fft {
                    sig[start + j] += time[j] * inv_n * win[j];
                }
            }
            let copy_len = out_len.min(full_len);
            for i in 0..copy_len {
                let denom = win_env[i];
                out[b * out_len + i] = if denom > 1e-8 { sig[i] / denom } else { sig[i] };
            }
        }
        if is_1d {
            Self::from_slice_f32(&self.device, &out, [out_len])
        } else {
            Self::from_slice_f32(&self.device, &out, [batch, out_len])
        }
    }
}

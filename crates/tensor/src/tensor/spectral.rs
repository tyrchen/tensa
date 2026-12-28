//! Zero-sync GPU/CPU spectral transforms: 1D real FFT/iFFT and windowed STFT/iSTFT
//! (`clade:DES-504`, `clade:DES-545` §2.4, `clade:PLAN-125` PR-3.1).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    prim_ops::{
        PrimBackend, QueuedPrim,
        ext::{ExtFftParams, ExtQueuedPrim, ExtStftFrameParams},
        to_u32,
    },
};

impl<B: PrimBackend> Tensor<B> {
    // ---- Spectral ops: rfft, irfft, stft, istft (100% zero-sync GPU/CPU) ----

    /// 1D real-to-complex FFT along the last axis, returning `[..., N/2 + 1, 2]` `(re, im)` pairs
    /// with zero D2H host syncs.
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
        let src = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let mut out_dims = self.dims()[..self.rank() - 1].to_vec();
        out_dims.push(freq_bins);
        out_dims.push(2);
        let dst = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        self.device.enqueue(QueuedPrim::Ext(ExtQueuedPrim::Rfft1d {
            src: Arc::clone(&src.storage),
            dst: Arc::clone(&dst.storage),
            params: ExtFftParams {
                rows: to_u32(rows, "rfft rows")?,
                n: to_u32(n, "rfft n")?,
                freq_bins: to_u32(freq_bins, "rfft freq_bins")?,
                _pad: 0,
            },
        }))?;
        Ok(dst)
    }

    /// 1D complex-to-real inverse FFT (`[..., N/2 + 1, 2] -> [..., n]`) with `1/n` normalization
    /// matching PyTorch `torch.fft.irfft` and zero D2H host syncs.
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
        let src = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let mut out_dims = self.dims()[..self.rank() - 2].to_vec();
        out_dims.push(out_n);
        let dst = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::Irfft1d {
                src: Arc::clone(&src.storage),
                dst: Arc::clone(&dst.storage),
                params: ExtFftParams {
                    rows: to_u32(rows, "irfft rows")?,
                    n: to_u32(out_n, "irfft n")?,
                    freq_bins: to_u32(freq_bins, "irfft freq_bins")?,
                    _pad: 0,
                },
            }))?;
        Ok(dst)
    }

    /// Short-Time Fourier Transform (`[B?, T] -> [B?, frames, n_fft/2 + 1, 2]`) with optional
    /// Hann windowing (`window = None` uses periodic Hann window of length `n_fft`), running
    /// 100% on GPU/CPU with zero D2H syncs.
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
        let src = if self.dtype() == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let win_t = Self::from_slice_f32(&self.device, &win, [n_fft])?;
        let framed = Self::alloc_uninit(&self.device, [batch, frames, n_fft], DType::F32)?;
        self.device
            .enqueue(QueuedPrim::Ext(ExtQueuedPrim::StftFrame {
                sig: Arc::clone(&src.storage),
                win: Arc::clone(&win_t.storage),
                frames_out: Arc::clone(&framed.storage),
                params: ExtStftFrameParams {
                    batch: to_u32(batch, "stft batch")?,
                    sig_len: to_u32(sig_len, "stft sig_len")?,
                    frames: to_u32(frames, "stft frames")?,
                    n_fft: to_u32(n_fft, "stft n_fft")?,
                    hop_length: to_u32(hop_length, "stft hop")?,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            }))?;
        let spec = framed.rfft()?;
        if is_1d {
            spec.squeeze(Some(0))
        } else {
            Ok(spec)
        }
    }

    /// Overlap-add inverse STFT (`[B?, frames, n_fft/2 + 1, 2] -> [B?, length]`), running 100%
    /// on GPU/CPU with zero D2H syncs.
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
        let spec_4d = if is_1d {
            self.unsqueeze(0)?
        } else {
            self.clone()
        };
        let time_frames = spec_4d.irfft(Some(n_fft))?; // [B, frames, n_fft]
        let win_t = Self::from_slice_f32(&self.device, &win, [n_fft])?;
        let sig = time_frames.overlap_add_1d(&win_t, batch, frames, n_fft, hop_length, full_len)?;

        let mut win_env = vec![0.0_f32; full_len];
        for f in 0..frames {
            let start = f * hop_length;
            for j in 0..n_fft {
                win_env[start + j] += win[j] * win[j];
            }
        }
        let inv_env: Vec<f32> = win_env
            .iter()
            .map(|&d| if d > 1e-8 { 1.0 / d } else { 1.0 })
            .collect();
        let inv_env_t = Self::from_slice_f32(&self.device, &inv_env, [1, full_len])?;
        let norm = sig.mul(&inv_env_t)?;
        let out_2d = if out_len == full_len {
            norm
        } else if out_len < full_len {
            norm.narrow(1, 0, out_len)?.contiguous()?
        } else {
            let pad = Self::zeros(&self.device, [batch, out_len - full_len], DType::F32)?;
            Self::cat(&[&norm, &pad], 1)?
        };
        if is_1d {
            out_2d.squeeze(Some(0))
        } else {
            Ok(out_2d)
        }
    }
}

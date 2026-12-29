//! GPU Mel filterbank extractor and zero-sync Multi-Resolution STFT + Log-Mel loss
//! (`clade:DES-481`).
//!
//! Executed entirely on GPU with pre-allocated workspaces and zero mid-step host readbacks.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, Placement};
use tensa_ops::{MelCropParams, SharedAudioOps, SpecLossParams};

use crate::error::{AudioTrainError, Result};

/// Default audio sample rate (24 kHz).
pub const SR: usize = 24_000;
/// Default frame hop in samples (80 Hz frame rate at 24 kHz).
pub const HOP: usize = 300;
/// Default Mel extraction FFT size.
pub const MEL_NFFT: usize = 1024;
/// Default number of Mel filterbank channels.
pub const N_MEL: usize = 80;

/// Configurable parameters for [`GpuMelExtractor`] supporting arbitrary sample rates, FFT sizes,
/// hop lengths, Mel channel counts, and frequency ranges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelConfig {
    /// Audio sample rate in Hz (e.g., `16_000`, `24_000`, `44_100`, `48_000`).
    pub sample_rate: usize,
    /// Power-of-two FFT window size in `16..=2048`.
    pub n_fft: usize,
    /// Frame hop in samples (`> 0`).
    pub hop: usize,
    /// Number of Mel filterbank bins (`> 0`).
    pub n_mel: usize,
    /// Lower Mel filterbank frequency bound in Hz (`>= 0.0`).
    pub fmin: f32,
    /// Upper Mel filterbank frequency bound in Hz (`<= sample_rate / 2`).
    pub fmax: f32,
    /// Minimum linear amplitude clamp before `ln` (default `1e-5`).
    pub min_val: f32,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self::speech_24k()
    }
}

impl MelConfig {
    /// Standard 24 kHz speech Mel configuration (`n_fft=1024, hop=300, n_mel=80`).
    #[must_use]
    pub const fn speech_24k() -> Self {
        Self {
            sample_rate: SR,
            n_fft: MEL_NFFT,
            hop: HOP,
            n_mel: N_MEL,
            fmin: 0.0,
            fmax: 12_000.0,
            min_val: 1e-5,
        }
    }

    /// Standard 16 kHz speech/ASR Mel configuration (`n_fft=512, hop=160, n_mel=80`).
    #[must_use]
    pub const fn speech_16k() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            hop: 160,
            n_mel: 80,
            fmin: 0.0,
            fmax: 8_000.0,
            min_val: 1e-5,
        }
    }

    /// 24 kHz Vocos-style Mel configuration (`n_fft=1024, hop=256, n_mel=100`).
    #[must_use]
    pub const fn vocos_24k() -> Self {
        Self {
            sample_rate: 24_000,
            n_fft: 1024,
            hop: 256,
            n_mel: 100,
            fmin: 0.0,
            fmax: 12_000.0,
            min_val: 1e-5,
        }
    }

    /// 44.1 kHz studio/music Mel configuration (`n_fft=2048, hop=512, n_mel=128`).
    #[must_use]
    pub const fn audio_44k() -> Self {
        Self {
            sample_rate: 44_100,
            n_fft: 2048,
            hop: 512,
            n_mel: 128,
            fmin: 0.0,
            fmax: 22_050.0,
            min_val: 1e-5,
        }
    }

    /// 48 kHz studio/music Mel configuration (`n_fft=2048, hop=480, n_mel=128`).
    #[must_use]
    pub const fn audio_48k() -> Self {
        Self {
            sample_rate: 48_000,
            n_fft: 2048,
            hop: 480,
            n_mel: 128,
            fmin: 0.0,
            fmax: 24_000.0,
            min_val: 1e-5,
        }
    }

    /// Validates all configuration bounds before GPU allocation.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] on out-of-range parameters.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 {
            return Err(AudioTrainError::InvalidArg(
                "MelConfig.sample_rate must be > 0".into(),
            ));
        }
        if !self.n_fft.is_power_of_two() || !(16..=2048).contains(&self.n_fft) {
            return Err(AudioTrainError::InvalidArg(format!(
                "MelConfig.n_fft must be power-of-two in 16..=2048, got {}",
                self.n_fft
            )));
        }
        if self.hop == 0 {
            return Err(AudioTrainError::InvalidArg(
                "MelConfig.hop must be > 0".into(),
            ));
        }
        if self.n_mel == 0 || self.n_mel > 1024 {
            return Err(AudioTrainError::InvalidArg(format!(
                "MelConfig.n_mel must be in 1..=1024, got {}",
                self.n_mel
            )));
        }
        let nyq = self.sample_rate as f32 * 0.5;
        if !self.fmin.is_finite()
            || !self.fmax.is_finite()
            || self.fmin < 0.0
            || self.fmax <= self.fmin
            || self.fmax > nyq + 1e-3
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "MelConfig invalid frequency bounds: fmin={}, fmax={}, nyquist={nyq}",
                self.fmin, self.fmax
            )));
        }
        if !self.min_val.is_finite() || self.min_val <= 0.0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "MelConfig.min_val must be finite and > 0, got {}",
                self.min_val
            )));
        }
        Ok(())
    }
}

/// One STFT resolution entry for [`MultiResSpecConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StftResConfig {
    /// Power-of-two FFT size in `16..=2048`.
    pub n_fft: usize,
    /// Frame hop in samples (`> 0`).
    pub hop: usize,
    /// Number of Mel bins for this resolution (`> 0`).
    pub n_mels: usize,
}

/// Configurable multi-resolution STFT + Log-Mel + Spectral-Convergence loss specification.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiResSpecConfig {
    /// Audio sample rate in Hz.
    pub sample_rate: usize,
    /// Lower Mel frequency bound in Hz.
    pub fmin: f32,
    /// Upper Mel frequency bound in Hz (`<= sample_rate / 2`).
    pub fmax: f32,
    /// STFT resolution entries (`n_fft`, `hop`, `n_mels`).
    pub resolutions: Vec<StftResConfig>,
}

impl Default for MultiResSpecConfig {
    fn default() -> Self {
        Self::speech_24k()
    }
}

impl MultiResSpecConfig {
    /// Default 4-resolution 24 kHz speech specification (`256/512/1024/2048`).
    #[must_use]
    pub fn speech_24k() -> Self {
        Self {
            sample_rate: SR,
            fmin: 0.0,
            fmax: 12_000.0,
            resolutions: vec![
                StftResConfig {
                    n_fft: 256,
                    hop: 64,
                    n_mels: 32,
                },
                StftResConfig {
                    n_fft: 512,
                    hop: 128,
                    n_mels: 64,
                },
                StftResConfig {
                    n_fft: 1024,
                    hop: 256,
                    n_mels: 80,
                },
                StftResConfig {
                    n_fft: 2048,
                    hop: 512,
                    n_mels: 120,
                },
            ],
        }
    }

    /// 16 kHz speech/ASR multi-resolution specification (`256/512/1024`).
    #[must_use]
    pub fn speech_16k() -> Self {
        Self {
            sample_rate: 16_000,
            fmin: 0.0,
            fmax: 8_000.0,
            resolutions: vec![
                StftResConfig {
                    n_fft: 256,
                    hop: 64,
                    n_mels: 32,
                },
                StftResConfig {
                    n_fft: 512,
                    hop: 128,
                    n_mels: 64,
                },
                StftResConfig {
                    n_fft: 1024,
                    hop: 256,
                    n_mels: 80,
                },
            ],
        }
    }

    /// 44.1 kHz studio/music multi-resolution specification (`256/512/1024/2048`).
    #[must_use]
    pub fn audio_44k() -> Self {
        Self {
            sample_rate: 44_100,
            fmin: 0.0,
            fmax: 22_050.0,
            resolutions: vec![
                StftResConfig {
                    n_fft: 256,
                    hop: 64,
                    n_mels: 32,
                },
                StftResConfig {
                    n_fft: 512,
                    hop: 128,
                    n_mels: 64,
                },
                StftResConfig {
                    n_fft: 1024,
                    hop: 256,
                    n_mels: 96,
                },
                StftResConfig {
                    n_fft: 2048,
                    hop: 512,
                    n_mels: 128,
                },
            ],
        }
    }

    /// 48 kHz studio/music multi-resolution specification (`256/512/1024/2048`).
    #[must_use]
    pub fn audio_48k() -> Self {
        Self {
            sample_rate: 48_000,
            fmin: 0.0,
            fmax: 24_000.0,
            resolutions: vec![
                StftResConfig {
                    n_fft: 256,
                    hop: 64,
                    n_mels: 32,
                },
                StftResConfig {
                    n_fft: 512,
                    hop: 128,
                    n_mels: 64,
                },
                StftResConfig {
                    n_fft: 1024,
                    hop: 256,
                    n_mels: 96,
                },
                StftResConfig {
                    n_fft: 2048,
                    hop: 512,
                    n_mels: 128,
                },
            ],
        }
    }

    /// Validates all resolution entries and sample-rate bounds.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] on empty or invalid configuration.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 {
            return Err(AudioTrainError::InvalidArg(
                "MultiResSpecConfig.sample_rate must be > 0".into(),
            ));
        }
        if self.resolutions.is_empty() {
            return Err(AudioTrainError::InvalidArg(
                "MultiResSpecConfig.resolutions must not be empty".into(),
            ));
        }
        let nyq = self.sample_rate as f32 * 0.5;
        if !self.fmin.is_finite()
            || !self.fmax.is_finite()
            || self.fmin < 0.0
            || self.fmax <= self.fmin
            || self.fmax > nyq + 1e-3
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "MultiResSpecConfig invalid frequency bounds: fmin={}, fmax={}, nyquist={nyq}",
                self.fmin, self.fmax
            )));
        }
        for r in &self.resolutions {
            if !r.n_fft.is_power_of_two() || !(16..=2048).contains(&r.n_fft) {
                return Err(AudioTrainError::InvalidArg(format!(
                    "MultiResSpecConfig n_fft must be power-of-two in 16..=2048, got {}",
                    r.n_fft
                )));
            }
            if r.hop == 0 || r.n_mels == 0 || r.n_mels > 1024 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "MultiResSpecConfig invalid resolution: {r:?}"
                )));
            }
        }
        Ok(())
    }
}

/// Periodic Hann window matching `torch.hann_window(n)`.
#[must_use]
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()))
        .collect()
}

/// Slaney-normalized triangular Mel filterbank `[n_mels, n_fft/2 + 1]` matching `make_mel_fb`.
#[must_use]
pub fn make_mel_fb(n_fft: usize, n_mels: usize, sr: usize, fmin: f32, fmax: f32) -> Vec<f32> {
    let hz2mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel2hz = |m: f32| 700.0 * (10.0f32.powf(m / 2595.0) - 1.0);
    let m_lo = hz2mel(fmin);
    let m_hi = hz2mel(fmax);
    let n_pts = n_mels + 2;
    let hz: Vec<f32> = (0..n_pts)
        .map(|i| mel2hz(m_lo + (m_hi - m_lo) * (i as f32) / ((n_pts - 1) as f32)))
        .collect();
    let n_freq = n_fft / 2 + 1;
    let freqs: Vec<f32> = (0..n_freq)
        .map(|i| (sr as f32 / 2.0) * (i as f32) / ((n_freq - 1) as f32))
        .collect();

    let mut fb = vec![0.0f32; n_mels * n_freq];
    for i in 0..n_mels {
        let (lo, mid, hi) = (hz[i], hz[i + 1], hz[i + 2]);
        let enorm = 2.0 / (hi - lo).max(1e-8);
        for (k, &f) in freqs.iter().enumerate() {
            let up = (f - lo) / (mid - lo).max(1e-8);
            let dn = (hi - f) / (hi - mid).max(1e-8);
            fb[i * n_freq + k] = up.min(dn).max(0.0) * enorm;
        }
    }
    fb
}

/// Pre-allocated GPU scratchpad for [`GpuMelExtractor`].
pub struct MelWorkspace<B: Backend> {
    /// Batch size.
    pub batch: usize,
    /// Waveform sample length.
    pub wav_len: usize,
    /// Cropped output frame count `wav_len / cfg.hop`.
    pub t_out: usize,
    /// Number of Mel channels `cfg.n_mel`.
    pub n_mel: usize,
    n_frames: usize,
    spec: B::Buffer,
    mag: B::Buffer,
    raw_mel: B::Buffer,
    /// Output `[B, t_out, n_mel]` channel-last log-Mel spectrogram on GPU.
    pub log_mel: B::Buffer,
    /// Scratch buffer for differentiable Mel-L1 backward.
    d_raw_mel: B::Buffer,
    d_mag: B::Buffer,
    d_spec: B::Buffer,
    bwd_frames: B::Buffer,
    /// Output `d_wav[B, wav_len]` from [`GpuMelExtractor::encode_mel_l1_from_ws`].
    pub d_wav: B::Buffer,
    /// Single-element GPU loss scalar buffer.
    pub loss_buf: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for MelWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MelWorkspace")
            .field("batch", &self.batch)
            .field("t_out", &self.t_out)
            .field("n_mel", &self.n_mel)
            .finish_non_exhaustive()
    }
}

/// Configurable GPU log-Mel spectrogram extractor (supports any sample rate, FFT size, hop, and
/// Mel channel count).
pub struct GpuMelExtractor<B: Backend> {
    cfg: MelConfig,
    win: B::Buffer,
    mel_fb: B::Buffer,
    dummy_bias: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for GpuMelExtractor<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMelExtractor")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuMelExtractor<B> {
    /// Creates a new GPU Mel extractor with the default 24 kHz speech configuration
    /// ([`MelConfig::speech_24k`]).
    ///
    /// # Errors
    /// Propagates GPU buffer allocation errors.
    pub fn new(dev: &B) -> Result<Self> {
        Self::with_config(dev, MelConfig::speech_24k())
    }

    /// Creates a new GPU Mel extractor with an explicit [`MelConfig`].
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] for invalid configs or propagates GPU errors.
    pub fn with_config(dev: &B, cfg: MelConfig) -> Result<Self> {
        cfg.validate()?;
        let win = dev.device_buffer_from_slice(&hann_window(cfg.n_fft))?;
        let fb = make_mel_fb(cfg.n_fft, cfg.n_mel, cfg.sample_rate, cfg.fmin, cfg.fmax);
        let mel_fb = dev.device_buffer_from_slice(&fb)?;
        let dummy_bias = dev.device_buffer_from_slice(&vec![0.0f32; cfg.n_mel])?;
        Ok(Self {
            cfg,
            win,
            mel_fb,
            dummy_bias,
        })
    }

    /// Returns the active [`MelConfig`].
    #[must_use]
    pub const fn config(&self) -> MelConfig {
        self.cfg
    }

    /// Allocates a reusable GPU workspace for `(batch, wav_len)`.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn alloc_workspace(
        &self,
        dev: &B,
        batch: usize,
        wav_len: usize,
    ) -> Result<MelWorkspace<B>> {
        let p =
            SharedAudioOps::<B>::stft_params(batch, wav_len, self.cfg.n_fft, self.cfg.hop, true)?;
        let nf = p.n_frames as usize;
        let n_freq = p.n_freq as usize;
        let t_out = wav_len / self.cfg.hop;
        let n_mel = self.cfg.n_mel;
        let dev_f32 =
            |n: usize| dev.alloc_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Device);
        let host_f32 = |n: usize| {
            dev.alloc_zeroed_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Host)
        };
        Ok(MelWorkspace {
            batch,
            wav_len,
            t_out,
            n_mel,
            n_frames: nf,
            spec: dev_f32(batch * nf * n_freq * 2)?,
            mag: dev_f32(batch * nf * n_freq)?,
            raw_mel: dev_f32(batch * nf * n_mel)?,
            log_mel: host_f32(batch * t_out * n_mel)?,
            d_raw_mel: dev_f32(batch * nf * n_mel)?,
            d_mag: dev_f32(batch * nf * n_freq)?,
            d_spec: dev_f32(batch * nf * n_freq * 2)?,
            bwd_frames: dev_f32(batch * nf * self.cfg.n_fft)?,
            d_wav: dev_f32(batch * wav_len)?,
            loss_buf: host_f32(1)?,
        })
    }

    /// Encodes zero-sync GPU extraction `wav[B, L] -> ws.log_mel[B, t_out, n_mel]`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_extract<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav: B::View<'_>,
        ws: &MelWorkspace<B>,
    ) -> Result<()> {
        let p = SharedAudioOps::<B>::stft_params(
            ws.batch,
            ws.wav_len,
            self.cfg.n_fft,
            self.cfg.hop,
            true,
        )?;
        let nf = ws.n_frames;
        let n_freq = p.n_freq as usize;
        let n_mel = self.cfg.n_mel;
        let rows = ws.batch * nf;
        audio.stft_fwd_mag(enc, wav, self.win.view(), ws.spec.view(), ws.mag.view(), p)?;
        audio.gemm_nt(
            enc,
            ws.mag.view(),
            self.mel_fb.view(),
            self.dummy_bias.view(),
            ws.raw_mel.view(),
            rows,
            n_freq,
            n_mel,
            false,
            1.0,
            0.0,
        )?;
        let cp = MelCropParams {
            batch: ws.batch as u32,
            n_frames: nf as u32,
            t_out: ws.t_out as u32,
            n_mel: n_mel as u32,
            min_val: self.cfg.min_val,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        audio.log_mel_crop(enc, ws.raw_mel.view(), ws.log_mel.view(), cp)?;
        Ok(())
    }

    /// Encodes exact differentiable log-Mel L1 loss & gradient between `wav_pred` (`ws_pred`) and
    /// `raw_mel_gt` (`ws_gt`), matching `F.l1_loss(mel_fn(w_fake), mel_gt)` over the cropped
    /// `[B, t_out, 80]` frames (excluding trailing centered-STFT frames `>= t_out`), with zero
    /// host sync.
    ///
    /// # Errors
    /// Propagates workspace shape mismatches or GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mel_l1_from_ws<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        ws_pred: &MelWorkspace<B>,
        ws_gt: &MelWorkspace<B>,
        d_wav_acc: B::View<'_>,
        loss_weight: f32,
        acc_beta: f32,
    ) -> Result<()> {
        if ws_pred.batch != ws_gt.batch
            || ws_pred.wav_len != ws_gt.wav_len
            || ws_pred.t_out != ws_gt.t_out
            || ws_pred.n_frames != ws_gt.n_frames
            || ws_pred.n_mel != self.cfg.n_mel
            || ws_gt.n_mel != self.cfg.n_mel
        {
            return Err(AudioTrainError::InvalidArg(format!(
                "MelWorkspace mismatch: pred=({}, {}, {}, {}) vs gt=({}, {}, {}, {})",
                ws_pred.batch,
                ws_pred.wav_len,
                ws_pred.t_out,
                ws_pred.n_mel,
                ws_gt.batch,
                ws_gt.wav_len,
                ws_gt.t_out,
                ws_gt.n_mel
            )));
        }
        if ws_pred.batch == 0 || ws_pred.t_out == 0 {
            return Err(AudioTrainError::InvalidArg(
                "MelWorkspace batch and t_out must be > 0".into(),
            ));
        }
        let p = SharedAudioOps::<B>::stft_params(
            ws_pred.batch,
            ws_pred.wav_len,
            self.cfg.n_fft,
            self.cfg.hop,
            true,
        )?;
        let rows = ws_pred.batch * ws_pred.n_frames;
        let n_freq = p.n_freq as usize;
        let n_mel = self.cfg.n_mel;
        let per_batch_out = ws_pred.t_out * n_mel;
        let per_batch_raw = ws_pred.n_frames * n_mel;
        let t_mel_len = ws_pred.batch * per_batch_out;

        audio.l1_mean_reduce(
            enc,
            ws_pred.log_mel.view(),
            ws_gt.log_mel.view(),
            ws_pred.loss_buf.view(),
            t_mel_len,
            1.0,
            0.0,
        )?;
        // Zero trailing excluded centered-STFT frames (`t_out..n_frames`) so gradients match the
        // cropped `[B, t_out, n_mel]` forward loss identically.
        if ws_pred.n_frames > ws_pred.t_out {
            audio.fill(enc, ws_pred.d_raw_mel.view(), rows * n_mel, 0.0)?;
        }
        let sp = SpecLossParams {
            mag_len: (ws_pred.n_frames * n_freq) as u32,
            mel_len: per_batch_out as u32,
            loss_weight,
            n_res: ws_pred.batch as f32,
            mel_min: self.cfg.min_val,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let slice_bytes = per_batch_out * std::mem::size_of::<f32>();
        let stride_bytes = per_batch_raw * std::mem::size_of::<f32>();
        for b in 0..ws_pred.batch {
            let off = b * stride_bytes;
            audio.spec_grad_mel(
                enc,
                ws_pred.raw_mel.slice(off, slice_bytes)?,
                ws_gt.raw_mel.slice(off, slice_bytes)?,
                ws_pred.d_raw_mel.slice(off, slice_bytes)?,
                sp,
            )?;
        }
        // d_mag = d_raw_mel @ mel_fb
        audio.gemm_nn(
            enc,
            ws_pred.d_raw_mel.view(),
            self.mel_fb.view(),
            ws_pred.d_mag.view(),
            rows,
            n_mel,
            n_freq,
            1.0,
            0.0,
        )?;
        audio.spec_mag_bwd(
            enc,
            ws_pred.spec.view(),
            ws_pred.mag.view(),
            ws_pred.d_mag.view(),
            ws_pred.d_spec.view(),
            rows * n_freq,
            0.0,
        )?;
        audio.stft_bwd(
            enc,
            ws_pred.d_spec.view(),
            self.win.view(),
            ws_pred.bwd_frames.view(),
            ws_pred.d_wav.view(),
            p,
        )?;
        audio.axpby(
            enc,
            d_wav_acc,
            ws_pred.d_wav.view(),
            d_wav_acc,
            ws_pred.batch * ws_pred.wav_len,
            acc_beta,
            1.0,
        )?;
        Ok(())
    }

    /// Extracts `[B, T, 80]` (channel-last) log-Mel spectrograms from `wav[B, L]` on GPU.
    ///
    /// # Errors
    /// Propagates GPU dispatch or readback errors.
    pub fn extract_host(
        &self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        wav: &B::Buffer,
        batch: usize,
        wav_len: usize,
    ) -> Result<Vec<f32>> {
        let ws = self.alloc_workspace(dev, batch, wav_len)?;
        {
            let mut enc = dev.begin_batch()?;
            self.encode_extract(&mut enc, audio, wav.view(), &ws)?;
            enc.commit_and_wait()?;
        }
        Ok(ws.log_mel.to_vec()?)
    }
}

/// One STFT resolution entry for [`GpuMultiResSpecLoss`].
struct ResEntry<B: Backend> {
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    n_freq: usize,
    win: B::Buffer,
    mel_fb: B::Buffer,
}

/// Pre-allocated per-resolution scratch buffers for zero-sync [`GpuMultiResSpecLoss`].
struct ResScratch<B: Backend> {
    n_frames: usize,
    sp_p: B::Buffer,
    sp_g: B::Buffer,
    mg_p: B::Buffer,
    mg_g: B::Buffer,
    ml_p: B::Buffer,
    ml_g: B::Buffer,
    stats_partial: B::Buffer,
    stats: B::Buffer,
    d_ml: B::Buffer,
    d_mag: B::Buffer,
    d_sp: B::Buffer,
    bwd_frames: B::Buffer,
    d_wav: B::Buffer,
}

/// Pre-allocated GPU workspace for [`GpuMultiResSpecLoss`] (zero allocation and zero mid-step
/// sync).
pub struct SpecLossWorkspace<B: Backend> {
    /// Batch size.
    pub batch: usize,
    /// Waveform sample length.
    pub wav_len: usize,
    res: Vec<ResScratch<B>>,
    /// Accumulated waveform gradient `[B, wav_len]` on GPU.
    pub d_wav: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for SpecLossWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpecLossWorkspace")
            .field("batch", &self.batch)
            .field("wav_len", &self.wav_len)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SpecLossWorkspace<B> {
    /// Reads the combined scalar multi-resolution loss from the 4 tiny GPU stats buffers.
    ///
    /// # Errors
    /// Propagates GPU readback errors.
    pub fn read_loss(&self) -> Result<f32> {
        let mut tot = 0.0f32;
        for r in &self.res {
            let s: Vec<f32> = r.stats.to_vec()?;
            tot += s[0];
        }
        Ok(tot)
    }
}

/// Multi-resolution STFT + Log-Mel + Spectral-Convergence loss (256/512/1024/2048),
/// executing all 4 resolutions (forward + reduction + adjoint backward) in a single command buffer.
pub struct GpuMultiResSpecLoss<B: Backend> {
    entries: Vec<ResEntry<B>>,
    dummy_bias: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for GpuMultiResSpecLoss<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMultiResSpecLoss")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuMultiResSpecLoss<B> {
    /// Initializes the default 4-resolution 24 kHz speech STFT loss
    /// ([`MultiResSpecConfig::speech_24k`]).
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B) -> Result<Self> {
        Self::with_config(dev, &MultiResSpecConfig::speech_24k())
    }

    /// Initializes a configurable multi-resolution STFT + Log-Mel + Spectral-Convergence loss
    /// for any sample rate and resolution list.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] for invalid configs or propagates GPU errors.
    pub fn with_config(dev: &B, cfg: &MultiResSpecConfig) -> Result<Self> {
        cfg.validate()?;
        let mut max_mels = 1usize;
        let mut entries = Vec::with_capacity(cfg.resolutions.len());
        for r in &cfg.resolutions {
            max_mels = max_mels.max(r.n_mels);
            let fb = make_mel_fb(r.n_fft, r.n_mels, cfg.sample_rate, cfg.fmin, cfg.fmax);
            entries.push(ResEntry {
                n_fft: r.n_fft,
                hop: r.hop,
                n_mels: r.n_mels,
                n_freq: r.n_fft / 2 + 1,
                win: dev.device_buffer_from_slice(&hann_window(r.n_fft))?,
                mel_fb: dev.device_buffer_from_slice(&fb)?,
            });
        }
        let dummy_bias = dev.device_buffer_from_slice(&vec![0.0f32; max_mels])?;
        Ok(Self {
            entries,
            dummy_bias,
        })
    }

    /// Allocates a reusable GPU workspace for `(batch, wav_len)`.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn alloc_workspace(
        &self,
        dev: &B,
        batch: usize,
        wav_len: usize,
    ) -> Result<SpecLossWorkspace<B>> {
        let dev_f32 =
            |n: usize| dev.alloc_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Device);
        let host_f32 = |n: usize| {
            dev.alloc_zeroed_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Host)
        };
        let mut res = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            let p = SharedAudioOps::<B>::stft_params(batch, wav_len, e.n_fft, e.hop, true)?;
            let nf = p.n_frames as usize;
            let rows = batch * nf;
            let mag_len = rows * e.n_freq;
            let mel_len = rows * e.n_mels;
            res.push(ResScratch {
                n_frames: nf,
                sp_p: dev_f32(mag_len * 2)?,
                sp_g: dev_f32(mag_len * 2)?,
                mg_p: dev_f32(mag_len)?,
                mg_g: dev_f32(mag_len)?,
                ml_p: dev_f32(mel_len)?,
                ml_g: dev_f32(mel_len)?,
                stats_partial: dev_f32(64 * 4)?,
                stats: host_f32(4)?,
                d_ml: dev_f32(mel_len)?,
                d_mag: dev_f32(mag_len)?,
                d_sp: dev_f32(mag_len * 2)?,
                bwd_frames: dev_f32(rows * e.n_fft)?,
                d_wav: dev_f32(batch * wav_len)?,
            });
        }
        Ok(SpecLossWorkspace {
            batch,
            wav_len,
            res,
            d_wav: host_f32(batch * wav_len)?,
        })
    }

    /// Encodes all 4 resolutions (forward, GPU reduction, and exact adjoint backward) into a single
    /// command encoder with zero host synchronization. Writes accumulated gradient into `ws.d_wav`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_loss_and_grad<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_pred: B::View<'_>,
        wav_gt: B::View<'_>,
        ws: &SpecLossWorkspace<B>,
        loss_weight: f32,
    ) -> Result<()> {
        let n_res = self.entries.len() as f32;
        let tot_wav = ws.batch * ws.wav_len;

        for (idx, (e, r)) in self.entries.iter().zip(ws.res.iter()).enumerate() {
            let p = SharedAudioOps::<B>::stft_params(ws.batch, ws.wav_len, e.n_fft, e.hop, true)?;
            let rows = ws.batch * r.n_frames;
            let mag_len = rows * e.n_freq;
            let mel_len = rows * e.n_mels;

            // Fused forward STFT + Mag + MelFB
            audio.stft_fwd_mag(enc, wav_pred, e.win.view(), r.sp_p.view(), r.mg_p.view(), p)?;
            audio.stft_fwd_mag(enc, wav_gt, e.win.view(), r.sp_g.view(), r.mg_g.view(), p)?;
            audio.gemm_nt(
                enc,
                r.mg_p.view(),
                e.mel_fb.view(),
                self.dummy_bias.view(),
                r.ml_p.view(),
                rows,
                e.n_freq,
                e.n_mels,
                false,
                1.0,
                0.0,
            )?;
            audio.gemm_nt(
                enc,
                r.mg_g.view(),
                e.mel_fb.view(),
                self.dummy_bias.view(),
                r.ml_g.view(),
                rows,
                e.n_freq,
                e.n_mels,
                false,
                1.0,
                0.0,
            )?;

            // Zero-sync GPU stats reduction & gradients
            let sp = SpecLossParams {
                mag_len: mag_len as u32,
                mel_len: mel_len as u32,
                loss_weight,
                n_res,
                mel_min: 1e-5,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            audio.spec_stats_parallel(
                enc,
                r.mg_p.view(),
                r.mg_g.view(),
                r.ml_p.view(),
                r.ml_g.view(),
                r.stats_partial.view(),
                r.stats.view(),
                sp,
            )?;
            audio.spec_grad_mel(enc, r.ml_p.view(), r.ml_g.view(), r.d_ml.view(), sp)?;
            audio.spec_grad_mag(
                enc,
                r.mg_p.view(),
                r.mg_g.view(),
                r.stats.view(),
                r.d_mag.view(),
                sp,
            )?;

            // Backprop d_ml @ mel_fb into d_mag, then fused spec_mag_bwd + stft_bwd + OLA acc
            audio.gemm_nn(
                enc,
                r.d_ml.view(),
                e.mel_fb.view(),
                r.d_mag.view(),
                rows,
                e.n_mels,
                e.n_freq,
                1.0,
                1.0,
            )?;
            if audio.has_fused_stft_bwd() {
                audio.spec_mag_stft_bwd_acc(
                    enc,
                    r.sp_p.view(),
                    r.mg_p.view(),
                    r.d_mag.view(),
                    e.win.view(),
                    r.bwd_frames.view(),
                    ws.d_wav.view(),
                    p,
                    idx > 0,
                )?;
            } else {
                audio.spec_mag_bwd(
                    enc,
                    r.sp_p.view(),
                    r.mg_p.view(),
                    r.d_mag.view(),
                    r.d_sp.view(),
                    mag_len,
                    0.0,
                )?;
                audio.stft_bwd(
                    enc,
                    r.d_sp.view(),
                    e.win.view(),
                    r.bwd_frames.view(),
                    r.d_wav.view(),
                    p,
                )?;

                // Accumulate into ws.d_wav (overwrite on idx == 0, add on idx > 0)
                let acc_beta = if idx == 0 { 0.0 } else { 1.0 };
                audio.axpby(
                    enc,
                    ws.d_wav.view(),
                    r.d_wav.view(),
                    ws.d_wav.view(),
                    tot_wav,
                    acc_beta,
                    1.0,
                )?;
            }
        }
        Ok(())
    }

    /// Convenience one-shot helper allocating a temporary workspace and returning `(loss, d_wav)`.
    ///
    /// # Errors
    /// Propagates GPU dispatch or readback errors.
    #[allow(clippy::too_many_arguments)]
    pub fn loss_and_grad(
        &self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        wav_pred: &B::Buffer,
        wav_gt: &B::Buffer,
        batch: usize,
        wav_len: usize,
        loss_weight: f32,
    ) -> Result<(f32, B::Buffer)> {
        let ws = self.alloc_workspace(dev, batch, wav_len)?;
        {
            let mut enc = dev.begin_batch()?;
            self.encode_loss_and_grad(
                &mut enc,
                audio,
                wav_pred.view(),
                wav_gt.view(),
                &ws,
                loss_weight,
            )?;
            enc.commit_and_wait()?;
        }
        let loss = ws.read_loss()?;
        Ok((loss, ws.d_wav))
    }
}

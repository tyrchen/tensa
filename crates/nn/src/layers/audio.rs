//! Audio & neural speech/music layers (`Snake1d`, `AdaIn1d`, `MelSpectrogram`,
//! `MultiResStftLoss`) built on `tensa-autograd` (`clade:RFC-146`, `clade:DES-481`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::{
    MelSpecConfig, Variable, adain1d, mel_spectrogram, multi_res_stft_loss, snake1d,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::Result,
    layers::Linear,
    module::{Module, Parameter, join_prefix},
};

/// Learnable periodic Snake1D activation (`x + sin²(alpha * x) / alpha`) used in BigVGAN,
/// ISTFTNet, and Descript Audio Codec.
#[derive(Debug, Clone)]
pub struct Snake1d<B: PrimBackend> {
    /// Per-channel learnable frequency parameter `[channels]`.
    pub alpha: Parameter<B>,
}

impl<B: PrimBackend> Snake1d<B> {
    /// Creates a [`Snake1d`] activation initialized with `alpha = 1.0`.
    ///
    /// # Errors
    /// Propagates device allocation errors.
    pub fn new(dev: &Device<B>, channels: usize) -> Result<Self> {
        let ones = vec![1.0_f32; channels];
        let t = Tensor::from_slice_f32(dev, &ones, [channels])?;
        Ok(Self {
            alpha: Parameter::new(t),
        })
    }

    /// Forward pass `[B, C, T] -> [B, C, T]`.
    ///
    /// # Errors
    /// Propagates autograd execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(snake1d(x, &self.alpha.var())?)
    }
}

impl<B: PrimBackend> Module<B> for Snake1d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "alpha"), self.alpha.clone());
    }
}

/// Adaptive 1D Instance Normalization layer (`AdaIn1d`) with a learned style projection
/// `Linear(style_dim -> 2 * channels)` producing `(gamma, beta)`.
#[derive(Debug, Clone)]
pub struct AdaIn1d<B: PrimBackend> {
    /// Style projection `style[B, style_dim] -> [B, 2 * channels]`.
    pub fc: Linear<B>,
    /// Whether to apply `(1 + gamma) * norm + beta` (StyleTTS2/Kokoro convention).
    pub add_one: bool,
    /// Numerical stability epsilon for InstanceNorm variance.
    pub eps: f32,
}

impl<B: PrimBackend> AdaIn1d<B> {
    /// Creates a new [`AdaIn1d`] layer (`add_one = true`, `eps = 1e-5`).
    ///
    /// # Errors
    /// Propagates parameter allocation errors.
    pub fn new(dev: &Device<B>, style_dim: usize, channels: usize) -> Result<Self> {
        let fc = Linear::new(dev, style_dim, 2 * channels, true)?;
        Ok(Self {
            fc,
            add_one: true,
            eps: 1e-5,
        })
    }

    /// Forward pass for `x: [B, C, T]` and `style: [B, style_dim]`.
    ///
    /// # Errors
    /// Propagates linear or AdaIN execution errors.
    pub fn forward(&self, x: &Variable<B>, style: &Variable<B>) -> Result<Variable<B>> {
        let gb = self.fc.forward(style)?;
        Ok(adain1d(x, &gb, self.add_one, self.eps)?)
    }
}

impl<B: PrimBackend> Module<B> for AdaIn1d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.fc.named_parameters(&join_prefix(prefix, "fc"), out);
    }
}

/// Differentiable log-Mel spectrogram transform module (analogous to
/// `torchaudio.transforms.MelSpectrogram` + log compression).
#[derive(Debug, Clone, Copy)]
pub struct MelSpectrogram {
    /// Active sample rate, FFT size, hop, Mel bin count, and frequency range.
    pub cfg: MelSpecConfig,
}

impl MelSpectrogram {
    /// Creates a [`MelSpectrogram`] module after validating `cfg`.
    ///
    /// # Errors
    /// Returns an error if `cfg` has invalid parameters.
    pub fn new(cfg: MelSpecConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self { cfg })
    }

    /// Forward pass `wav[B, L]` (or `[L]`) -> `log_mel[B, T_frames, n_mel]`.
    ///
    /// # Errors
    /// Propagates STFT or matmul errors.
    pub fn forward<B: PrimBackend>(&self, wav: &Variable<B>) -> Result<Variable<B>> {
        Ok(mel_spectrogram(wav, self.cfg)?)
    }
}

/// Differentiable multi-resolution STFT loss module (Spectral Convergence + Log-Magnitude L1).
#[derive(Debug, Clone)]
pub struct MultiResStftLoss {
    /// `(n_fft, hop_length)` pairs evaluated and averaged.
    pub resolutions: Vec<(usize, usize)>,
}

impl Default for MultiResStftLoss {
    fn default() -> Self {
        Self {
            resolutions: vec![(256, 64), (512, 128), (1024, 256)],
        }
    }
}

impl MultiResStftLoss {
    /// Creates a [`MultiResStftLoss`] module with explicit `(n_fft, hop_length)` pairs.
    #[must_use]
    pub const fn new(resolutions: Vec<(usize, usize)>) -> Self {
        Self { resolutions }
    }

    /// Computes scalar multi-resolution STFT loss between `pred` and `target` waveforms.
    ///
    /// # Errors
    /// Propagates STFT or shape errors.
    pub fn forward<B: PrimBackend>(
        &self,
        pred: &Variable<B>,
        target: &Variable<B>,
    ) -> Result<Variable<B>> {
        Ok(multi_res_stft_loss(pred, target, &self.resolutions)?)
    }
}

//! Differentiable audio & 1D neural speech/music primitives for `tensa-autograd`
//! (`clade:RFC-146`, `clade:DES-481`).
//!
//! Provides both:
//! - Backend-agnostic differentiable [`Variable`] ops (`snake1d`, `adain1d`, `mel_spectrogram`,
//!   `multi_res_stft_loss`) running seamlessly on CPU, Apple Metal, and NVIDIA CUDA (supporting
//!   higher-order graphs).
//! - Zero-copy fused GPU [`CustomFunction`] super-ops (`FusedSnake1dFn`, `FusedAdaIn1dFn`,
//!   `FusedStftFn`) directly backed by `tensa-ops` [`SharedAudioOps`] kernels with zero
//!   intermediate HBM allocations.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, CommandList, DType};
use tensa_ops::{SharedAudioOps, TrainBackend};
use tensa_tensor::{Layout, PrimBackend, Tensor};

use crate::{
    custom::{CustomFunction, FunctionCtx, apply_custom},
    error::{AutogradError, Result},
    norm_seq::stft_diff,
    variable::Variable,
};

/// Configurable parameters for differentiable [`mel_spectrogram`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelSpecConfig {
    /// Audio sample rate in Hz (e.g., `16_000`, `24_000`, `44_100`, `48_000`).
    pub sample_rate: usize,
    /// Power-of-two FFT window size in `16..=2048`.
    pub n_fft: usize,
    /// Frame hop in samples (`> 0`).
    pub hop_length: usize,
    /// Number of Mel bins (`1..=1024`).
    pub n_mel: usize,
    /// Lower Mel frequency bound in Hz (`>= 0.0`).
    pub fmin: f32,
    /// Upper Mel frequency bound in Hz (`<= sample_rate / 2`).
    pub fmax: f32,
    /// Minimum linear amplitude clamp before `ln` (default `1e-5`).
    pub min_val: f32,
}

impl Default for MelSpecConfig {
    fn default() -> Self {
        Self::speech_24k()
    }
}

impl MelSpecConfig {
    /// 24 kHz speech preset (`n_fft=1024, hop=300, n_mel=80`).
    #[must_use]
    pub const fn speech_24k() -> Self {
        Self {
            sample_rate: 24_000,
            n_fft: 1024,
            hop_length: 300,
            n_mel: 80,
            fmin: 0.0,
            fmax: 12_000.0,
            min_val: 1e-5,
        }
    }

    /// 16 kHz speech/ASR preset (`n_fft=512, hop=160, n_mel=80`).
    #[must_use]
    pub const fn speech_16k() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            hop_length: 160,
            n_mel: 80,
            fmin: 0.0,
            fmax: 8_000.0,
            min_val: 1e-5,
        }
    }

    /// 44.1 kHz studio/music preset (`n_fft=2048, hop=512, n_mel=128`).
    #[must_use]
    pub const fn audio_44k() -> Self {
        Self {
            sample_rate: 44_100,
            n_fft: 2048,
            hop_length: 512,
            n_mel: 128,
            fmin: 0.0,
            fmax: 22_050.0,
            min_val: 1e-5,
        }
    }

    /// 48 kHz studio/music preset (`n_fft=2048, hop=480, n_mel=128`).
    #[must_use]
    pub const fn audio_48k() -> Self {
        Self {
            sample_rate: 48_000,
            n_fft: 2048,
            hop_length: 480,
            n_mel: 128,
            fmin: 0.0,
            fmax: 24_000.0,
            min_val: 1e-5,
        }
    }

    /// Validates configuration invariants.
    ///
    /// # Errors
    /// Returns [`AutogradError::InvalidGrad`] when any parameter is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0
            || !self.n_fft.is_power_of_two()
            || !(16..=2048).contains(&self.n_fft)
            || self.hop_length == 0
            || self.n_mel == 0
            || self.n_mel > 1024
        {
            return Err(AutogradError::InvalidGrad(format!(
                "invalid MelSpecConfig: {self:?}"
            )));
        }
        let nyq = self.sample_rate as f32 * 0.5;
        if !self.fmin.is_finite()
            || !self.fmax.is_finite()
            || self.fmin < 0.0
            || self.fmax <= self.fmin
            || self.fmax > nyq + 1e-3
            || !self.min_val.is_finite()
            || self.min_val <= 0.0
        {
            return Err(AutogradError::InvalidGrad(format!(
                "invalid MelSpecConfig frequency/clamp bounds: {self:?}"
            )));
        }
        Ok(())
    }
}

/// Slaney-normalized triangular Mel filterbank `[n_freq, n_mel]` (transposed for `mag @ fb`).
fn build_mel_fb_transposed(cfg: MelSpecConfig) -> Vec<f32> {
    let hz2mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel2hz = |m: f32| 700.0 * (10.0_f32.powf(m / 2595.0) - 1.0);
    let m_lo = hz2mel(cfg.fmin);
    let m_hi = hz2mel(cfg.fmax);
    let n_pts = cfg.n_mel + 2;
    let hz: Vec<f32> = (0..n_pts)
        .map(|i| mel2hz(m_lo + (m_hi - m_lo) * (i as f32) / ((n_pts - 1) as f32)))
        .collect();
    let n_freq = cfg.n_fft / 2 + 1;
    let freqs: Vec<f32> = (0..n_freq)
        .map(|i| (cfg.sample_rate as f32 * 0.5) * (i as f32) / ((n_freq - 1) as f32))
        .collect();
    let mut fb_t = vec![0.0_f32; n_freq * cfg.n_mel];
    for i in 0..cfg.n_mel {
        let (lo, mid, hi) = (hz[i], hz[i + 1], hz[i + 2]);
        let enorm = 2.0 / (hi - lo).max(1e-8);
        for (k, &f) in freqs.iter().enumerate() {
            let up = (f - lo) / (mid - lo).max(1e-8);
            let dn = (hi - f) / (hi - mid).max(1e-8);
            fb_t[k * cfg.n_mel + i] = up.min(dn).max(0.0) * enorm;
        }
    }
    fb_t
}

/// Differentiable Snake1D periodic activation `x + sin²(alpha * x) / alpha` (`BigVGAN` /
/// `ISTFTNet` / `DAC`).
///
/// Supports `x: [B, C, T]` (or `[C, T]`) and `alpha: [C]` (or broadcastable `[1, C, 1]`).
///
/// # Errors
/// Propagates shape mismatch or tensor execution errors.
pub fn snake1d<B: PrimBackend>(x: &Variable<B>, alpha: &Variable<B>) -> Result<Variable<B>> {
    let dims = x.dims();
    let alpha_b = match (dims.len(), alpha.dims()) {
        (3, [c]) if *c == dims[1] => alpha.reshape([1, *c, 1])?,
        (2, [c]) if *c == dims[0] => alpha.reshape([*c, 1])?,
        _ => alpha.clone(),
    };
    let ax = x.mul(&alpha_b)?;
    let sin_sq = ax.sin()?.square()?;
    let safe_inv = alpha_b.add_scalar(1e-9)?.recip()?;
    x.add(&sin_sq.mul(&safe_inv)?)
}

/// Differentiable 1D Adaptive Instance Normalization (`AdaIN1d`, used in StyleTTS2 / Kokoro /
/// audio DiT/vocoders).
///
/// Normalizes `x: [B, C, T]` across the time axis `T` per `(batch, channel)` and modulates using
/// `gamma_beta: [B, 2 * C]` split into `gamma = [:, 0..C]` and `beta = [:, C..2*C]`:
/// `y = (if add_one { 1 + gamma } else { gamma }) * ((x - mean) * rstd) + beta`.
///
/// # Errors
/// Propagates shape mismatch or tensor execution errors.
pub fn adain1d<B: PrimBackend>(
    x: &Variable<B>,
    gamma_beta: &Variable<B>,
    add_one: bool,
    eps: f32,
) -> Result<Variable<B>> {
    let dims = x.dims();
    if dims.len() != 3 {
        return Err(AutogradError::InvalidGrad(format!(
            "adain1d expects 3D x [B, C, T], got {dims:?}"
        )));
    }
    let (b, c, _t) = (dims[0], dims[1], dims[2]);
    if gamma_beta.dims() != [b, 2 * c] {
        return Err(AutogradError::InvalidGrad(format!(
            "adain1d expects gamma_beta [{b}, {}], got {:?}",
            2 * c,
            gamma_beta.dims()
        )));
    }
    let mean = x.mean_dim(2, true)?;
    let centered = x.sub(&mean)?;
    let var = centered.square()?.mean_dim(2, true)?;
    let norm = centered.mul(&var.add_scalar(eps)?.rsqrt()?)?;

    let gamma = gamma_beta.narrow(1, 0, c)?.reshape([b, c, 1])?;
    let beta = gamma_beta.narrow(1, c, c)?.reshape([b, c, 1])?;
    let scale = if add_one {
        gamma.add_scalar(1.0)?
    } else {
        gamma
    };
    norm.mul(&scale)?.add(&beta)
}

/// Differentiable log-Mel spectrogram `[B, L]` (or `[L]`) -> `[B, T_frames, n_mel]` (or
/// `[T_frames, n_mel]`) supporting any sample rate, FFT size, hop length, and Mel channel count.
///
/// # Errors
/// Propagates config validation, STFT, or matmul errors.
pub fn mel_spectrogram<B: PrimBackend>(
    wav: &Variable<B>,
    cfg: MelSpecConfig,
) -> Result<Variable<B>> {
    cfg.validate()?;
    let spec = stft_diff(wav, cfg.n_fft, cfg.hop_length, None)?;
    let last_dim = (spec.rank() - 1) as i32;
    let re = spec.narrow(last_dim, 0, 1)?;
    let im = spec.narrow(last_dim, 1, 1)?;
    let mag_sq = re.square()?.add(&im.square()?)?;
    // Remove trailing singleton axis `[..., n_freq, 1] -> [..., n_freq]`
    let mag_dims: Vec<usize> = mag_sq.dims()[..mag_sq.rank() - 1].to_vec();
    let mag = mag_sq.reshape(mag_dims)?.add_scalar(1e-9)?.sqrt()?;

    let fb_t = build_mel_fb_transposed(cfg);
    let n_freq = cfg.n_fft / 2 + 1;
    let fb_var = Variable::constant(Tensor::from_slice_f32(
        wav.device(),
        &fb_t,
        [n_freq, cfg.n_mel],
    )?);
    let mel = mag.matmul(&fb_var)?;
    mel.clamp(cfg.min_val, f32::MAX)?.log()
}

/// Differentiable multi-resolution STFT loss (Spectral Convergence + Log-Magnitude L1) over an
/// arbitrary list of `(n_fft, hop_length)` resolutions.
///
/// Inputs: `pred` and `target` waveforms with identical shape `[B, L]` or `[L]`.
/// Returns a scalar [`Variable`] suitable for `.backward()`.
///
/// # Errors
/// Propagates shape, config, or STFT errors.
pub fn multi_res_stft_loss<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    resolutions: &[(usize, usize)],
) -> Result<Variable<B>> {
    if pred.dims() != target.dims() {
        return Err(AutogradError::InvalidGrad(format!(
            "multi_res_stft_loss shape mismatch: pred={:?} vs target={:?}",
            pred.dims(),
            target.dims()
        )));
    }
    if resolutions.is_empty() {
        return Err(AutogradError::InvalidGrad(
            "multi_res_stft_loss requires at least one (n_fft, hop_length) resolution".into(),
        ));
    }
    let mut total: Option<Variable<B>> = None;
    for &(n_fft, hop) in resolutions {
        let sp = stft_diff(pred, n_fft, hop, None)?;
        let st = stft_diff(target, n_fft, hop, None)?;
        let last = (sp.rank() - 1) as i32;
        let mp = sp
            .narrow(last, 0, 1)?
            .square()?
            .add(&sp.narrow(last, 1, 1)?.square()?)?
            .add_scalar(1e-7)?
            .sqrt()?;
        let mt = st
            .narrow(last, 0, 1)?
            .square()?
            .add(&st.narrow(last, 1, 1)?.square()?)?
            .add_scalar(1e-7)?
            .sqrt()?;
        // Spectral convergence: ||mt - mp||_F / (||mt||_F + eps)
        let diff_norm = mt.sub(&mp)?.square()?.sum_all()?.add_scalar(1e-7)?.sqrt()?;
        let ref_norm = mt.square()?.sum_all()?.add_scalar(1e-7)?.sqrt()?;
        let sc = diff_norm.div(&ref_norm)?;
        // Log magnitude L1
        let log_l1 = mp
            .clamp(1e-5, f32::MAX)?
            .log()?
            .l1_loss(&mt.clamp(1e-5, f32::MAX)?.log()?)?;
        let res_loss = sc.add(&log_l1)?;
        total = Some(match total {
            Some(acc) => acc.add(&res_loss)?,
            None => res_loss,
        });
    }
    let Some(sum) = total else {
        return Err(AutogradError::InvalidGrad(
            "empty resolution accumulator".into(),
        ));
    };
    sum.mul_scalar(1.0 / resolutions.len() as f32)
}

// ================================================================================================
// Zero-Copy Fused GPU `SharedAudioOps` CustomFunction Bridges
// ================================================================================================

fn alloc_contig_f32<B: PrimBackend>(
    device: &tensa_tensor::Device<B>,
    dims: &[usize],
) -> Result<Tensor<B>> {
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        device
            .allocator()
            .alloc_zeroed(numel.max(1) * DType::F32.byte_size(), device.placement())?,
    );
    Ok(Tensor::from_storage(
        device.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        DType::F32,
    )?)
}

/// Fused GPU BigVGAN Snake1D [`CustomFunction`] wrapping `SharedAudioOps::snake1d_fwd` &
/// `snake1d_bwd` (`y = x + sin²(exp(log_alpha) * x) / exp(log_alpha)`).
///
/// Inputs: `[x: [B, T, C] (channel-last), log_alpha: [C]]` (FP32 contiguous).
pub struct FusedSnake1dFn<B: Backend> {
    audio_ops: Arc<SharedAudioOps<B>>,
    clamp_abs: f32,
}

impl<B: Backend> fmt::Debug for FusedSnake1dFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedSnake1dFn")
            .field("clamp_abs", &self.clamp_abs)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedSnake1dFn<B> {
    /// Creates a fused Snake1D super-op bound to `audio_ops` (`clamp_abs = 10.0`).
    #[must_use]
    pub const fn new(audio_ops: Arc<SharedAudioOps<B>>) -> Self {
        Self {
            audio_ops,
            clamp_abs: 10.0,
        }
    }

    /// Applies fused GPU `Snake1D(x, log_alpha)` inside the autograd graph.
    ///
    /// # Errors
    /// Propagates shape or GPU execution errors.
    pub fn apply(
        audio_ops: Arc<SharedAudioOps<B>>,
        x: &Variable<B>,
        log_alpha: &Variable<B>,
    ) -> Result<Variable<B>> {
        apply_custom(Self::new(audio_ops), &[x, log_alpha])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedSnake1dFn<B> {
    fn name(&self) -> &'static str {
        "FusedSnake1d"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 2 {
            return Err(AutogradError::InvalidGrad(
                "FusedSnake1d expects 2 inputs (x, log_alpha)".into(),
            ));
        }
        let x = inputs[0].contiguous()?;
        let log_alpha = inputs[1].contiguous()?;
        let dims = x.dims();
        if dims.len() != 3 || log_alpha.dims() != [dims[2]] {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedSnake1d expects x [B, T, C] and log_alpha [C], got {:?} and {:?}",
                dims,
                log_alpha.dims()
            )));
        }
        let rows = dims[0] * dims[1];
        let cols = dims[2];
        let y = alloc_contig_f32(x.device(), dims)?;
        x.device().flush()?;
        let backend = x.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.snake1d_fwd(
            &mut enc,
            x.storage().view()?,
            log_alpha.storage().view()?,
            y.storage().view()?,
            rows,
            cols,
            self.clamp_abs,
        )?;
        enc.commit_and_wait()?;
        ctx.save_for_backward(vec![x, log_alpha]);
        Ok(y)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let x = &saved[0];
        let log_alpha = &saved[1];
        let dy = grad_output.data().contiguous()?;
        let dims = x.dims();
        let rows = dims[0] * dims[1];
        let cols = dims[2];
        let dx = alloc_contig_f32(x.device(), dims)?;
        let dalpha = alloc_contig_f32(x.device(), log_alpha.dims())?;
        x.device().flush()?;
        let backend = x.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.snake1d_bwd(
            &mut enc,
            x.storage().view()?,
            log_alpha.storage().view()?,
            dy.storage().view()?,
            dx.storage().view()?,
            dalpha.storage().view()?,
            rows,
            cols,
            self.clamp_abs,
            0.0,
            0.0,
        )?;
        enc.commit_and_wait()?;
        Ok(vec![
            Some(Variable::constant(dx)),
            Some(Variable::constant(dalpha)),
        ])
    }
}

/// Fused GPU AdaIN1D [`CustomFunction`] wrapping `SharedAudioOps::adain1d_fwd` & `adain1d_bwd`.
///
/// Inputs: `[x: [B, T, C] (channel-last), gamma_beta: [B, 2 * C]]` (FP32 contiguous).
pub struct FusedAdaIn1dFn<B: Backend> {
    audio_ops: Arc<SharedAudioOps<B>>,
    add_one: bool,
    eps: f32,
}

impl<B: Backend> fmt::Debug for FusedAdaIn1dFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedAdaIn1dFn")
            .field("add_one", &self.add_one)
            .field("eps", &self.eps)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedAdaIn1dFn<B> {
    /// Creates a fused AdaIN1D super-op bound to `audio_ops`.
    #[must_use]
    pub const fn new(audio_ops: Arc<SharedAudioOps<B>>, add_one: bool, eps: f32) -> Self {
        Self {
            audio_ops,
            add_one,
            eps,
        }
    }

    /// Applies fused GPU `AdaIN1D(x, gamma_beta)` on channel-last `[B, T, C]` inside the autograd
    /// graph.
    ///
    /// # Errors
    /// Propagates shape or GPU execution errors.
    pub fn apply(
        audio_ops: Arc<SharedAudioOps<B>>,
        x: &Variable<B>,
        gamma_beta: &Variable<B>,
        add_one: bool,
        eps: f32,
    ) -> Result<Variable<B>> {
        apply_custom(Self::new(audio_ops, add_one, eps), &[x, gamma_beta])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedAdaIn1dFn<B> {
    fn name(&self) -> &'static str {
        "FusedAdaIn1d"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 2 {
            return Err(AutogradError::InvalidGrad(
                "FusedAdaIn1d expects 2 inputs (x, gamma_beta)".into(),
            ));
        }
        let x = inputs[0].contiguous()?;
        let gb = inputs[1].contiguous()?;
        let dims = x.dims();
        if dims.len() != 3 || gb.dims() != [dims[0], 2 * dims[2]] {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAdaIn1d expects x [B, T, C] and gamma_beta [B, 2C], got {:?} and {:?}",
                dims,
                gb.dims()
            )));
        }
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        let y = alloc_contig_f32(x.device(), dims)?;
        let mean = alloc_contig_f32(x.device(), &[b, c])?;
        let rstd = alloc_contig_f32(x.device(), &[b, c])?;
        x.device().flush()?;
        let backend = x.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.adain1d_fwd(
            &mut enc,
            x.storage().view()?,
            gb.storage().view()?,
            y.storage().view()?,
            mean.storage().view()?,
            rstd.storage().view()?,
            b,
            t,
            c,
            self.add_one,
            self.eps,
        )?;
        enc.commit_and_wait()?;
        ctx.save_for_backward(vec![x, gb, mean, rstd]);
        Ok(y)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let (x, gb, mean, rstd) = (&saved[0], &saved[1], &saved[2], &saved[3]);
        let dy = grad_output.data().contiguous()?;
        let dims = x.dims();
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        let dx = alloc_contig_f32(x.device(), dims)?;
        let dgb = alloc_contig_f32(x.device(), gb.dims())?;
        x.device().flush()?;
        let backend = x.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.adain1d_bwd(
            &mut enc,
            x.storage().view()?,
            gb.storage().view()?,
            mean.storage().view()?,
            rstd.storage().view()?,
            dy.storage().view()?,
            dx.storage().view()?,
            dgb.storage().view()?,
            b,
            t,
            c,
            self.add_one,
            self.eps,
        )?;
        enc.commit_and_wait()?;
        Ok(vec![
            Some(Variable::constant(dx)),
            Some(Variable::constant(dgb)),
        ])
    }
}

/// Fused GPU shared-memory Radix-2 STFT [`CustomFunction`] wrapping `SharedAudioOps::stft_fwd`
/// & `stft_bwd`.
///
/// Input: `[wav: [B, L]]` (FP32 contiguous) -> Output: `[B, n_frames, n_fft/2 + 1, 2]`.
pub struct FusedStftFn<B: Backend> {
    audio_ops: Arc<SharedAudioOps<B>>,
    n_fft: usize,
    hop: usize,
    center: bool,
}

impl<B: Backend> fmt::Debug for FusedStftFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedStftFn")
            .field("n_fft", &self.n_fft)
            .field("hop", &self.hop)
            .field("center", &self.center)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedStftFn<B> {
    /// Creates a fused GPU STFT super-op bound to `audio_ops`.
    #[must_use]
    pub const fn new(
        audio_ops: Arc<SharedAudioOps<B>>,
        n_fft: usize,
        hop: usize,
        center: bool,
    ) -> Self {
        Self {
            audio_ops,
            n_fft,
            hop,
            center,
        }
    }

    /// Applies fused GPU STFT to `wav: [B, L]` inside the autograd graph.
    ///
    /// # Errors
    /// Propagates shape, parameter validation, or GPU execution errors.
    pub fn apply(
        audio_ops: Arc<SharedAudioOps<B>>,
        wav: &Variable<B>,
        n_fft: usize,
        hop: usize,
        center: bool,
    ) -> Result<Variable<B>> {
        apply_custom(Self::new(audio_ops, n_fft, hop, center), &[wav])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedStftFn<B> {
    fn name(&self) -> &'static str {
        "FusedStft"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 1 {
            return Err(AutogradError::InvalidGrad(
                "FusedStft expects 1 input (wav)".into(),
            ));
        }
        let wav = inputs[0].contiguous()?;
        let dims = wav.dims();
        if dims.len() != 2 {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedStft expects 2D wav [B, L], got {dims:?}"
            )));
        }
        let (batch, wav_len) = (dims[0], dims[1]);
        let stft_p =
            SharedAudioOps::<B>::stft_params(batch, wav_len, self.n_fft, self.hop, self.center)?;
        let win_vec: Vec<f32> = (0..self.n_fft)
            .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / (self.n_fft as f32)).cos()))
            .collect();
        let win = Tensor::from_slice_f32(wav.device(), &win_vec, [self.n_fft])?;
        let spec = alloc_contig_f32(
            wav.device(),
            &[batch, stft_p.n_frames as usize, stft_p.n_freq as usize, 2],
        )?;
        wav.device().flush()?;
        let backend = wav.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.stft_fwd(
            &mut enc,
            wav.storage().view()?,
            win.storage().view()?,
            spec.storage().view()?,
            stft_p,
        )?;
        enc.commit_and_wait()?;
        ctx.save_for_backward(vec![win]);
        ctx.push_u64(batch as u64);
        ctx.push_u64(wav_len as u64);
        Ok(spec)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let win = &ctx.saved_tensors()[0];
        let batch = ctx.saved_u64()[0] as usize;
        let wav_len = ctx.saved_u64()[1] as usize;
        let d_spec = grad_output.data().contiguous()?;
        let stft_p =
            SharedAudioOps::<B>::stft_params(batch, wav_len, self.n_fft, self.hop, self.center)?;
        let frames_buf = alloc_contig_f32(
            d_spec.device(),
            &[batch * stft_p.n_frames as usize * self.n_fft],
        )?;
        let d_wav = alloc_contig_f32(d_spec.device(), &[batch, wav_len])?;
        d_spec.device().flush()?;
        let backend = d_spec.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.stft_bwd(
            &mut enc,
            d_spec.storage().view()?,
            win.storage().view()?,
            frames_buf.storage().view()?,
            d_wav.storage().view()?,
            stft_p,
        )?;
        enc.commit_and_wait()?;
        Ok(vec![Some(Variable::constant(d_wav))])
    }
}

/// Fused GPU `AdaIN1d + LeakyReLU` [`CustomFunction`] wrapping
/// `SharedAudioOps::adain1d_leaky_relu_fwd` & `adain1d_leaky_relu_bwd`.
///
/// Eliminates the intermediate `[B, T, C]` global-memory round-trip between `AdaIN1d` and
/// `LeakyReLU`. Inputs: `[x: [B, T, C], gb: [B, 2*C]]` -> Output: `[B, T, C]`.
pub struct FusedAdaIn1dLeakyReluFn<B: Backend> {
    audio_ops: Arc<SharedAudioOps<B>>,
    add_one: bool,
    eps: f32,
    neg_slope: f32,
}

impl<B: Backend> fmt::Debug for FusedAdaIn1dLeakyReluFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedAdaIn1dLeakyReluFn")
            .field("add_one", &self.add_one)
            .field("eps", &self.eps)
            .field("neg_slope", &self.neg_slope)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedAdaIn1dLeakyReluFn<B> {
    /// Creates a fused GPU `AdaIN1d + LeakyReLU` super-op bound to `audio_ops`.
    #[must_use]
    pub const fn new(
        audio_ops: Arc<SharedAudioOps<B>>,
        add_one: bool,
        eps: f32,
        neg_slope: f32,
    ) -> Self {
        Self {
            audio_ops,
            add_one,
            eps,
            neg_slope,
        }
    }

    /// Applies fused GPU `AdaIN1d + LeakyReLU` to `x: [B, T, C]` and `gb: [B, 2*C]`.
    ///
    /// # Errors
    /// Propagates shape or GPU execution errors.
    pub fn apply(
        audio_ops: Arc<SharedAudioOps<B>>,
        x: &Variable<B>,
        gb: &Variable<B>,
        add_one: bool,
        eps: f32,
        neg_slope: f32,
    ) -> Result<Variable<B>> {
        apply_custom(Self::new(audio_ops, add_one, eps, neg_slope), &[x, gb])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedAdaIn1dLeakyReluFn<B> {
    fn name(&self) -> &'static str {
        "FusedAdaIn1dLeakyRelu"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 2 {
            return Err(AutogradError::InvalidGrad(
                "FusedAdaIn1dLeakyRelu expects 2 inputs (x, gb)".into(),
            ));
        }
        let x = inputs[0].contiguous()?;
        let gb = inputs[1].contiguous()?;
        let dims = x.dims();
        if dims.len() != 3 {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAdaIn1dLeakyRelu expects 3D x [B, T, C], got {dims:?}"
            )));
        }
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        if gb.dims() != [b, 2 * c] {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAdaIn1dLeakyRelu expects gb [{b}, {}], got {:?}",
                2 * c,
                gb.dims()
            )));
        }
        let y = alloc_contig_f32(x.device(), &[b, t, c])?;
        let mean = alloc_contig_f32(x.device(), &[b, c])?;
        let rstd = alloc_contig_f32(x.device(), &[b, c])?;
        x.device().flush()?;
        let backend = x.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.adain1d_leaky_relu_fwd(
            &mut enc,
            x.storage().view()?,
            gb.storage().view()?,
            y.storage().view()?,
            mean.storage().view()?,
            rstd.storage().view()?,
            b,
            t,
            c,
            self.add_one,
            self.eps,
            self.neg_slope,
        )?;
        enc.commit_and_wait()?;
        ctx.save_for_backward(vec![x, gb, mean, rstd]);
        Ok(y)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let (x, gb, mean, rstd) = (&saved[0], &saved[1], &saved[2], &saved[3]);
        let dy = grad_output.data().contiguous()?;
        let dims = x.dims();
        let (b, t, c) = (dims[0], dims[1], dims[2]);
        let dx = alloc_contig_f32(x.device(), &[b, t, c])?;
        let dgb = alloc_contig_f32(x.device(), &[b, 2 * c])?;
        x.device().flush()?;
        let backend = x.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio_ops.adain1d_leaky_relu_bwd(
            &mut enc,
            x.storage().view()?,
            gb.storage().view()?,
            mean.storage().view()?,
            rstd.storage().view()?,
            dy.storage().view()?,
            dx.storage().view()?,
            dgb.storage().view()?,
            b,
            t,
            c,
            self.add_one,
            self.eps,
            self.neg_slope,
        )?;
        enc.commit_and_wait()?;
        Ok(vec![
            Some(Variable::constant(dx)),
            Some(Variable::constant(dgb)),
        ])
    }
}

//! Strictly upstream-compatible `Chotu-TTS v0.3` DSP neural vocoder (80 Hz -> 24 kHz).
//!
//! Matches every parameter name, buffer, and synthesis equation of `KingNish24/chotu-tts`
//! `src/chotu_tts/models/v03/vocoder.py` (`59` tensors under prefix `voc.`), running 100% on GPU
//! via `tensa-autograd` (`rfft`, `irfft`, zero-copy 7-tap depthwise causal Conv1d, unfolded GEMM
//! stem) with optional `detach_lf0` to protect tonal F0 contours during Stage 3 joint training.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::too_many_arguments)]

use std::{collections::BTreeMap, f64::consts::PI};

use rand::{Rng, SeedableRng, rngs::StdRng};
use realfft::RealFftPlanner;
use tensa_audio_train::{AudioTrainError, Result, read_f32_tensor};
use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_nn::{Linear, Module, Parameter, init, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::config::{FS, HOP_80HZ, N_BAP, N_BINS, N_MCEP, OLA_TAIL, VocoderConfig, WIN_OUT};

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// Mel-cepstrum cosine synthesis basis `[N_MCEP, N_BINS]`.
#[must_use]
pub fn make_mel_basis_vocoder() -> Vec<f32> {
    let mel_max = hz_to_mel(FS as f64 * 0.5);
    let mut u = vec![0.0_f64; N_BINS];
    for (k, slot) in u.iter_mut().enumerate() {
        let f = (FS as f64 * 0.5) * (k as f64) / ((N_BINS - 1) as f64);
        *slot = hz_to_mel(f) / mel_max;
    }
    let mut out = vec![0.0_f32; N_MCEP * N_BINS];
    for m in 0..N_MCEP {
        for k in 0..N_BINS {
            out[m * N_BINS + k] = (PI * (m as f64) * u[k]).cos() as f32;
        }
    }
    out
}

/// Minimum-phase cepstral basis `[N_MCEP, N_BINS]` matching upstream `make_phi_min`.
#[must_use]
pub fn make_phi_min(phi_syn: &[f32]) -> Vec<f32> {
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(WIN_OUT);
    let c2r = planner.plan_fft_inverse(WIN_OUT);
    let mut win = vec![0.0_f64; WIN_OUT];
    win[0] = 1.0;
    for w in &mut win[1..WIN_OUT / 2] {
        *w = 2.0;
    }
    win[WIN_OUT / 2] = 1.0;

    let mut phi_min_mat = vec![0.0_f64; N_BINS * N_BINS];
    let inv_n = 1.0 / (WIN_OUT as f64);
    for row in 0..N_BINS {
        let mut spec = vec![realfft::num_complex::Complex64::new(0.0, 0.0); N_BINS];
        spec[row].re = 1.0;
        let mut ceps = vec![0.0_f64; WIN_OUT];
        let _ = c2r.process(&mut spec, &mut ceps);
        for (c, &w) in ceps.iter_mut().zip(win.iter()) {
            *c = (*c * inv_n) * w;
        }
        let mut spec_min = vec![realfft::num_complex::Complex64::new(0.0, 0.0); N_BINS];
        let _ = r2c.process(&mut ceps, &mut spec_min);
        for col in 0..N_BINS {
            phi_min_mat[row * N_BINS + col] = -spec_min[col].im;
        }
    }

    let mut out = vec![0.0_f32; N_MCEP * N_BINS];
    for m in 0..N_MCEP {
        for col in 0..N_BINS {
            let mut sum = 0.0_f64;
            for k in 0..N_BINS {
                sum += f64::from(phi_syn[m * N_BINS + k]) * phi_min_mat[k * N_BINS + col];
            }
            out[m * N_BINS + col] = sum as f32;
        }
    }
    out
}

/// 5-band triangular aperiodicity interpolation matrix `[5, 257]` matching upstream
/// `make_bap_matrix`.
#[must_use]
pub fn make_bap_matrix() -> Vec<f32> {
    let edges = [0.0_f64, 1000.0, 2000.0, 4000.0, 8000.0, FS as f64 * 0.5];
    let centers: [f64; N_BAP] = std::array::from_fn(|i| 0.5 * (edges[i] + edges[i + 1]));
    let mut mat = vec![0.0_f64; N_BAP * N_BINS];
    for k in 0..N_BINS {
        let f = (FS as f64 * 0.5) * (k as f64) / ((N_BINS - 1) as f64);
        let mut col_sum = 0.0_f64;
        for i in 0..N_BAP {
            let left = if i > 0 { centers[i - 1] } else { -1.0 };
            let mid = centers[i];
            let right = if i + 1 < N_BAP {
                centers[i + 1]
            } else {
                FS as f64
            };
            let up = if i == 0 {
                1.0
            } else {
                ((f - left) / (mid - left).max(1e-8)).clamp(0.0, 1.0)
            };
            let dn = if i == N_BAP - 1 {
                1.0
            } else {
                ((right - f) / (right - mid).max(1e-8)).clamp(0.0, 1.0)
            };
            let v = up.min(dn);
            mat[i * N_BINS + k] = v;
            col_sum += v;
        }
        let inv = 1.0 / col_sum.max(1e-8);
        for i in 0..N_BAP {
            mat[i * N_BINS + k] *= inv;
        }
    }
    mat.into_iter().map(|v| v as f32).collect()
}

fn make_w_sqrt() -> Vec<f32> {
    let mut w = vec![1.0_f64; WIN_OUT];
    for i in 0..OLA_TAIL {
        let ramp = 0.5 * (1.0 - (PI * (i as f64 + 0.5) / (OLA_TAIL as f64)).cos());
        w[i] = ramp;
        w[WIN_OUT - 1 - i] = ramp;
    }
    w.into_iter().map(|v| v.max(0.0).sqrt() as f32).collect()
}

/// Channel-axis LayerNorm for `[B, C, T]` tensors matching upstream `ChannelNorm1d`.
#[derive(Debug, Clone)]
pub struct ChannelNorm1d<B: PrimBackend> {
    /// Scale `[1, C, 1]`.
    pub weight: Parameter<B>,
    /// Bias `[1, C, 1]`.
    pub bias: Parameter<B>,
    eps: f32,
}

impl<B: PrimBackend> ChannelNorm1d<B> {
    /// Creates a new [`ChannelNorm1d`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, channels: usize) -> Result<Self> {
        Ok(Self {
            weight: Parameter::new(init::ones(dev, [1, channels, 1])?),
            bias: Parameter::new(init::zeros(dev, [1, channels, 1])?),
            eps: 1e-5,
        })
    }

    /// Forward pass `[B, C, T] -> [B, C, T]`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let mean = x.mean_dim(1, true)?;
        let diff = x.sub(&mean)?;
        let var = diff.square()?.mean_dim(1, true)?;
        Ok(diff
            .mul(&var.add_scalar(self.eps)?.rsqrt()?)?
            .mul(&self.weight.var())?
            .add(&self.bias.var())?)
    }
}

impl<B: PrimBackend> Module<B> for ChannelNorm1d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }
}

/// Causal depthwise ConvNeXt block with per-block FiLM matching upstream
/// `CausalConvNeXt1dBlockFiLM`.
#[derive(Debug, Clone)]
pub struct CausalConvNeXt1dBlockFilm<B: PrimBackend> {
    dim: usize,
    mid_dim: usize,
    dilation: usize,
    pad_left: usize,
    /// Depthwise conv weight `[dim, 1, 7]`.
    pub dwconv_weight: Parameter<B>,
    /// Depthwise conv bias `[dim]`.
    pub dwconv_bias: Parameter<B>,
    /// Channel normalization.
    pub norm: ChannelNorm1d<B>,
    /// Pointwise expansion weight `[mid_dim, dim, 1]`.
    pub pw1_weight: Parameter<B>,
    /// Pointwise expansion bias `[mid_dim]`.
    pub pw1_bias: Parameter<B>,
    /// Pointwise contraction weight `[dim, mid_dim, 1]`.
    pub pw2_weight: Parameter<B>,
    /// Pointwise contraction bias `[dim]`.
    pub pw2_bias: Parameter<B>,
}

impl<B: PrimBackend> CausalConvNeXt1dBlockFilm<B> {
    /// Creates a new [`CausalConvNeXt1dBlockFilm`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, dim: usize, mid_dim: usize, dilation: usize) -> Result<Self> {
        let k = 7usize;
        Ok(Self {
            dim,
            mid_dim,
            dilation,
            pad_left: (k - 1) * dilation,
            dwconv_weight: Parameter::new(init::kaiming_uniform(dev, [dim, 1, k], 5.0_f32.sqrt())?),
            dwconv_bias: Parameter::new(init::zeros(dev, [dim])?),
            norm: ChannelNorm1d::new(dev, dim)?,
            pw1_weight: Parameter::new(init::kaiming_uniform(
                dev,
                [mid_dim, dim, 1],
                5.0_f32.sqrt(),
            )?),
            pw1_bias: Parameter::new(init::zeros(dev, [mid_dim])?),
            pw2_weight: Parameter::new(init::kaiming_uniform(
                dev,
                [dim, mid_dim, 1],
                5.0_f32.sqrt(),
            )?),
            pw2_bias: Parameter::new(init::zeros(dev, [dim])?),
        })
    }

    /// Pure-GPU zero-copy forward pass `[B, C, T] -> [B, C, T]`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(
        &self,
        x: &Variable<B>,
        scale: &Variable<B>,
        shift: &Variable<B>,
    ) -> Result<Variable<B>> {
        let t_len = x.dims()[2];
        let x_pad = x.pad(&[(0, 0), (0, 0), (self.pad_left, 0)], 0.0)?;
        let w_v = self.dwconv_weight.var();
        let mut h = self.dwconv_bias.var().reshape([1, self.dim, 1])?;
        for j in 0..7 {
            let slice = x_pad.narrow(2, j * self.dilation, t_len)?;
            let wj = w_v.narrow(2, j, 1)?.reshape([1, self.dim, 1])?;
            h = h.add(&slice.mul(&wj)?)?;
        }
        h = self
            .norm
            .forward(&h)?
            .mul(&scale.add_scalar(1.0)?)?
            .add(shift)?;
        let h_t = h.transpose(1, 2)?;
        let w1 = self.pw1_weight.var().reshape([self.mid_dim, self.dim])?;
        let w2 = self.pw2_weight.var().reshape([self.dim, self.mid_dim])?;
        let h_t = h_t
            .linear(&w1, Some(&self.pw1_bias.var()))?
            .silu()?
            .linear(&w2, Some(&self.pw2_bias.var()))?;
        Ok(x.add(&h_t.transpose(1, 2)?)?)
    }
}

impl<B: PrimBackend> Module<B> for CausalConvNeXt1dBlockFilm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(
            join_prefix(prefix, "dwconv.weight"),
            self.dwconv_weight.clone(),
        );
        out.insert(join_prefix(prefix, "dwconv.bias"), self.dwconv_bias.clone());
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        out.insert(join_prefix(prefix, "pw1.weight"), self.pw1_weight.clone());
        out.insert(join_prefix(prefix, "pw1.bias"), self.pw1_bias.clone());
        out.insert(join_prefix(prefix, "pw2.weight"), self.pw2_weight.clone());
        out.insert(join_prefix(prefix, "pw2.bias"), self.pw2_bias.clone());
    }
}

/// Strictly upstream-compatible `Chotu-TTS v0.3` DSP neural vocoder.
#[derive(Debug, Clone)]
pub struct ChotuV03Vocoder<B: PrimBackend> {
    /// Vocoder configuration.
    pub cfg: VocoderConfig,
    /// Stem Conv1d weight `[dim, in_dim, 5]`.
    pub stem_weight: Parameter<B>,
    /// Stem Conv1d bias `[dim]`.
    pub stem_bias: Parameter<B>,
    /// Stem ChannelNorm1d.
    pub stem_norm: ChannelNorm1d<B>,
    /// 4 dilated causal ConvNeXt blocks.
    pub blocks: Vec<CausalConvNeXt1dBlockFilm<B>>,
    /// Vocoder FiLM MLP layer 0 (`128 -> 16`).
    pub voc_film_0: Linear<B>,
    /// Vocoder FiLM MLP layer 2 (`16 -> 4 * 2 * 120`).
    pub voc_film_2: Linear<B>,
    /// Output ChannelNorm1d.
    pub out_norm: ChannelNorm1d<B>,
    /// Spectral head layer 0 (`120 -> 48`).
    pub head0: Linear<B>,
    /// Spectral head layer 2 (`48 -> 3 * 257`).
    pub head2: Linear<B>,
    /// Spectral tilt head (`120 -> 1`).
    pub tilt_head: Linear<B>,
    /// Creak gain head (`48 -> 1`).
    pub creak_head: Linear<B>,
    /// Trainable minimum-phase scale scalar `[1]`.
    pub min_phase_scale: Parameter<B>,
    /// Synthesis sqrt-raised-cosine window `[512]`.
    pub w_sqrt: Parameter<B>,
    /// Sample indices `0..512` `[512]`.
    pub win_n: Parameter<B>,
    /// Fused mel-cepstrum + min-phase basis `[48, 514]`.
    pub phi_fused: Parameter<B>,
    /// 5-band aperiodicity matrix `[5, 257]`.
    pub bap_mat: Parameter<B>,
    /// Precomputed broadband noise real spectrum `[noise_frames, 257]`.
    pub noise_re: Parameter<B>,
    /// Precomputed broadband noise imag spectrum `[noise_frames, 257]`.
    pub noise_im: Parameter<B>,
    /// Precomputed low-passed creak noise real spectrum `[noise_frames, 257]`.
    pub creak_re: Parameter<B>,
    /// Precomputed low-passed creak noise imag spectrum `[noise_frames, 257]`.
    pub creak_im: Parameter<B>,
}

impl<B: PrimBackend> ChotuV03Vocoder<B> {
    /// Creates a freshly initialized [`ChotuV03Vocoder`] with exact DSP buffers.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, cfg: VocoderConfig) -> Result<Self> {
        let in_dim = cfg.in_dim();
        let blocks: Vec<_> = cfg
            .dilations
            .iter()
            .map(|&d| CausalConvNeXt1dBlockFilm::new(dev, cfg.dim, cfg.mid_dim, d))
            .collect::<Result<_>>()?;

        let w_sqrt_v = make_w_sqrt();
        let win_n_v: Vec<f32> = (0..WIN_OUT).map(|i| i as f32).collect();
        let phi_syn = make_mel_basis_vocoder();
        let phi_min = make_phi_min(&phi_syn);
        let mut phi_fused_v = Vec::with_capacity(N_MCEP * 2 * N_BINS);
        for m in 0..N_MCEP {
            phi_fused_v.extend_from_slice(&phi_syn[m * N_BINS..(m + 1) * N_BINS]);
            phi_fused_v.extend_from_slice(&phi_min[m * N_BINS..(m + 1) * N_BINS]);
        }
        let bap_mat_v = make_bap_matrix();

        let (noise_re_v, noise_im_v, creak_re_v, creak_im_v) =
            build_noise_banks(cfg.noise_frames, &w_sqrt_v);

        Ok(Self {
            stem_weight: Parameter::new(init::kaiming_uniform(
                dev,
                [cfg.dim, in_dim, 5],
                5.0_f32.sqrt(),
            )?),
            stem_bias: Parameter::new(init::zeros(dev, [cfg.dim])?),
            stem_norm: ChannelNorm1d::new(dev, cfg.dim)?,
            voc_film_0: Linear::new(dev, cfg.spk_dim, cfg.film_hidden, true)?,
            voc_film_2: Linear::new(dev, cfg.film_hidden, blocks.len() * 2 * cfg.dim, true)?,
            out_norm: ChannelNorm1d::new(dev, cfg.dim)?,
            head0: Linear::new(dev, cfg.dim, cfg.head_mid, true)?,
            head2: Linear::new(dev, cfg.head_mid, 3 * N_BINS, true)?,
            tilt_head: Linear::new(dev, cfg.dim, 1, true)?,
            creak_head: Linear::new(dev, cfg.head_mid, 1, true)?,
            min_phase_scale: Parameter::new(Tensor::from_slice_f32(dev, &[0.5], [1])?),
            w_sqrt: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &w_sqrt_v, [WIN_OUT])?,
                false,
            ),
            win_n: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &win_n_v, [WIN_OUT])?,
                false,
            ),
            phi_fused: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &phi_fused_v, [N_MCEP, 2 * N_BINS])?,
                false,
            ),
            bap_mat: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &bap_mat_v, [N_BAP, N_BINS])?,
                false,
            ),
            noise_re: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &noise_re_v, [cfg.noise_frames, N_BINS])?,
                false,
            ),
            noise_im: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &noise_im_v, [cfg.noise_frames, N_BINS])?,
                false,
            ),
            creak_re: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &creak_re_v, [cfg.noise_frames, N_BINS])?,
                false,
            ),
            creak_im: Parameter::with_requires_grad(
                Tensor::from_slice_f32(dev, &creak_im_v, [cfg.noise_frames, N_BINS])?,
                false,
            ),
            blocks,
            cfg,
        })
    }

    /// Collects all 59 upstream-matching state tensors under `prefix` (typically `"voc"`).
    pub fn state_tensors(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(
            join_prefix(prefix, "min_phase_scale"),
            self.min_phase_scale.clone(),
        );
        out.insert(join_prefix(prefix, "w_sqrt"), self.w_sqrt.clone());
        out.insert(join_prefix(prefix, "win_n"), self.win_n.clone());
        out.insert(join_prefix(prefix, "phi_fused"), self.phi_fused.clone());
        out.insert(join_prefix(prefix, "bap_mat"), self.bap_mat.clone());
        out.insert(join_prefix(prefix, "noise_re"), self.noise_re.clone());
        out.insert(join_prefix(prefix, "noise_im"), self.noise_im.clone());
        out.insert(join_prefix(prefix, "creak_re"), self.creak_re.clone());
        out.insert(join_prefix(prefix, "creak_im"), self.creak_im.clone());
        out.insert(
            join_prefix(prefix, "stem.0.weight"),
            self.stem_weight.clone(),
        );
        out.insert(join_prefix(prefix, "stem.0.bias"), self.stem_bias.clone());
        self.stem_norm
            .named_parameters(&join_prefix(prefix, "stem.1"), out);
        for (bi, blk) in self.blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("blocks.{bi}")), out);
        }
        self.voc_film_0
            .named_parameters(&join_prefix(prefix, "voc_film.0"), out);
        self.voc_film_2
            .named_parameters(&join_prefix(prefix, "voc_film.2"), out);
        self.out_norm
            .named_parameters(&join_prefix(prefix, "out_norm"), out);
        self.head0
            .named_parameters(&join_prefix(prefix, "head0"), out);
        self.head2
            .named_parameters(&join_prefix(prefix, "head2"), out);
        self.tilt_head
            .named_parameters(&join_prefix(prefix, "tilt_head"), out);
        self.creak_head
            .named_parameters(&join_prefix(prefix, "creak_head"), out);
    }

    /// Loads all 59 vocoder tensors from `SafeTensors` under `prefix` (e.g. `"voc"`).
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] on missing keys or shape mismatches.
    pub fn load_safetensors(
        &self,
        dev: &Device<B>,
        st: &safetensors::SafeTensors<'_>,
        prefix: &str,
    ) -> Result<()> {
        let mut map = BTreeMap::new();
        self.state_tensors(prefix, &mut map);
        for (name, param) in &map {
            let view = st
                .tensor(name)
                .map_err(|_| AudioTrainError::InvalidArg(format!("missing tensor `{name}`")))?;
            let (_st_shape, data) = read_f32_tensor(st, name)?;
            let target_dims = param.shape().dims().to_vec();
            let src_dims = view.shape();
            let scalar_ok = src_dims.is_empty() && target_dims == [1] && data.len() == 1;
            if !scalar_ok && src_dims != target_dims.as_slice() {
                return Err(AudioTrainError::InvalidArg(format!(
                    "tensor `{name}` shape mismatch: checkpoint {src_dims:?} != model \
                     {target_dims:?}"
                )));
            }
            param.set_data(Tensor::from_slice_f32(dev, &data, target_dims)?);
        }
        Ok(())
    }

    /// Synthesizes 24 kHz mono audio `[B, T * 300]` from 80 Hz acoustic features.
    ///
    /// When `detach_lf0` is `true`, blocks spectral/GAN gradients from flowing into `log_f0_80`
    /// while preserving full gradients into `v_80`, `mcep_80`, `bap_80`, `lat_80`, `energy_80`,
    /// `dec_spk`, and all vocoder weights (critical for tonal languages during Stage 3 joint
    /// training).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(
        &self,
        log_f0_80: &Variable<B>,
        v_80: &Variable<B>,
        mcep_80: &Variable<B>,
        bap_80: &Variable<B>,
        lat_80: &Variable<B>,
        energy_80: &Variable<B>,
        dec_spk: &Variable<B>,
        detach_lf0: bool,
    ) -> Result<Variable<B>> {
        let bsz = log_f0_80.dims()[0];
        let t_syn = log_f0_80.dims()[1];
        let dev = log_f0_80.device();
        let lf0_in = if detach_lf0 {
            Variable::constant(log_f0_80.data().clone())
        } else {
            log_f0_80.clone()
        };

        let v_c = v_80.clamp(0.0, 1.0)?;
        let feat_t = Variable::cat(
            &[
                &lf0_in.sub_scalar(5.2)?.mul_scalar(2.5)?.unsqueeze(-1)?,
                &v_c.unsqueeze(-1)?,
                &mcep_80.mul_scalar(0.25)?,
                bap_80,
                lat_80,
                &energy_80.unsqueeze(-1)?,
            ],
            -1,
        )?; // [B, T, 88]

        // Unfolded GPU GEMM for stem Conv1d(88 -> 120, k=5) with (pad_left=3, pad_right=1).
        let feat_pad = feat_t.pad(
            &[
                (0, 0),
                (self.cfg.stem_pad_left(), self.cfg.lookahead),
                (0, 0),
            ],
            0.0,
        )?;
        let taps: Vec<Variable<B>> = (0..5)
            .map(|j| Ok(feat_pad.narrow(1, j, t_syn)?))
            .collect::<Result<_>>()?;
        let tap_refs: Vec<&Variable<B>> = taps.iter().collect();
        let s_unfold = Variable::cat(&tap_refs, -1)?; // [B, T, 5*88]
        let w_stem = self
            .stem_weight
            .var()
            .permute(&[0, 2, 1])?
            .contiguous()?
            .reshape([self.cfg.dim, 5 * self.cfg.in_dim()])?;
        let mut h = self.stem_norm.forward(
            &s_unfold
                .linear(&w_stem, Some(&self.stem_bias.var()))?
                .transpose(1, 2)?,
        )?;

        let film = self
            .voc_film_2
            .forward(&self.voc_film_0.forward(dec_spk)?.silu()?)?
            .reshape([bsz, self.blocks.len(), 2, self.cfg.dim])?;
        for (bi, blk) in self.blocks.iter().enumerate() {
            let sc = film
                .narrow(1, bi, 1)?
                .narrow(2, 0, 1)?
                .reshape([bsz, self.cfg.dim, 1])?;
            let sh = film
                .narrow(1, bi, 1)?
                .narrow(2, 1, 1)?
                .reshape([bsz, self.cfg.dim, 1])?;
            h = blk.forward(&h, &sc, &sh)?;
        }

        let h_norm_t = self.out_norm.forward(&h)?.transpose(1, 2)?;
        let raw_r = self.tilt_head.forward(&h_norm_t)?;
        let h48 = self.head0.forward(&h_norm_t)?.gelu()?;

        let two_pi = 2.0_f32 * std::f32::consts::PI;
        let f0_s = lf0_in.clamp(3.85, 6.2)?.exp()?;
        let dphi_raw = f0_s.mul_scalar((two_pi / FS as f32) * HOP_80HZ as f32)?;
        let dphi_wrap =
            Variable::constant(dphi_raw.data().div_scalar(two_pi)?.floor()?).mul_scalar(two_pi)?;
        let dphi = dphi_raw.sub(&dphi_wrap)?;
        let p_end = dphi.cumsum(1)?;
        let z_b1 = Variable::constant(Tensor::zeros(dev, [bsz, 1], DType::F32)?);
        let p_start_raw = if t_syn > 1 {
            Variable::cat(&[&z_b1, &p_end.narrow(1, 0, t_syn - 1)?], 1)?
        } else {
            z_b1
        };
        let p_start_wrap = Variable::constant(p_start_raw.data().div_scalar(two_pi)?.floor()?)
            .mul_scalar(two_pi)?;
        let p_start = p_start_raw.sub(&p_start_wrap)?;

        let idx_vec: Vec<i32> = (0..t_syn)
            .map(|t| ((t * 7) % self.cfg.noise_frames) as i32)
            .collect();
        let idx_t = Tensor::from_slice_i32(dev, &idx_vec, [t_syn])?;

        let y_frames =
            self.synth_frames(&f0_s, &p_start, &raw_r, &h48, &v_c, mcep_80, bap_80, &idx_t)?;

        let z_tail = Variable::constant(Tensor::zeros(dev, [bsz, 1, OLA_TAIL], DType::F32)?);
        let prev_tails = if t_syn > 1 {
            Variable::cat(
                &[
                    &z_tail,
                    &y_frames
                        .narrow(1, 0, t_syn - 1)?
                        .narrow(2, HOP_80HZ, OLA_TAIL)?,
                ],
                1,
            )?
        } else {
            z_tail
        };
        let head = y_frames.narrow(2, 0, OLA_TAIL)?.add(&prev_tails)?;
        let body = y_frames.narrow(2, OLA_TAIL, HOP_80HZ - OLA_TAIL)?;
        let out = Variable::cat(&[&head, &body], 2)?.reshape([bsz, t_syn * HOP_80HZ])?;
        Ok(out.clamp(-0.99, 0.99)?)
    }

    fn synth_frames(
        &self,
        f0_s: &Variable<B>,
        p_start: &Variable<B>,
        raw_r: &Variable<B>,
        h48: &Variable<B>,
        v_c: &Variable<B>,
        mcep_80: &Variable<B>,
        bap_80: &Variable<B>,
        idx_t: &Tensor<B>,
    ) -> Result<Variable<B>> {
        let two_pi = 2.0_f32 * std::f32::consts::PI;
        let win_n = self.win_n.var().reshape([1, 1, WIN_OUT])?;
        let w_sqrt = self.w_sqrt.var().reshape([1, 1, WIN_OUT])?;

        let omega = f0_s.mul_scalar(two_pi / FS as f32)?.unsqueeze(-1)?;
        let theta = p_start.unsqueeze(-1)?.add(&omega.mul(&win_n)?)?;
        let k_nyq_t = f0_s
            .data()
            .recip()?
            .mul_scalar(0.45 * FS as f32)?
            .floor()?
            .clamp(1.0, f32::MAX)?
            .unsqueeze(-1)?;
        let k_nyq = Variable::constant(k_nyq_t);

        let r = raw_r.add_scalar(1.5)?.sigmoid()?.affine(0.435, 0.55)?;
        let r2 = r.square()?;
        let rk = r.pow(&k_nyq)?;
        let cos_t = theta.cos()?;
        let k_plus_1 = k_nyq.add_scalar(1.0)?;
        let num = r
            .mul(&cos_t)?
            .sub(&r2)?
            .sub(&rk.mul(&r)?.mul(&k_plus_1.mul(&theta)?.cos()?)?)?
            .add(&rk.mul(&r2)?.mul(&k_nyq.mul(&theta)?.cos()?)?)?;
        let denom = r2.add_scalar(1.0)?.sub(&r.mul(&cos_t)?.mul_scalar(2.0)?)?;
        let one_m_rk2 = rk.square()?.neg()?.add_scalar(1.0)?;
        let one_m_r2 = r2.neg()?.add_scalar(1.0)?;
        let rms = r2
            .mul_scalar(0.5)?
            .mul(&one_m_rk2)?
            .div(&one_m_r2)?
            .add_scalar(1e-8)?
            .sqrt()?;
        let v_scaled = v_c.unsqueeze(-1)?.div(&rms)?;
        let h_frames = num.div(&denom)?.mul(&v_scaled)?.mul(&w_sqrt)?;

        let xh = h_frames.rfft()?; // [B, T, 257, 2]
        let mut xh_re = xh.narrow(-1, 0, 1)?.squeeze(Some(-1))?;
        let mut xh_im = xh.narrow(-1, 1, 1)?.squeeze(Some(-1))?;

        let xn_re = self.noise_re.var().index_select(0, idx_t)?.unsqueeze(0)?;
        let xn_im = self.noise_im.var().index_select(0, idx_t)?.unsqueeze(0)?;
        let creak_re = self.creak_re.var().index_select(0, idx_t)?.unsqueeze(0)?;
        let creak_im = self.creak_im.var().index_select(0, idx_t)?.unsqueeze(0)?;
        let creak_g = self
            .creak_head
            .forward(h48)?
            .sigmoid()?
            .mul_scalar(0.15)?
            .mul(&v_c.unsqueeze(-1)?)?;
        xh_re = xh_re.add(&creak_g.mul(&creak_re)?)?;
        xh_im = xh_im.add(&creak_g.mul(&creak_im)?)?;

        let raw = self.head2.forward(h48)?;
        let g_re_d = raw.narrow(2, 0, N_BINS)?;
        let g_im_d = raw.narrow(2, N_BINS, N_BINS)?;
        let log_n_d = raw.narrow(2, 2 * N_BINS, N_BINS)?;

        let mcep_proj = mcep_80.matmul(&self.phi_fused.var())?;
        let log_env = mcep_proj.narrow(2, 0, N_BINS)?.clamp(-12.0, 6.0)?;
        let phi_min = mcep_proj
            .narrow(2, N_BINS, N_BINS)?
            .mul(&self.min_phase_scale.var())?;
        let gate = mcep_80
            .narrow(2, 0, 1)?
            .sub_scalar(self.cfg.silence_gate_thresh)?
            .mul_scalar(self.cfg.silence_gate_slope)?
            .sigmoid()?;
        let env_mag = log_env.exp()?.mul(&gate)?;

        let g_re0 = env_mag.mul(&g_re_d.add_scalar(1.0)?)?;
        let g_im0 = env_mag.mul(&g_im_d)?;
        let cp = phi_min.cos()?;
        let sp = phi_min.sin()?;
        let g_re = g_re0.mul(&cp)?.sub(&g_im0.mul(&sp)?)?;
        let g_im = g_re0.mul(&sp)?.add(&g_im0.mul(&cp)?)?;

        let aper = bap_80.matmul(&self.bap_mat.var())?.clamp(0.03, 1.0)?;
        let aper_mix = v_c
            .unsqueeze(-1)?
            .mul(&aper.neg()?.add_scalar(1.0)?)?
            .neg()?
            .add_scalar(1.0)?;
        let n_mag = env_mag
            .mul(&aper_mix)?
            .mul(&log_n_d.clamp(-4.0, 3.0)?.exp()?)?;

        let y_re = xh_re
            .mul(&g_re)?
            .sub(&xh_im.mul(&g_im)?)?
            .add(&xn_re.mul(&n_mag)?)?;
        let y_im = xh_re
            .mul(&g_im)?
            .add(&xh_im.mul(&g_re)?)?
            .add(&xn_im.mul(&n_mag)?)?;

        let y_c = Variable::stack(&[&y_re, &y_im], -1)?;
        Ok(y_c.irfft(Some(WIN_OUT))?.mul(&w_sqrt)?)
    }
}

impl<B: PrimBackend> Module<B> for ChotuV03Vocoder<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.state_tensors(prefix, out);
    }
}

fn build_noise_banks(n_frames: usize, w_sqrt: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(12345);
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(WIN_OUT);
    let c2r = planner.plan_fft_inverse(WIN_OUT);
    let mut noise_re = vec![0.0_f32; n_frames * N_BINS];
    let mut noise_im = vec![0.0_f32; n_frames * N_BINS];
    let mut creak_re = vec![0.0_f32; n_frames * N_BINS];
    let mut creak_im = vec![0.0_f32; n_frames * N_BINS];

    let mut randn = || -> f32 {
        let u1: f32 = rng.random_range(1e-7_f32..1.0_f32);
        let u2: f32 = rng.random_range(0.0_f32..1.0_f32);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    };
    let cut_bin = (3000.0 * WIN_OUT as f32 / FS as f32) as usize;

    for fi in 0..n_frames {
        let mut buf: Vec<f32> = (0..WIN_OUT).map(|i| randn() * w_sqrt[i]).collect();
        let mut spec = r2c.make_output_vec();
        let _ = r2c.process(&mut buf, &mut spec);
        for k in 0..N_BINS {
            noise_re[fi * N_BINS + k] = spec[k].re;
            noise_im[fi * N_BINS + k] = spec[k].im;
        }

        let mut cbuf: Vec<f32> = (0..WIN_OUT).map(|_| randn()).collect();
        let mut cspec = r2c.make_output_vec();
        let _ = r2c.process(&mut cbuf, &mut cspec);
        for c in &mut cspec[(cut_bin + 1).min(N_BINS)..] {
            c.re = 0.0;
            c.im = 0.0;
        }
        let mut ctime = vec![0.0_f32; WIN_OUT];
        let _ = c2r.process(&mut cspec, &mut ctime);
        let rms = (ctime.iter().map(|&v| v * v).sum::<f32>() / WIN_OUT as f32)
            .sqrt()
            .max(1e-6);
        for i in 0..WIN_OUT {
            ctime[i] = (ctime[i] / rms) * w_sqrt[i];
        }
        let mut cspec2 = r2c.make_output_vec();
        let _ = r2c.process(&mut ctime, &mut cspec2);
        for k in 0..N_BINS {
            creak_re[fi * N_BINS + k] = cspec2[k].re;
            creak_im[fi * N_BINS + k] = cspec2[k].im;
        }
    }
    (noise_re, noise_im, creak_re, creak_im)
}

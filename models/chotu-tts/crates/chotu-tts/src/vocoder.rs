//! Chotu-TTS v0.3 / Pro native 80 Hz DSP neural vocoder (`ChotuV03Vocoder`).
//!
//! 100% GPU-resident `tensa-autograd` implementation (zero CPU `im2col`, zero CPU FFT):
//! - Causal stem Conv1d (`k=5`) lowered to 5 vectorized GPU `Linear` taps
//! - Dilated causal depthwise ConvNeXt blocks (`k=7`, arbitrary dilations `[1,2,4,8,1,2]`)
//!   lowered to 7 vectorized GPU shifted-slice multiply-adds
//! - Glottal harmonic source + 512-pt RFFT/iRFFT via cuBLASLt/Metal GEMM DFT matrices
//! - 3-op vectorized GPU Overlap-Add exploiting `OLA_TAIL (212) < HOP_80HZ (300)`
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, f64::consts::PI};

use rand::{SeedableRng, rngs::StdRng};
use tensa_autograd::Variable;
use tensa_nn::{LayerNorm, Linear, Module, Parameter, init, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    config::{FS, HOP_80HZ, N_BINS, OLA_TAIL, VocoderConfig, WIN_OUT},
    error::Result,
};

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn make_mel_basis(n_bins: usize, n_mcep: usize, fs: usize) -> Vec<f64> {
    let max_mel = hz_to_mel(fs as f64 * 0.5);
    let mut out = vec![0.0_f64; n_mcep * n_bins];
    for k in 0..n_bins {
        let freq = (fs as f64 * 0.5) * (k as f64) / ((n_bins - 1) as f64);
        let u = hz_to_mel(freq) / max_mel;
        for m in 0..n_mcep {
            out[m * n_bins + k] = (PI * (m as f64) * u).cos();
        }
    }
    out
}

/// Computes `phi_fused: [n_mcep, 2 * n_bins]` = `[phi_syn | phi_min]`.
fn make_phi_fused(n_bins: usize, n_mcep: usize, fs: usize) -> Vec<f32> {
    let phi_syn = make_mel_basis(n_bins, n_mcep, fs);
    let n_fft = (n_bins - 1) * 2;
    let inv_n = 1.0 / (n_fft as f64);
    // phi_min_mat[k, l] = -Im(rfft(irfft(e_k) * causal_win))[l]
    // For impulse e_k at freq k: irfft(e_k)[n] = c_k * cos(2*pi*k*n/N) / N
    // where c_k = 1 for k=0 or N/2, else 2.
    // causal_win[0]=1, causal_win[1..N/2]=2, causal_win[N/2]=1, causal_win[N/2+1..]=0.
    // -Im(rfft(x))[l] = sum_{n=0}^{N-1} x[n] * sin(2*pi*l*n/N).
    let mut phi_min_mat = vec![0.0_f64; n_bins * n_bins];
    let mut sin_tbl = vec![0.0_f64; n_bins * (n_fft / 2 + 1)];
    let mut cos_tbl = vec![0.0_f64; n_bins * (n_fft / 2 + 1)];
    for k in 0..n_bins {
        for n in 0..=(n_fft / 2) {
            let ang = 2.0 * PI * (k as f64) * (n as f64) * inv_n;
            cos_tbl[k * (n_fft / 2 + 1) + n] = ang.cos();
            sin_tbl[k * (n_fft / 2 + 1) + n] = ang.sin();
        }
    }
    for k in 0..n_bins {
        let ck = if k == 0 || k == n_fft / 2 { 1.0 } else { 2.0 };
        for l in 0..n_bins {
            let mut sum = 0.0_f64;
            // n=0 and n=N/2 have sin(2*pi*l*n/N) == 0, so only 1..N/2 contribute (causal_win=2).
            for n in 1..(n_fft / 2) {
                let ceps = ck * inv_n * cos_tbl[k * (n_fft / 2 + 1) + n];
                sum += (2.0 * ceps) * sin_tbl[l * (n_fft / 2 + 1) + n];
            }
            phi_min_mat[k * n_bins + l] = sum;
        }
    }

    let mut fused = vec![0.0_f32; n_mcep * (2 * n_bins)];
    for m in 0..n_mcep {
        for l in 0..n_bins {
            fused[m * (2 * n_bins) + l] = phi_syn[m * n_bins + l] as f32;
            let mut s = 0.0_f64;
            for k in 0..n_bins {
                s += phi_syn[m * n_bins + k] * phi_min_mat[k * n_bins + l];
            }
            fused[m * (2 * n_bins) + n_bins + l] = s as f32;
        }
    }
    fused
}

fn make_bap_matrix(n_bins: usize, n_bap: usize, fs: usize) -> Vec<f32> {
    let edges = [0.0_f64, 1000.0, 2000.0, 4000.0, 8000.0, fs as f64 * 0.5];
    let centers: Vec<f64> = (0..n_bap)
        .map(|i| 0.5 * (edges[i] + edges[i + 1]))
        .collect();
    let mut mat = vec![0.0_f64; n_bap * n_bins];
    for k in 0..n_bins {
        let f = (fs as f64 * 0.5) * (k as f64) / ((n_bins - 1) as f64);
        let mut col_sum = 0.0_f64;
        for i in 0..n_bap {
            let left = if i > 0 { centers[i - 1] } else { -1.0 };
            let mid = centers[i];
            let right = if i + 1 < n_bap {
                centers[i + 1]
            } else {
                fs as f64
            };
            let up = if i == 0 {
                1.0
            } else {
                ((f - left) / (mid - left).max(1e-8)).clamp(0.0, 1.0)
            };
            let dn = if i + 1 == n_bap {
                1.0
            } else {
                ((right - f) / (right - mid).max(1e-8)).clamp(0.0, 1.0)
            };
            let v = up.min(dn);
            mat[i * n_bins + k] = v;
            col_sum += v;
        }
        let denom = col_sum.max(1e-8);
        for i in 0..n_bap {
            mat[i * n_bins + k] /= denom;
        }
    }
    mat.into_iter().map(|v| v as f32).collect()
}

fn make_dft_tables(n_fft: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_bins = n_fft / 2 + 1;
    let mut dft_re = vec![0.0_f32; n_fft * n_bins];
    let mut dft_im = vec![0.0_f32; n_fft * n_bins];
    let mut idft_re = vec![0.0_f32; n_bins * n_fft];
    let mut idft_im = vec![0.0_f32; n_bins * n_fft];
    let inv_n = 1.0 / (n_fft as f64);

    for n in 0..n_fft {
        for k in 0..n_bins {
            let ang = 2.0 * PI * (n as f64) * (k as f64) * inv_n;
            dft_re[n * n_bins + k] = ang.cos() as f32;
            dft_im[n * n_bins + k] = (-ang.sin()) as f32;
            let mult = if k == 0 || k == n_fft / 2 {
                inv_n
            } else {
                2.0 * inv_n
            };
            // irfft(y_re + i y_im)[n] = sum_k mult * (y_re * cos(ang) - y_im * sin(ang))
            idft_re[k * n_fft + n] = (mult * ang.cos()) as f32;
            idft_im[k * n_fft + n] = (mult * ang.sin()) as f32;
        }
    }
    (dft_re, dft_im, idft_re, idft_im)
}

fn sample_standard_normal(rng: &mut StdRng) -> f64 {
    use rand::Rng;
    let u1: f64 = rng.random_range(1e-12_f64..1.0_f64);
    let u2: f64 = rng.random_range(0.0_f64..1.0_f64);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn make_noise_and_creak_tables(
    n_frames: usize,
    w_sqrt: &[f32],
    dft_re: &[f32],
    dft_im: &[f32],
    idft_re: &[f32],
    idft_im: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = StdRng::seed_from_u64(12345);
    let mut noise_re = vec![0.0_f32; n_frames * N_BINS];
    let mut noise_im = vec![0.0_f32; n_frames * N_BINS];
    let mut creak_re = vec![0.0_f32; n_frames * N_BINS];
    let mut creak_im = vec![0.0_f32; n_frames * N_BINS];

    let rfft_1 = |x: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut re = vec![0.0_f32; N_BINS];
        let mut im = vec![0.0_f32; N_BINS];
        for k in 0..N_BINS {
            let mut sr = 0.0_f32;
            let mut si = 0.0_f32;
            for n in 0..WIN_OUT {
                sr += x[n] * dft_re[n * N_BINS + k];
                si += x[n] * dft_im[n * N_BINS + k];
            }
            re[k] = sr;
            im[k] = si;
        }
        (re, im)
    };

    for fi in 0..n_frames {
        let mut frame = vec![0.0_f32; WIN_OUT];
        for n in 0..WIN_OUT {
            frame[n] = (sample_standard_normal(&mut rng) as f32) * w_sqrt[n];
        }
        let (re, im) = rfft_1(&frame);
        noise_re[fi * N_BINS..(fi + 1) * N_BINS].copy_from_slice(&re);
        noise_im[fi * N_BINS..(fi + 1) * N_BINS].copy_from_slice(&im);
    }

    let cutoff_bin = (3000.0 * WIN_OUT as f64 / FS as f64) as usize;
    for fi in 0..n_frames {
        let raw: Vec<f32> = (0..WIN_OUT)
            .map(|_| sample_standard_normal(&mut rng) as f32)
            .collect();
        let (mut re, mut im) = rfft_1(&raw);
        for k in (cutoff_bin + 1)..N_BINS {
            re[k] = 0.0;
            im[k] = 0.0;
        }
        let mut cr = vec![0.0_f32; WIN_OUT];
        let mut sq = 0.0_f32;
        for n in 0..WIN_OUT {
            let mut v = 0.0_f32;
            for k in 0..N_BINS {
                v += re[k] * idft_re[k * WIN_OUT + n] - im[k] * idft_im[k * WIN_OUT + n];
            }
            cr[n] = v;
            sq += v * v;
        }
        let rms = (sq / WIN_OUT as f32).sqrt().max(1e-6);
        for n in 0..WIN_OUT {
            cr[n] = (cr[n] / rms) * w_sqrt[n];
        }
        let (cre, cim) = rfft_1(&cr);
        creak_re[fi * N_BINS..(fi + 1) * N_BINS].copy_from_slice(&cre);
        creak_im[fi * N_BINS..(fi + 1) * N_BINS].copy_from_slice(&cim);
    }
    (noise_re, noise_im, creak_re, creak_im)
}

/// Causal dilated ConvNeXt 1D block with speaker FiLM operating natively in channel-last `[B, T, C]`.
#[derive(Debug, Clone)]
pub struct CausalConvNeXtBlockFilm<B: PrimBackend> {
    /// Channel dimension.
    pub dim: usize,
    /// Kernel size (7).
    pub kernel_size: usize,
    /// Dilation factor.
    pub dilation: usize,
    /// Left padding.
    pub pad_left: usize,
    /// Right padding (`0` for causal `"dirichlet"`, `pad_left` for symmetric `"vocos"`).
    pub pad_right: usize,
    /// Depthwise weights `[kernel_size, dim]`.
    pub dw_weight: Parameter<B>,
    /// Depthwise bias `[dim]`.
    pub dw_bias: Parameter<B>,
    /// Channel LayerNorm (`[B, T, C]` over trailing axis `C`, mathematically identical to `ChannelNorm1d`).
    pub norm: LayerNorm<B>,
    /// Pointwise FFN layer 1 (`dim -> mid_dim`).
    pub pw1: Linear<B>,
    /// Pointwise FFN layer 2 (`mid_dim -> dim`).
    pub pw2: Linear<B>,
}

impl<B: PrimBackend> CausalConvNeXtBlockFilm<B> {
    /// Creates a [`CausalConvNeXtBlockFilm`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        dim: usize,
        mid_dim: usize,
        kernel_size: usize,
        dilation: usize,
        symmetric: bool,
    ) -> Result<Self> {
        let bound = (1.0 / kernel_size as f32).sqrt();
        let total_pad = (kernel_size - 1) * dilation;
        let (pad_left, pad_right) = if symmetric {
            (total_pad / 2, total_pad - total_pad / 2)
        } else {
            (total_pad, 0)
        };
        Ok(Self {
            dim,
            kernel_size,
            dilation,
            pad_left,
            pad_right,
            dw_weight: Parameter::new(Tensor::rand_range(dev, [kernel_size, dim], -bound, bound)?),
            dw_bias: Parameter::new(init::zeros(dev, [dim])?),
            norm: LayerNorm::new(dev, dim, 1e-5)?,
            pw1: Linear::new(dev, dim, mid_dim, true)?,
            pw2: Linear::new(dev, mid_dim, dim, true)?,
        })
    }

    /// Forward pass `x: [B, T, C]`, `scale/shift: [B, 1, C]`.
    ///
    /// # Errors
    /// Propagates tensor/autograd errors.
    pub fn forward(
        &self,
        x: &Variable<B>,
        scale: &Variable<B>,
        shift: &Variable<B>,
    ) -> Result<Variable<B>> {
        let t_len = x.dims()[1];
        let x_pad = x.pad(&[(0, 0), (self.pad_left, self.pad_right), (0, 0)], 0.0)?;
        let dw_w = self.dw_weight.var();
        let mut acc: Option<Variable<B>> = None;
        for j in 0..self.kernel_size {
            let slice = x_pad.narrow(1, j * self.dilation, t_len)?;
            let wj = dw_w.narrow(0, j, 1)?.reshape([1, 1, self.dim])?;
            let term = slice.mul(&wj)?;
            acc = Some(match acc {
                Some(a) => a.add(&term)?,
                None => term,
            });
        }
        let h = acc
            .unwrap_or_else(|| x.clone())
            .add(&self.dw_bias.var().reshape([1, 1, self.dim])?)?;
        let h = self.norm.forward(&h)?.mul(&scale.add_scalar(1.0)?)?.add(shift)?;
        let h = self.pw2.forward(&self.pw1.forward(&h)?.silu()?)?;
        Ok(x.add(&h)?)
    }
}

impl<B: PrimBackend> Module<B> for CausalConvNeXtBlockFilm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "dw.weight"), self.dw_weight.clone());
        out.insert(join_prefix(prefix, "dw.bias"), self.dw_bias.clone());
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.pw1.named_parameters(&join_prefix(prefix, "pw1"), out);
        self.pw2.named_parameters(&join_prefix(prefix, "pw2"), out);
    }
}

/// Native 80 Hz DSP neural vocoder (`ChotuV03Vocoder`).
#[derive(Debug)]
pub struct ChotuV03Vocoder<B: PrimBackend> {
    /// Vocoder configuration.
    pub cfg: VocoderConfig,
    /// Stem causal Conv1d (`k=5`) stored as 5 `[dim, in_dim]` weight taps.
    pub stem_taps: Vec<Parameter<B>>,
    /// Stem Conv1d bias `[dim]`.
    pub stem_bias: Parameter<B>,
    /// Stem channel norm.
    pub stem_norm: LayerNorm<B>,
    /// Dilated ConvNeXt backbone blocks.
    pub blocks: Vec<CausalConvNeXtBlockFilm<B>>,
    /// Speaker FiLM MLP layer 0 (`spk_dim -> film_hidden`).
    pub voc_film_0: Linear<B>,
    /// Speaker FiLM MLP layer 2 (`film_hidden -> n_blocks * 2 * dim`).
    pub voc_film_2: Linear<B>,
    /// Output channel norm.
    pub out_norm: LayerNorm<B>,
    /// Pre-head projection (`dim -> head_mid`).
    pub head0: Linear<B>,
    /// Complex spectral filter & noise head (`head_mid -> 3 * 257` for `"dirichlet"`, or
    /// `head_mid -> 2 * 513` log-mag residual + phase for `"vocos"`).
    pub head2: Linear<B>,
    /// Cumulative F0 harmonic phase projection (`8 -> dim`, used in `"vocos"`).
    pub phase_proj: Linear<B>,
    /// Glottal spectral tilt head (`dim -> 1`, used in `"dirichlet"`).
    pub tilt_head: Linear<B>,
    /// Creak excitation gain head (`head_mid -> 1`, used in `"dirichlet"`).
    pub creak_head: Linear<B>,
    /// Learnable minimum-phase scale scalar `[1]`.
    pub min_phase_scale: Parameter<B>,
    // Precomputed constant DSP buffers on device
    w_sqrt: Tensor<B>,
    win_n: Tensor<B>,
    phi_fused: Tensor<B>,
    bap_mat: Tensor<B>,
    dft_re: Tensor<B>,
    dft_im: Tensor<B>,
    idft_re: Tensor<B>,
    idft_im: Tensor<B>,
    noise_re: Tensor<B>,
    noise_im: Tensor<B>,
    creak_re: Tensor<B>,
    creak_im: Tensor<B>,
    // 1024-pt Vocos iSTFT buffers (`n_fft=1024, hop=300, n_bins=513`)
    phi_1024: Tensor<B>,
    idft1024_re: Tensor<B>,
    idft1024_im: Tensor<B>,
    hann_1024: Tensor<B>,
    cola1024_inv: Tensor<B>,
}

impl<B: PrimBackend> ChotuV03Vocoder<B> {
    /// Constructs a new [`ChotuV03Vocoder`] from `cfg`.
    ///
    /// # Errors
    /// Propagates validation or device allocation errors.
    pub fn new(dev: &Device<B>, cfg: VocoderConfig) -> Result<Self> {
        cfg.validate()?;
        let in_dim = cfg.in_dim();
        let stem_bound = (1.0 / (in_dim * 5) as f32).sqrt();
        let mut stem_taps = Vec::with_capacity(5);
        for _ in 0..5 {
            stem_taps.push(Parameter::new(Tensor::rand_range(
                dev,
                [cfg.dim, in_dim],
                -stem_bound,
                stem_bound,
            )?));
        }
        let stem_bias = Parameter::new(init::zeros(dev, [cfg.dim])?);
        let symmetric = cfg.head_type == "vocos";
        let mut blocks = Vec::with_capacity(cfg.dilations.len());
        for &d in &cfg.dilations {
            blocks.push(CausalConvNeXtBlockFilm::new(
                dev,
                cfg.dim,
                cfg.mid_dim,
                7,
                d,
                symmetric,
            )?);
        }

        // COLA sqrt-raised-cosine window matching vocoder.py
        let mut w = vec![1.0_f32; WIN_OUT];
        for i in 0..OLA_TAIL {
            let ramp =
                0.5 * (1.0 - (std::f32::consts::PI * (i as f32 + 0.5) / OLA_TAIL as f32).cos());
            w[i] = ramp;
            w[WIN_OUT - 1 - i] = ramp;
        }
        let w_sqrt_v: Vec<f32> = w.iter().map(|&v| v.sqrt()).collect();
        let win_n_v: Vec<f32> = (0..WIN_OUT).map(|i| i as f32).collect();
        let phi_fused_v = make_phi_fused(N_BINS, cfg.n_mcep, FS);
        let bap_mat_v = make_bap_matrix(N_BINS, cfg.n_bap, FS);
        let (dft_re_v, dft_im_v, idft_re_v, idft_im_v) = make_dft_tables(WIN_OUT);
        let (noise_re_v, noise_im_v, creak_re_v, creak_im_v) = make_noise_and_creak_tables(
            cfg.noise_frames,
            &w_sqrt_v,
            &dft_re_v,
            &dft_im_v,
            &idft_re_v,
            &idft_im_v,
        );

        let is_vocos = cfg.head_type == "vocos";
        let head2_out = if is_vocos { 2 * 513 } else { 3 * N_BINS };

        // 1024-pt Vocos iSTFT tables (`n_fft=1024, hop=300, PAD_LEFT=362`)
        let phi_1024_v: Vec<f32> = make_mel_basis(513, cfg.n_mcep, FS)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let (_, _, idft1024_re_v, idft1024_im_v) = make_dft_tables(1024);
        let hann_1024_v: Vec<f32> = (0..1024)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f64 / 1024.0).cos()) as f32)
            .collect();
        // Exact centered COLA denominator for hop=300, pad_left=362:
        // sum_{k} hann[r + 362 - 300*k]^2 over all valid indices in [0, 1024)
        let mut cola1024_inv_v = vec![0.0_f32; HOP_80HZ];
        for (r, slot) in cola1024_inv_v.iter_mut().enumerate() {
            let mut sum_sq = 0.0_f32;
            for shift in [-600_isize, -300, 0, 300, 600] {
                let pos = r as isize + 362 + shift;
                if (0..1024).contains(&pos) {
                    let wv = hann_1024_v[pos as usize];
                    sum_sq += wv * wv;
                }
            }
            *slot = 1.0 / sum_sq.max(1e-6);
        }

        Ok(Self {
            stem_taps,
            stem_bias,
            stem_norm: LayerNorm::new(dev, cfg.dim, 1e-5)?,
            voc_film_0: Linear::new(dev, cfg.spk_dim, cfg.film_hidden, true)?,
            voc_film_2: Linear::new(dev, cfg.film_hidden, blocks.len() * 2 * cfg.dim, true)?,
            blocks,
            out_norm: LayerNorm::new(dev, cfg.dim, 1e-5)?,
            head0: Linear::new(dev, cfg.dim, cfg.head_mid, true)?,
            head2: Linear::new(dev, cfg.head_mid, head2_out, true)?,
            phase_proj: Linear::new(dev, 8, cfg.dim, true)?,
            tilt_head: Linear::new(dev, cfg.dim, 1, true)?,
            creak_head: Linear::new(dev, cfg.head_mid, 1, true)?,
            min_phase_scale: Parameter::new(Tensor::from_slice_f32(dev, &[0.5], [1])?),
            w_sqrt: Tensor::from_slice_f32(dev, &w_sqrt_v, [1, 1, WIN_OUT])?,
            win_n: Tensor::from_slice_f32(dev, &win_n_v, [1, 1, WIN_OUT])?,
            phi_fused: Tensor::from_slice_f32(dev, &phi_fused_v, [cfg.n_mcep, 2 * N_BINS])?,
            bap_mat: Tensor::from_slice_f32(dev, &bap_mat_v, [cfg.n_bap, N_BINS])?,
            dft_re: Tensor::from_slice_f32(dev, &dft_re_v, [WIN_OUT, N_BINS])?,
            dft_im: Tensor::from_slice_f32(dev, &dft_im_v, [WIN_OUT, N_BINS])?,
            idft_re: Tensor::from_slice_f32(dev, &idft_re_v, [N_BINS, WIN_OUT])?,
            idft_im: Tensor::from_slice_f32(dev, &idft_im_v, [N_BINS, WIN_OUT])?,
            noise_re: Tensor::from_slice_f32(dev, &noise_re_v, [cfg.noise_frames, N_BINS])?,
            noise_im: Tensor::from_slice_f32(dev, &noise_im_v, [cfg.noise_frames, N_BINS])?,
            creak_re: Tensor::from_slice_f32(dev, &creak_re_v, [cfg.noise_frames, N_BINS])?,
            creak_im: Tensor::from_slice_f32(dev, &creak_im_v, [cfg.noise_frames, N_BINS])?,
            phi_1024: Tensor::from_slice_f32(dev, &phi_1024_v, [cfg.n_mcep, 513])?,
            idft1024_re: Tensor::from_slice_f32(dev, &idft1024_re_v, [513, 1024])?,
            idft1024_im: Tensor::from_slice_f32(dev, &idft1024_im_v, [513, 1024])?,
            hann_1024: Tensor::from_slice_f32(dev, &hann_1024_v, [1, 1, 1024])?,
            cola1024_inv: Tensor::from_slice_f32(dev, &cola1024_inv_v, [1, 1, HOP_80HZ])?,
            cfg,
        })
    }

    /// Synthesizes 24 kHz waveform `[B, T * 300]` from 80 Hz acoustic features.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        log_f0: &Variable<B>,
        voi: &Variable<B>,
        mcep: &Variable<B>,
        bap: &Variable<B>,
        latent: &Variable<B>,
        energy: &Variable<B>,
        dec_spk: &Variable<B>,
    ) -> Result<Variable<B>> {
        let dev = log_f0.device();
        let dims = log_f0.dims();
        let (bsz, t_syn) = (dims[0], dims[1]);

        let v_c = voi.clamp(0.0, 1.0)?;
        let lf0_feat = log_f0.sub_scalar(5.2)?.mul_scalar(2.5)?.unsqueeze(-1)?;
        let feat = Variable::cat(
            &[
                &lf0_feat,
                &v_c.unsqueeze(-1)?,
                &mcep.mul_scalar(0.25)?,
                bap,
                latent,
                &energy.unsqueeze(-1)?,
            ],
            -1,
        )?;

        // Causal Conv1d stem (k=5, pad=(4-la, la)) via 5 GPU GEMM taps
        let pad_left = 4 - self.cfg.lookahead;
        let feat_pad = feat.pad(&[(0, 0), (pad_left, self.cfg.lookahead), (0, 0)], 0.0)?;
        let bias_v = self.stem_bias.var();
        let mut h_acc: Option<Variable<B>> = None;
        for (j, tap) in self.stem_taps.iter().enumerate() {
            let slice = feat_pad.narrow(1, j, t_syn)?;
            let term = slice.linear(&tap.var(), if j == 0 { Some(&bias_v) } else { None })?;
            h_acc = Some(match h_acc {
                Some(a) => a.add(&term)?,
                None => term,
            });
        }
        let mut h = self.stem_norm.forward(&h_acc.unwrap_or(feat))?;

        if self.cfg.head_type == "vocos" {
            // Exact cumulative F0 harmonic phase clock [B, T, 8] (h = 1..4 sin/cos, gated by voicing)
            // breaks ConvNeXt translation invariance across sustained vowels without pulse-train buzz.
            let two_pi = 2.0_f32 * std::f32::consts::PI;
            let f0_s = log_f0.clamp(3.85, 6.2)?.exp()?; // [B, T]
            let dphi = f0_s.mul_scalar((two_pi / FS as f32) * HOP_80HZ as f32)?; // [B, T]
            let mut tril_v = vec![0.0_f32; t_syn * t_syn];
            for t in 1..t_syn {
                for i in 0..t {
                    tril_v[i * t_syn + t] = 1.0;
                }
            }
            let tril = Variable::constant(Tensor::from_slice_f32(dev, &tril_v, [t_syn, t_syn])?);
            let p1 = dphi.matmul(&tril)?.unsqueeze(-1)?; // [B, T, 1]
            let p2 = p1.mul_scalar(2.0)?;
            let p3 = p1.mul_scalar(3.0)?;
            let p4 = p1.mul_scalar(4.0)?;
            let phase_feats = Variable::cat(
                &[
                    &p1.sin()?,
                    &p1.cos()?,
                    &p2.sin()?,
                    &p2.cos()?,
                    &p3.sin()?,
                    &p3.cos()?,
                    &p4.sin()?,
                    &p4.cos()?,
                ],
                -1,
            )?
            .mul(&v_c.unsqueeze(-1)?)?;
            h = h.add(&self.phase_proj.forward(&phase_feats)?)?;
        }

        let film_h = self.voc_film_0.forward(dec_spk)?.silu()?;
        let film = self.voc_film_2.forward(&film_h)?.reshape([
            bsz,
            self.blocks.len(),
            2,
            self.cfg.dim,
        ])?;
        for (bi, blk) in self.blocks.iter().enumerate() {
            let sc = film
                .narrow(1, bi, 1)?
                .narrow(2, 0, 1)?
                .reshape([bsz, 1, self.cfg.dim])?;
            let sh = film
                .narrow(1, bi, 1)?
                .narrow(2, 1, 1)?
                .reshape([bsz, 1, self.cfg.dim])?;
            h = blk.forward(&h, &sc, &sh)?;
        }

        let h_norm = self.out_norm.forward(&h)?;
        let h48 = self.head0.forward(&h_norm)?.gelu()?;

        if self.cfg.head_type == "vocos" {
            // Zero-buzz Vocos-iSTFT-1024 synthesis head (n_fft=1024, hop=300, 23.4 Hz bin res).
            // Predicts log-magnitude residual on top of exact MCEP spectral envelope + free phase.
            let raw = self.head2.forward(&h48)?; // [B, T, 1026]
            let mag_delta = raw.narrow(-1, 0, 513)?;
            let phase_raw = raw.narrow(-1, 513, 513)?;

            let phi_1024 = Variable::constant(self.phi_1024.clone());
            let base_log_env = mcep.matmul(&phi_1024)?; // [B, T, 513]
            let gate = mcep
                .narrow(-1, 0, 1)?
                .sub_scalar(self.cfg.silence_gate_thresh)?
                .mul_scalar(self.cfg.silence_gate_slope)?
                .sigmoid()?;
            let mag = base_log_env
                .add_scalar(2.975)?
                .add(&mag_delta)?
                .clamp(-12.0, 6.0)?
                .exp()?
                .mul(&gate)?;
            let y_re = mag.mul(&phase_raw.cos()?)?;
            let y_im = mag.mul(&phase_raw.sin()?)?;

            let idft_re = Variable::constant(self.idft1024_re.clone());
            let idft_im = Variable::constant(self.idft1024_im.clone());
            let hann = Variable::constant(self.hann_1024.clone());
            let frames = y_re
                .matmul(&idft_re)?
                .sub(&y_im.matmul(&idft_im)?)?
                .mul(&hann)?; // [B, T, 1024]

            // Exact centered 5-frame Hann COLA overlap-add aligned with extract_80hz_features (PAD_LEFT=362)
            let yf_pad = frames.pad(&[(0, 0), (2, 2), (0, 0)], 0.0)?; // [B, T+4, 1024]
            let z176 = Variable::constant(init::zeros(dev, [bsz, t_syn, 176])?);
            let s_m2 = yf_pad.narrow(1, 0, t_syn)?.narrow(2, 962, 62)?;
            let s_p2 = yf_pad.narrow(1, 4, t_syn)?.narrow(2, 0, 62)?;
            let outer = Variable::cat(&[&s_m2, &z176, &s_p2], 2)?;
            let s_m1 = yf_pad.narrow(1, 1, t_syn)?.narrow(2, 662, HOP_80HZ)?;
            let s_0 = yf_pad.narrow(1, 2, t_syn)?.narrow(2, 362, HOP_80HZ)?;
            let s_p1 = yf_pad.narrow(1, 3, t_syn)?.narrow(2, 62, HOP_80HZ)?;
            let summed = s_m1.add(&s_0)?.add(&s_p1)?.add(&outer)?;
            let inv_cola = Variable::constant(self.cola1024_inv.clone());
            let out = summed.mul(&inv_cola)?.reshape([bsz, t_syn * HOP_80HZ])?;
            return Ok(out.clamp(-0.99, 0.99)?);
        }

        let raw_r = self.tilt_head.forward(&h_norm)?;

        // Harmonic glottal pulse train with cumulative phase via strict lower-triangular matmul
        let two_pi = 2.0_f32 * std::f32::consts::PI;
        let f0_s = log_f0.clamp(3.85, 6.2)?.exp()?; // [B, T]
        let dphi = f0_s.mul_scalar((two_pi / FS as f32) * HOP_80HZ as f32)?; // [B, T]

        // Strict lower-triangular matrix [T, T]: p_start[b, t] = sum_{i < t} dphi[b, i]
        let mut tril_v = vec![0.0_f32; t_syn * t_syn];
        for t in 1..t_syn {
            for i in 0..t {
                tril_v[i * t_syn + t] = 1.0;
            }
        }
        let tril = Variable::constant(Tensor::from_slice_f32(dev, &tril_v, [t_syn, t_syn])?);
        let p_start = dphi.matmul(&tril)?; // [B, T]

        // Detached integer harmonic count k_nyq = max(1, floor(0.45 * FS / f0_s))
        let f0_host = f0_s.data().to_vec_f32()?;
        let k_nyq_v: Vec<f32> = f0_host
            .iter()
            .map(|&f| ((0.45 * FS as f32) / f.max(1.0)).floor().max(1.0))
            .collect();
        let k_nyq = Variable::constant(Tensor::from_slice_f32(dev, &k_nyq_v, [bsz, t_syn, 1])?);

        let omega = f0_s.mul_scalar(two_pi / FS as f32)?.unsqueeze(-1)?; // [B, T, 1]
        let win_n = Variable::constant(self.win_n.clone());
        let theta = p_start.unsqueeze(-1)?.add(&omega.mul(&win_n)?)?; // [B, T, 512]

        let r = raw_r.add_scalar(1.5)?.sigmoid()?.affine(0.435, 0.55)?; // [B, T, 1]
        let r2 = r.square()?;
        let rk = r.pow(&k_nyq)?;
        let cos_t = theta.cos()?;
        let cos_kp1 = theta.mul(&k_nyq.add_scalar(1.0)?)?.cos()?;
        let cos_k = theta.mul(&k_nyq)?.cos()?;
        let num = r
            .mul(&cos_t)?
            .sub(&r2)?
            .sub(&rk.mul(&r)?.mul(&cos_kp1)?)?
            .add(&rk.mul(&r2)?.mul(&cos_k)?)?;
        let denom = r.mul(&cos_t)?.mul_scalar(-2.0)?.add_scalar(1.0)?.add(&r2)?;
        let one_m_rk2 = rk.square()?.neg()?.add_scalar(1.0)?;
        let one_m_r2 = r2.neg()?.add_scalar(1.0)?;
        let rms = r2
            .mul_scalar(0.5)?
            .mul(&one_m_rk2)?
            .div(&one_m_r2)?
            .add_scalar(1e-8)?
            .sqrt()?;
        let v_scaled = v_c.unsqueeze(-1)?.div(&rms)?;
        let w_sqrt = Variable::constant(self.w_sqrt.clone());
        let h_frames = num.div(&denom)?.mul(&v_scaled)?.mul(&w_sqrt)?; // [B, T, 512]

        // 512-pt RFFT via cuBLASLt GPU matmul
        let dft_re = Variable::constant(self.dft_re.clone());
        let dft_im = Variable::constant(self.dft_im.clone());
        let mut xh_re = h_frames.matmul(&dft_re)?; // [B, T, 257]
        let mut xh_im = h_frames.matmul(&dft_im)?;

        let idx_v: Vec<i32> = (0..t_syn)
            .map(|t| ((t * 7) % self.cfg.noise_frames) as i32)
            .collect();
        let idx_t = Tensor::from_slice_i32(dev, &idx_v, [t_syn])?;
        let xn_re = Variable::constant(self.noise_re.clone())
            .index_select(0, &idx_t)?
            .unsqueeze(0)?;
        let xn_im = Variable::constant(self.noise_im.clone())
            .index_select(0, &idx_t)?
            .unsqueeze(0)?;
        let xc_re = Variable::constant(self.creak_re.clone())
            .index_select(0, &idx_t)?
            .unsqueeze(0)?;
        let xc_im = Variable::constant(self.creak_im.clone())
            .index_select(0, &idx_t)?
            .unsqueeze(0)?;

        let creak_g = self
            .creak_head
            .forward(&h48)?
            .sigmoid()?
            .mul_scalar(0.15)?
            .mul(&v_c.unsqueeze(-1)?)?;
        xh_re = xh_re.add(&creak_g.mul(&xc_re)?)?;
        xh_im = xh_im.add(&creak_g.mul(&xc_im)?)?;

        // Spectral envelope, minimum phase, and residual complex filter
        let raw = self.head2.forward(&h48)?;
        let g_re_d = raw.narrow(-1, 0, N_BINS)?;
        let g_im_d = raw.narrow(-1, N_BINS, N_BINS)?;
        let log_n_d = raw.narrow(-1, 2 * N_BINS, N_BINS)?;

        let phi_fused = Variable::constant(self.phi_fused.clone());
        let mcep_proj = mcep.matmul(&phi_fused)?;
        let log_env = mcep_proj.narrow(-1, 0, N_BINS)?.clamp(-12.0, 6.0)?;
        let phi_min = mcep_proj
            .narrow(-1, N_BINS, N_BINS)?
            .mul(&self.min_phase_scale.var())?;
        let gate = mcep
            .narrow(-1, 0, 1)?
            .sub_scalar(self.cfg.silence_gate_thresh)?
            .mul_scalar(self.cfg.silence_gate_slope)?
            .sigmoid()?;
        let env_mag = log_env.exp()?.mul(&gate)?;

        let g_re_0 = env_mag.mul(&g_re_d.add_scalar(1.0)?)?;
        let g_im_0 = env_mag.mul(&g_im_d)?;
        let cp = phi_min.cos()?;
        let sp = phi_min.sin()?;
        let g_re = g_re_0.mul(&cp)?.sub(&g_im_0.mul(&sp)?)?;
        let g_im = g_re_0.mul(&sp)?.add(&g_im_0.mul(&cp)?)?;

        let bap_mat = Variable::constant(self.bap_mat.clone());
        let aper = bap.matmul(&bap_mat)?.clamp(0.03, 1.0)?;
        let one_m_aper = aper.neg()?.add_scalar(1.0)?;
        let noise_gate = v_c
            .unsqueeze(-1)?
            .mul(&one_m_aper)?
            .neg()?
            .add_scalar(1.0)?;
        let n_mag = env_mag
            .mul(&noise_gate)?
            .mul(&log_n_d.clamp(-4.0, 3.0)?.exp()?)?;

        let y_re = xh_re.mul(&g_re)?.sub(&xh_im.mul(&g_im)?)?.add(&xn_re.mul(&n_mag)?)?;
        let y_im = xh_re.mul(&g_im)?.add(&xh_im.mul(&g_re)?)?.add(&xn_im.mul(&n_mag)?)?;

        // 512-pt iRFFT via cuBLASLt GPU matmul
        let idft_re = Variable::constant(self.idft_re.clone());
        let idft_im = Variable::constant(self.idft_im.clone());
        let y_frames = y_re
            .matmul(&idft_re)?
            .sub(&y_im.matmul(&idft_im)?)?
            .mul(&w_sqrt)?; // [B, T, 512]

        // 3-op vectorized GPU Overlap-Add (OLA_TAIL=212 < HOP_80HZ=300)
        let zero_tail = Variable::constant(init::zeros(dev, [bsz, 1, OLA_TAIL])?);
        let prev_tails = if t_syn > 1 {
            let shifted = y_frames
                .narrow(1, 0, t_syn - 1)?
                .narrow(2, HOP_80HZ, OLA_TAIL)?;
            Variable::cat(&[&zero_tail, &shifted], 1)?
        } else {
            zero_tail
        };
        let head = y_frames.narrow(2, 0, OLA_TAIL)?.add(&prev_tails)?;
        let mid = y_frames.narrow(2, OLA_TAIL, HOP_80HZ - OLA_TAIL)?;
        let out = Variable::cat(&[&head, &mid], 2)?.reshape([bsz, t_syn * HOP_80HZ])?;
        Ok(out.clamp(-0.99, 0.99)?)
    }
}

impl<B: PrimBackend> Module<B> for ChotuV03Vocoder<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        for (j, tap) in self.stem_taps.iter().enumerate() {
            out.insert(join_prefix(prefix, &format!("stem.tap.{j}")), tap.clone());
        }
        out.insert(join_prefix(prefix, "stem.bias"), self.stem_bias.clone());
        self.stem_norm
            .named_parameters(&join_prefix(prefix, "stem.norm"), out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("blocks.{i}")), out);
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
        if self.cfg.head_type == "vocos" {
            self.phase_proj
                .named_parameters(&join_prefix(prefix, "phase_proj"), out);
        } else {
            self.tilt_head
                .named_parameters(&join_prefix(prefix, "tilt_head"), out);
            self.creak_head
                .named_parameters(&join_prefix(prefix, "creak_head"), out);
            out.insert(
                join_prefix(prefix, "min_phase_scale"),
                self.min_phase_scale.clone(),
            );
        }
    }
}

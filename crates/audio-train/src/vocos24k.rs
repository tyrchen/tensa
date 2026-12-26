//! Pure-Rust GPU `Vocos-mel-24khz` (`charactr/vocos-mel-24khz`) neural vocoder and exact
//! 100-bin Log-Mel feature extractor (`n_fft=1024, hop=256, sr=24000`) on `tensa`.
//!
//! Supports direct loading of HuggingFace `charactr/vocos-mel-24khz/model.safetensors`,
//! full GPU autograd backward for end-to-end joint fine-tuning, and golden parity
//! verification against reference tensors.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::BTreeMap,
    f64::consts::PI,
    fs,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
};

use safetensors::SafeTensors;
use tensa_autograd::{Variable, no_grad};
use tensa_nn::{LayerNorm, Linear, Module, Parameter, StateDict, init, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::{AudioTrainError, Result},
    param::read_f32_tensor,
};

/// Vocos 24 kHz FFT size.
pub const VOCOS_NFFT: usize = 1024;
/// Vocos 24 kHz hop length (93.75 Hz frame rate).
pub const VOCOS_HOP: usize = 256;
/// Number of positive frequency bins (`n_fft / 2 + 1`).
pub const VOCOS_NBINS: usize = VOCOS_NFFT / 2 + 1;
/// Number of Mel filterbank channels.
pub const VOCOS_NMELS: usize = 100;
/// Backbone hidden dimension.
pub const VOCOS_DIM: usize = 512;
/// ConvNeXt FFN intermediate dimension.
pub const VOCOS_INTER: usize = 1536;
/// Number of ConvNeXt layers.
pub const VOCOS_LAYERS: usize = 8;

fn make_dft_1024() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_fft = VOCOS_NFFT;
    let n_bins = VOCOS_NBINS;
    let inv_n = 1.0 / (n_fft as f64);
    let mut dft_re = vec![0.0_f32; n_fft * n_bins];
    let mut dft_im = vec![0.0_f32; n_fft * n_bins];
    let mut idft_re = vec![0.0_f32; n_bins * n_fft];
    let mut idft_im = vec![0.0_f32; n_bins * n_fft];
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
            idft_re[k * n_fft + n] = (mult * ang.cos()) as f32;
            idft_im[k * n_fft + n] = (mult * ang.sin()) as f32;
        }
    }
    (dft_re, dft_im, idft_re, idft_im)
}

fn periodic_hann_1024() -> Vec<f32> {
    (0..VOCOS_NFFT)
        .map(|n| (0.5 * (1.0 - (2.0 * PI * n as f64 / VOCOS_NFFT as f64).cos())) as f32)
        .collect()
}

/// Symmetric ConvNeXt 1D block matching `vocos.modules.ConvNeXtBlock` (`k=7, pad=3, eps=1e-6`).
#[derive(Debug, Clone)]
pub struct VocosConvNeXtBlock<B: PrimBackend> {
    /// Depthwise Conv1d weights transposed to `[7, 512]`.
    pub dw_weight: Parameter<B>,
    /// Depthwise Conv1d bias `[512]`.
    pub dw_bias: Parameter<B>,
    /// Channel-last LayerNorm (`eps=1e-6`).
    pub norm: LayerNorm<B>,
    /// Pointwise FFN expansion (`512 -> 1536`).
    pub pwconv1: Linear<B>,
    /// Pointwise FFN projection (`1536 -> 512`).
    pub pwconv2: Linear<B>,
    /// LayerScale vector `[512]`.
    pub gamma: Parameter<B>,
}

impl<B: PrimBackend> VocosConvNeXtBlock<B> {
    fn new(dev: &Device<B>) -> Result<Self> {
        Ok(Self {
            dw_weight: Parameter::new(init::zeros(dev, [7, VOCOS_DIM])?),
            dw_bias: Parameter::new(init::zeros(dev, [VOCOS_DIM])?),
            norm: LayerNorm::new(dev, VOCOS_DIM, 1e-6)?,
            pwconv1: Linear::new(dev, VOCOS_DIM, VOCOS_INTER, true)?,
            pwconv2: Linear::new(dev, VOCOS_INTER, VOCOS_DIM, true)?,
            gamma: Parameter::new(init::ones(dev, [VOCOS_DIM])?),
        })
    }

    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let t_len = x.dims()[1];
        let x_pad = x.pad(&[(0, 0), (3, 3), (0, 0)], 0.0)?;
        let dw_w = self.dw_weight.var();
        let mut acc: Option<Variable<B>> = None;
        for j in 0..7 {
            let sl = x_pad.narrow(1, j, t_len)?;
            let wj = dw_w.narrow(0, j, 1)?.unsqueeze(0)?;
            let term = sl.mul(&wj)?;
            acc = Some(match acc {
                Some(a) => a.add(&term)?,
                None => term,
            });
        }
        let dw = acc
            .unwrap_or_else(|| x.clone())
            .add(&self.dw_bias.var().unsqueeze(0)?.unsqueeze(0)?)?;
        let h = self.norm.forward(&dw)?;
        let h = self.pwconv1.forward(&h)?.gelu()?;
        let h = self.pwconv2.forward(&h)?;
        let scaled = h.mul(&self.gamma.var().unsqueeze(0)?.unsqueeze(0)?)?;
        Ok(x.add(&scaled)?)
    }
}

impl<B: PrimBackend> Module<B> for VocosConvNeXtBlock<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "dw_weight"), self.dw_weight.clone());
        out.insert(join_prefix(prefix, "dw_bias"), self.dw_bias.clone());
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.pwconv1
            .named_parameters(&join_prefix(prefix, "pwconv1"), out);
        self.pwconv2
            .named_parameters(&join_prefix(prefix, "pwconv2"), out);
        out.insert(join_prefix(prefix, "gamma"), self.gamma.clone());
    }
}

/// Pure-Rust GPU `Vocos-mel-24khz` vocoder (`13.5M` params) + exact 100-bin Log-Mel extractor.
#[derive(Debug, Clone)]
pub struct Vocos24k<B: PrimBackend> {
    /// Input Conv1d (`100 -> 512, k=7, pad=3`) lowered to 7 `[512, 100]` GPU Linear taps.
    pub embed_taps: Vec<Parameter<B>>,
    /// Input Conv1d bias `[512]`.
    pub embed_bias: Parameter<B>,
    /// Post-embed LayerNorm (`eps=1e-6`).
    pub norm: LayerNorm<B>,
    /// 8 symmetric ConvNeXt 1D blocks.
    pub blocks: Vec<VocosConvNeXtBlock<B>>,
    /// Final LayerNorm (`eps=1e-6`).
    pub final_norm: LayerNorm<B>,
    /// iSTFT spectral head (`512 -> 1026`).
    pub head_out: Linear<B>,
    mel_fb: Arc<Mutex<Tensor<B>>>,
    mel_win: Arc<Mutex<Tensor<B>>>,
    istft_win: Arc<Mutex<Tensor<B>>>,
    istft_win_host: Arc<Mutex<Vec<f32>>>,
    dft_re: Tensor<B>,
    dft_im: Tensor<B>,
    idft_re: Tensor<B>,
    idft_im: Tensor<B>,
}

impl<B: PrimBackend> Vocos24k<B> {
    /// Allocates an uninitialized [`Vocos24k`] skeleton on `dev`.
    ///
    /// # Errors
    /// Propagates device allocation errors.
    pub fn new(dev: &Device<B>) -> Result<Self> {
        let mut embed_taps = Vec::with_capacity(7);
        for _ in 0..7 {
            embed_taps.push(Parameter::new(init::zeros(dev, [VOCOS_DIM, VOCOS_NMELS])?));
        }
        let mut blocks = Vec::with_capacity(VOCOS_LAYERS);
        for _ in 0..VOCOS_LAYERS {
            blocks.push(VocosConvNeXtBlock::new(dev)?);
        }
        let (dft_re_v, dft_im_v, idft_re_v, idft_im_v) = make_dft_1024();
        let hann = periodic_hann_1024();
        Ok(Self {
            embed_taps,
            embed_bias: Parameter::new(init::zeros(dev, [VOCOS_DIM])?),
            norm: LayerNorm::new(dev, VOCOS_DIM, 1e-6)?,
            blocks,
            final_norm: LayerNorm::new(dev, VOCOS_DIM, 1e-6)?,
            head_out: Linear::new(dev, VOCOS_DIM, 2 * VOCOS_NBINS, true)?,
            mel_fb: Arc::new(Mutex::new(init::zeros(dev, [VOCOS_NBINS, VOCOS_NMELS])?)),
            mel_win: Arc::new(Mutex::new(Tensor::from_slice_f32(
                dev,
                &hann,
                [1, 1, VOCOS_NFFT],
            )?)),
            istft_win: Arc::new(Mutex::new(Tensor::from_slice_f32(
                dev,
                &hann,
                [1, 1, VOCOS_NFFT],
            )?)),
            istft_win_host: Arc::new(Mutex::new(hann)),
            dft_re: Tensor::from_slice_f32(dev, &dft_re_v, [VOCOS_NFFT, VOCOS_NBINS])?,
            dft_im: Tensor::from_slice_f32(dev, &dft_im_v, [VOCOS_NFFT, VOCOS_NBINS])?,
            idft_re: Tensor::from_slice_f32(dev, &idft_re_v, [VOCOS_NBINS, VOCOS_NFFT])?,
            idft_im: Tensor::from_slice_f32(dev, &idft_im_v, [VOCOS_NBINS, VOCOS_NFFT])?,
        })
    }

    /// Loads either a HuggingFace `charactr/vocos-mel-24khz/model.safetensors` checkpoint or a
    /// fine-tuned `tensa` `Vocos24k` checkpoint automatically.
    ///
    /// # Errors
    /// Propagates safetensors I/O or missing-key errors.
    pub fn load_auto(dev: &Device<B>, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = fs::read(path)?;
        let st = SafeTensors::deserialize(&raw)?;
        let is_hf = st.names().contains(&"backbone.embed.weight");
        let model = Self::new(dev)?;
        if is_hf {
            model.apply_hf_state(dev, &st)?;
        } else {
            model.load_safetensors(dev, path, true)?;
        }
        Ok(model)
    }

    /// Saves fine-tuned `Vocos24k` parameters and constant Mel/window buffers to safetensors.
    ///
    /// # Errors
    /// Propagates safetensors write errors.
    pub fn save_with_buffers(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_safetensors(path)?;
        Ok(())
    }

    fn apply_hf_state(&self, dev: &Device<B>, st: &SafeTensors<'_>) -> Result<()> {
        let read_vec = |k: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let (shape, v) = read_f32_tensor(st, k)?;
            Ok((v, shape))
        };
        let load_t = |k: &str| -> Result<Tensor<B>> {
            let (v, sh) = read_vec(k)?;
            Ok(Tensor::from_slice_f32(dev, &v, sh)?)
        };

        // backbone.embed.weight: [512, 100, 7] -> 7 taps [512, 100]
        let (ew, _) = read_vec("backbone.embed.weight")?;
        if ew.len() != VOCOS_DIM * VOCOS_NMELS * 7 {
            return Err(AudioTrainError::InvalidArg(format!(
                "unexpected backbone.embed.weight len {}",
                ew.len()
            )));
        }
        for j in 0..7 {
            let mut tap = vec![0.0_f32; VOCOS_DIM * VOCOS_NMELS];
            for co in 0..VOCOS_DIM {
                for ci in 0..VOCOS_NMELS {
                    tap[co * VOCOS_NMELS + ci] = ew[(co * VOCOS_NMELS + ci) * 7 + j];
                }
            }
            self.embed_taps[j].set_data(Tensor::from_slice_f32(
                dev,
                &tap,
                [VOCOS_DIM, VOCOS_NMELS],
            )?);
        }
        self.embed_bias.set_data(load_t("backbone.embed.bias")?);
        self.norm.weight.set_data(load_t("backbone.norm.weight")?);
        self.norm.bias.set_data(load_t("backbone.norm.bias")?);

        for (i, blk) in self.blocks.iter().enumerate() {
            let p = format!("backbone.convnext.{i}");
            let (dw, _) = read_vec(&format!("{p}.dwconv.weight"))?;
            if dw.len() != VOCOS_DIM * 7 {
                return Err(AudioTrainError::InvalidArg(format!(
                    "unexpected {p}.dwconv.weight len {}",
                    dw.len()
                )));
            }
            let mut dw_t = vec![0.0_f32; 7 * VOCOS_DIM];
            for c in 0..VOCOS_DIM {
                for j in 0..7 {
                    dw_t[j * VOCOS_DIM + c] = dw[c * 7 + j];
                }
            }
            blk.dw_weight
                .set_data(Tensor::from_slice_f32(dev, &dw_t, [7, VOCOS_DIM])?);
            blk.dw_bias.set_data(load_t(&format!("{p}.dwconv.bias"))?);
            blk.norm
                .weight
                .set_data(load_t(&format!("{p}.norm.weight"))?);
            blk.norm.bias.set_data(load_t(&format!("{p}.norm.bias"))?);
            blk.pwconv1
                .weight
                .set_data(load_t(&format!("{p}.pwconv1.weight"))?);
            if let Some(ref b) = blk.pwconv1.bias {
                b.set_data(load_t(&format!("{p}.pwconv1.bias"))?);
            }
            blk.pwconv2
                .weight
                .set_data(load_t(&format!("{p}.pwconv2.weight"))?);
            if let Some(ref b) = blk.pwconv2.bias {
                b.set_data(load_t(&format!("{p}.pwconv2.bias"))?);
            }
            blk.gamma.set_data(load_t(&format!("{p}.gamma"))?);
        }

        self.final_norm
            .weight
            .set_data(load_t("backbone.final_layer_norm.weight")?);
        self.final_norm
            .bias
            .set_data(load_t("backbone.final_layer_norm.bias")?);
        self.head_out.weight.set_data(load_t("head.out.weight")?);
        if let Some(ref b) = self.head_out.bias {
            b.set_data(load_t("head.out.bias")?);
        }

        *self.mel_fb.lock().unwrap_or_else(PoisonError::into_inner) =
            load_t("feature_extractor.mel_spec.mel_scale.fb")?;
        let (mw, _) = read_vec("feature_extractor.mel_spec.spectrogram.window")?;
        if mw.len() != VOCOS_NFFT {
            return Err(AudioTrainError::InvalidArg(format!(
                "unexpected spectrogram.window len {} (expected {VOCOS_NFFT})",
                mw.len()
            )));
        }
        *self.mel_win.lock().unwrap_or_else(PoisonError::into_inner) =
            Tensor::from_slice_f32(dev, &mw, [1, 1, VOCOS_NFFT])?;
        let (iw, _) = read_vec("head.istft.window")?;
        if iw.len() != VOCOS_NFFT {
            return Err(AudioTrainError::InvalidArg(format!(
                "unexpected head.istft.window len {} (expected {VOCOS_NFFT})",
                iw.len()
            )));
        }
        *self
            .istft_win_host
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = iw.clone();
        *self
            .istft_win
            .lock()
            .unwrap_or_else(PoisonError::into_inner) =
            Tensor::from_slice_f32(dev, &iw, [1, 1, VOCOS_NFFT])?;
        Ok(())
    }

    /// Extracts exact `charactr/vocos-mel-24khz` 100-bin Log-Mel `[B, floor(L / 256) + 1, 100]`
    /// from 24 kHz waveform `wav: [B, L]` (`center=True, pad_mode="reflect", power=1, clip=1e-7`).
    ///
    /// # Errors
    /// Propagates invalid-shape or tensor execution errors.
    pub fn extract_mel(&self, wav: &Tensor<B>) -> Result<Tensor<B>> {
        let dev = wav.device();
        let dims = wav.dims();
        if dims.len() != 2 {
            return Err(AudioTrainError::InvalidArg(format!(
                "Vocos24k::extract_mel expects [B, L] tensor, got shape {dims:?}"
            )));
        }
        let (bsz, wav_len) = (dims[0], dims[1]);
        let pad = VOCOS_NFFT / 2;
        if wav_len <= pad {
            return Err(AudioTrainError::InvalidArg(format!(
                "waveform too short for Vocos reflect pad: len={wav_len} (must be > {pad})"
            )));
        }
        let n_frames = wav_len / VOCOS_HOP + 1;
        let host = wav.to_vec_f32()?;
        let mut frames_v = vec![0.0_f32; bsz * n_frames * VOCOS_NFFT];
        for b in 0..bsz {
            let x = &host[b * wav_len..(b + 1) * wav_len];
            let sample_at = |idx: isize| -> f32 {
                let mut p = idx;
                if p < 0 {
                    p = -p;
                }
                let last = (wav_len - 1) as isize;
                if p > last {
                    p = 2 * last - p;
                }
                x[p.clamp(0, last) as usize]
            };
            for t in 0..n_frames {
                let dst = &mut frames_v
                    [(b * n_frames + t) * VOCOS_NFFT..(b * n_frames + t + 1) * VOCOS_NFFT];
                let center_start = (t * VOCOS_HOP) as isize - pad as isize;
                for (n, slot) in dst.iter_mut().enumerate() {
                    *slot = sample_at(center_start + n as isize);
                }
            }
        }
        let mel_win = self
            .mel_win
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let mel_fb = self
            .mel_fb
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let frames =
            Tensor::from_slice_f32(dev, &frames_v, [bsz, n_frames, VOCOS_NFFT])?.mul(&mel_win)?;
        let re = frames.matmul(&self.dft_re)?;
        let im = frames.matmul(&self.dft_im)?;
        let mag = re
            .mul(&re)?
            .add(&im.mul(&im)?)?
            .clamp(0.0, f32::MAX)?
            .sqrt()?;
        let mel = mag.matmul(&mel_fb)?.clamp(1e-7, f32::MAX)?.log()?;
        Ok(mel)
    }

    /// Synthesizes 24 kHz waveform `[B, (T - 1) * 256]` from 100-bin Log-Mel `[B, T, 100]`.
    /// Fully differentiable on GPU via `tensa-autograd`.
    ///
    /// # Errors
    /// Propagates invalid-shape or tensor/autograd execution errors.
    pub fn forward(&self, mel: &Variable<B>) -> Result<Variable<B>> {
        let dev = mel.device();
        let dims = mel.dims();
        if dims.len() != 3 || dims[2] != VOCOS_NMELS {
            return Err(AudioTrainError::InvalidArg(format!(
                "Vocos24k::forward expects [B, T, {VOCOS_NMELS}], got shape {dims:?}"
            )));
        }
        let (bsz, t_frames) = (dims[0], dims[1]);
        if t_frames < 2 {
            return Err(AudioTrainError::InvalidArg(format!(
                "Vocos24k requires T >= 2 frames, got {t_frames}"
            )));
        }

        // 1. Input Conv1d(100 -> 512, k=7, pad=3) via 7 vectorized GPU GEMM taps
        let x_pad = mel.pad(&[(0, 0), (3, 3), (0, 0)], 0.0)?;
        let bias_v = self.embed_bias.var();
        let mut h_acc: Option<Variable<B>> = None;
        for (j, tap) in self.embed_taps.iter().enumerate() {
            let sl = x_pad.narrow(1, j, t_frames)?;
            let term = sl.linear(&tap.var(), if j == 0 { Some(&bias_v) } else { None })?;
            h_acc = Some(match h_acc {
                Some(a) => a.add(&term)?,
                None => term,
            });
        }
        let mut h = self.norm.forward(&h_acc.unwrap_or_else(|| mel.clone()))?;

        // 2. 8 symmetric ConvNeXt 1D blocks
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        h = self.final_norm.forward(&h)?;

        // 3. ISTFTHead: Linear(512 -> 1026) -> mag = clamp(exp(m), max=100) * exp(i*p)
        let raw = self.head_out.forward(&h)?;
        let mag = raw
            .narrow(-1, 0, VOCOS_NBINS)?
            .clamp(-20.0, 100.0_f32.ln())?
            .exp()?;
        let p = raw.narrow(-1, VOCOS_NBINS, VOCOS_NBINS)?;
        let s_re = mag.mul(&p.cos()?)?;
        let s_im = mag.mul(&p.sin()?)?;

        let idft_re = Variable::constant(self.idft_re.clone());
        let idft_im = Variable::constant(self.idft_im.clone());
        let win = Variable::constant(
            self.istft_win
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        );
        let frames = s_re
            .matmul(&idft_re)?
            .sub(&s_im.matmul(&idft_im)?)?
            .mul(&win)?;

        // 4. Exact torch.istft(n_fft=1024, hop_length=256, center=True) overlap-add
        let t_out = t_frames - 1;
        let out_len = t_out * VOCOS_HOP;
        let f_pad = frames.pad(&[(0, 0), (1, 2), (0, 0)], 0.0)?;
        let s0 = f_pad.narrow(1, 0, t_out)?.narrow(2, 768, VOCOS_HOP)?;
        let s1 = f_pad.narrow(1, 1, t_out)?.narrow(2, 512, VOCOS_HOP)?;
        let s2 = f_pad.narrow(1, 2, t_out)?.narrow(2, 256, VOCOS_HOP)?;
        let s3 = f_pad.narrow(1, 3, t_out)?.narrow(2, 0, VOCOS_HOP)?;
        let summed = s0.add(&s1)?.add(&s2)?.add(&s3)?.reshape([bsz, out_len])?;

        let iw_host = self
            .istft_win_host
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut inv_env = vec![0.0_f32; out_len];
        for (n, slot) in inv_env.iter_mut().enumerate() {
            let p_idx = n + 512;
            let mut sum_sq = 0.0_f32;
            let f_lo = (p_idx + 1).saturating_sub(VOCOS_NFFT).div_ceil(VOCOS_HOP);
            let f_hi = (p_idx / VOCOS_HOP + 1).min(t_frames);
            for f in f_lo..f_hi {
                let offset = p_idx - f * VOCOS_HOP;
                if offset < VOCOS_NFFT {
                    let wv = iw_host[offset];
                    sum_sq += wv * wv;
                }
            }
            *slot = 1.0 / sum_sq.max(1e-6);
        }
        drop(iw_host);
        let inv_env_v = Variable::constant(Tensor::from_slice_f32(dev, &inv_env, [1, out_len])?);
        Ok(summed.mul(&inv_env_v)?)
    }
}

impl<B: PrimBackend> Module<B> for Vocos24k<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        for (j, tap) in self.embed_taps.iter().enumerate() {
            out.insert(join_prefix(prefix, &format!("embed.{j}")), tap.clone());
        }
        out.insert(join_prefix(prefix, "embed.bias"), self.embed_bias.clone());
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("blocks.{i}")), out);
        }
        self.final_norm
            .named_parameters(&join_prefix(prefix, "final_norm"), out);
        self.head_out
            .named_parameters(&join_prefix(prefix, "head_out"), out);
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        out.insert(
            join_prefix(prefix, "mel_fb"),
            self.mel_fb
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        );
        out.insert(
            join_prefix(prefix, "mel_win"),
            self.mel_win
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        );
        out.insert(
            join_prefix(prefix, "istft_win"),
            self.istft_win
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone(),
        );
    }

    fn load_buffers(&self, prefix: &str, state: &StateDict<B>) -> tensa_nn::Result<()> {
        let new_fb = if let Some(t) = state.get(&join_prefix(prefix, "mel_fb")) {
            if t.dims() != [VOCOS_NBINS, VOCOS_NMELS] {
                return Err(tensa_nn::NnError::InvalidModule(format!(
                    "Vocos24k mel_fb shape mismatch: expected [{VOCOS_NBINS}, {VOCOS_NMELS}], got \
                     {:?}",
                    t.dims()
                )));
            }
            Some(t.clone())
        } else {
            None
        };
        let new_mel_win = if let Some(t) = state.get(&join_prefix(prefix, "mel_win")) {
            if t.dims() != [1, 1, VOCOS_NFFT] {
                return Err(tensa_nn::NnError::InvalidModule(format!(
                    "Vocos24k mel_win shape mismatch: expected [1, 1, {VOCOS_NFFT}], got {:?}",
                    t.dims()
                )));
            }
            Some(t.clone())
        } else {
            None
        };
        let new_istft = if let Some(t) = state.get(&join_prefix(prefix, "istft_win")) {
            if t.dims() != [1, 1, VOCOS_NFFT] {
                return Err(tensa_nn::NnError::InvalidModule(format!(
                    "Vocos24k istft_win shape mismatch: expected [1, 1, {VOCOS_NFFT}], got {:?}",
                    t.dims()
                )));
            }
            let v = t.to_vec_f32()?;
            if v.len() != VOCOS_NFFT {
                return Err(tensa_nn::NnError::InvalidModule(format!(
                    "Vocos24k istft_win length mismatch: expected {VOCOS_NFFT}, got {}",
                    v.len()
                )));
            }
            Some((t.clone(), v))
        } else {
            None
        };

        if let Some(t) = new_fb {
            *self.mel_fb.lock().unwrap_or_else(PoisonError::into_inner) = t;
        }
        if let Some(t) = new_mel_win {
            *self.mel_win.lock().unwrap_or_else(PoisonError::into_inner) = t;
        }
        if let Some((t, v)) = new_istft {
            *self
                .istft_win_host
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = v;
            *self
                .istft_win
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = t;
        }
        Ok(())
    }
}

fn compare_golden_slices(label: &str, got: &[f32], reference: &[f32]) -> Result<(f32, f32, usize)> {
    if got.len() != reference.len() {
        return Err(AudioTrainError::InvalidArg(format!(
            "{label} len mismatch: got {} vs ref {}",
            got.len(),
            reference.len()
        )));
    }
    if got.is_empty() {
        return Err(AudioTrainError::InvalidArg(format!(
            "{label} tensor is empty"
        )));
    }
    let mut max_diff = 0.0_f32;
    let mut max_idx = 0usize;
    let mut abs_sum = 0.0_f64;
    for (i, (&a, &b)) in got.iter().zip(reference.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(AudioTrainError::InvalidArg(format!(
                "{label} non-finite value at index {i}: got={a}, ref={b}"
            )));
        }
        let d = (a - b).abs();
        if !d.is_finite() {
            return Err(AudioTrainError::InvalidArg(format!(
                "{label} non-finite diff at index {i}: got={a}, ref={b}"
            )));
        }
        abs_sum += f64::from(d);
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    let mae = (abs_sum / reference.len() as f64) as f32;
    if !max_diff.is_finite() || !mae.is_finite() {
        return Err(AudioTrainError::InvalidArg(format!(
            "{label} produced non-finite error summary: max={max_diff}, mae={mae}"
        )));
    }
    Ok((max_diff, mae, max_idx))
}

/// Verifies pure-Rust GPU [`Vocos24k`] Mel extraction and waveform synthesis against PyTorch
/// `golden.safetensors` (`wav_in`, `mel_ref`, `wav_rec`).
///
/// # Errors
/// Returns an error if any sample is non-finite or error exceeds `1e-3` (Mel / waveform MAE)
/// or `2e-2` (waveform peak).
pub fn verify_vocos_golden<B: PrimBackend>(
    dev: &Device<B>,
    vocos_ckpt: &Path,
    golden_path: &Path,
) -> Result<(f32, f32)> {
    let vocos = Vocos24k::load_auto(dev, vocos_ckpt)?;
    let raw = fs::read(golden_path)?;
    let g = SafeTensors::deserialize(&raw)?;
    let (_, wav_in_v) = read_f32_tensor(&g, "wav_in")?;
    let (mel_shape, mel_ref_v) = read_f32_tensor(&g, "mel_ref")?;
    let (_, wav_ref_v) = read_f32_tensor(&g, "wav_rec")?;
    if mel_shape.len() != 2 {
        return Err(AudioTrainError::InvalidArg(format!(
            "golden mel_ref must be 2D [T, 100], got {mel_shape:?}"
        )));
    }

    let wav_b = Tensor::from_slice_f32(dev, &wav_in_v, [1, wav_in_v.len()])?;
    let mel_got = vocos.extract_mel(&wav_b)?;
    let mel_got_v = mel_got.to_vec_f32()?;
    let (mel_max_diff, mel_mae, _) = compare_golden_slices("mel", &mel_got_v, &mel_ref_v)?;

    let mel_in_b = Tensor::from_slice_f32(dev, &mel_ref_v, [1, mel_shape[0], mel_shape[1]])?;
    let wav_got = no_grad(|| vocos.forward(&Variable::constant(mel_in_b)))?;
    let wav_got_v = wav_got.data().to_vec_f32()?;
    let (wav_max_diff, wav_mae, wav_max_idx) =
        compare_golden_slices("wav", &wav_got_v, &wav_ref_v)?;

    tracing::info!(
        "vocos golden: mel_max={mel_max_diff:.6e} mel_mae={mel_mae:.6e} \
         wav_max={wav_max_diff:.6e} (at {wav_max_idx}) wav_mae={wav_mae:.6e}"
    );

    if mel_max_diff > 1e-3 || wav_mae > 1e-3 || wav_max_diff > 2e-2 {
        return Err(AudioTrainError::InvalidArg(format!(
            "Vocos golden mismatch: mel_max_diff={mel_max_diff:.6e}, \
             wav_max_diff={wav_max_diff:.6e}, wav_mae={wav_mae:.6e}"
        )));
    }
    Ok((mel_max_diff, wav_max_diff))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;
    use tensa_tensor::Device;

    use super::*;

    #[test]
    fn test_should_reject_invalid_vocos24k_inputs() {
        let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
        let vocos = Vocos24k::new(&dev).unwrap();

        let short_wav = Tensor::zeros(&dev, [1, 256], tensa_core::DType::F32).unwrap();
        assert!(matches!(
            vocos.extract_mel(&short_wav),
            Err(AudioTrainError::InvalidArg(_))
        ));

        let short_mel = Variable::constant(
            Tensor::zeros(&dev, [1, 1, VOCOS_NMELS], tensa_core::DType::F32).unwrap(),
        );
        assert!(matches!(
            vocos.forward(&short_mel),
            Err(AudioTrainError::InvalidArg(_))
        ));

        let bad_bins =
            Variable::constant(Tensor::zeros(&dev, [1, 4, 80], tensa_core::DType::F32).unwrap());
        assert!(matches!(
            vocos.forward(&bad_bins),
            Err(AudioTrainError::InvalidArg(_))
        ));
    }

    #[test]
    fn test_should_forward_and_backward_vocos24k_cpu() {
        let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
        let vocos = Vocos24k::new(&dev).unwrap();

        // Extract Mel shape check: L = 768 -> floor(768/256) + 1 = 4 frames
        let wav = Tensor::randn_scaled(&dev, [1, 768], 0.0, 0.1).unwrap();
        let mel = vocos.extract_mel(&wav).unwrap();
        assert_eq!(mel.dims(), &[1, 4, VOCOS_NMELS]);

        // Differentiable synthesis: T = 4 frames -> (4 - 1) * 256 = 768 samples
        let mel_in = Variable::new(
            Tensor::randn_scaled(&dev, [1, 4, VOCOS_NMELS], -4.0, 1.0).unwrap(),
            true,
        );
        let wav_out = vocos.forward(&mel_in).unwrap();
        assert_eq!(wav_out.dims(), &[1, 768]);
        let loss = wav_out.square().unwrap().mean_all().unwrap();
        loss.backward().unwrap();

        let in_grad = mel_in
            .grad()
            .expect("mel_in gradient")
            .to_vec_f32()
            .unwrap();
        assert!(in_grad.iter().all(|v| v.is_finite()));
        let head_grad = vocos
            .head_out
            .weight
            .var()
            .grad()
            .expect("head_out gradient")
            .to_vec_f32()
            .unwrap();
        assert!(head_grad.iter().all(|v| v.is_finite()));
        assert!(head_grad.iter().any(|v| v.abs() > 0.0));
    }

    #[test]
    fn test_should_reject_non_finite_golden_slices() {
        assert!(matches!(
            compare_golden_slices("wav", &[f32::NAN, 0.0], &[0.0, 0.0]),
            Err(AudioTrainError::InvalidArg(_))
        ));
        assert!(matches!(
            compare_golden_slices("mel", &[0.0, f32::INFINITY], &[0.0, 0.0]),
            Err(AudioTrainError::InvalidArg(_))
        ));
        assert!(matches!(
            compare_golden_slices("wav", &[0.0, 0.0], &[0.0, f32::NEG_INFINITY]),
            Err(AudioTrainError::InvalidArg(_))
        ));
        let (max_d, mae, idx) = compare_golden_slices("wav", &[1.0, 1.0005], &[1.0, 1.0]).unwrap();
        assert!((max_d - 0.0005).abs() < 1e-6);
        assert!((mae - 0.00025).abs() < 1e-6);
        assert_eq!(idx, 1);
    }

    #[test]
    fn test_should_reject_malformed_native_checkpoint_buffers() {
        let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
        let vocos = Vocos24k::new(&dev).unwrap();
        let mut state = vocos.state_dict();
        state.insert(
            "istft_win".to_owned(),
            Tensor::ones(&dev, [1, 1, 1], tensa_core::DType::F32).unwrap(),
        );
        assert!(vocos.load_state_dict(&state, true).is_err());

        // Existing valid buffers remain intact and usable after rejected load.
        let mel_in = Variable::constant(
            Tensor::zeros(&dev, [1, 3, VOCOS_NMELS], tensa_core::DType::F32).unwrap(),
        );
        let out = vocos.forward(&mel_in).unwrap();
        assert_eq!(out.dims(), &[1, 512]);
    }
}

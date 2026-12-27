//! Weight loaders, STFT/iSTFT lookup tables, and GPU layer structs for
//! [`crate::gpu_hift::GpuCausalHiFT`].
#![forbid(unsafe_code)]

use std::f64::consts::PI;

use tensa_core::Backend;

use crate::{
    audio::reflect_index,
    error::{CosyVoice3Error, Result},
    gpu::{CosyGpuRuntime, GpuConv1d},
    weights::WeightStore,
};

/// Precomputed centered STFT / iSTFT trig + Hann window lookup tables (`n_fft=16, hop=4`).
pub(crate) struct StftLut {
    n_fft: usize,
    hop: usize,
    hann_window: Vec<f64>,
    hann_sq: Vec<f64>,
    stft_cos: Vec<f64>,
    stft_sin: Vec<f64>,
    istft_cos: Vec<f64>,
    istft_sin: Vec<f64>,
}

impl StftLut {
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn new(n_fft: usize, hop: usize) -> Self {
        let n_bins = n_fft / 2 + 1;
        let hann_window: Vec<f64> = (0..n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f64) / (n_fft as f64)).cos()))
            .collect();
        let hann_sq: Vec<f64> = hann_window.iter().map(|&w| w * w).collect();
        let mut stft_cos = vec![0.0_f64; n_bins * n_fft];
        let mut stft_sin = vec![0.0_f64; n_bins * n_fft];
        let mut istft_cos = vec![0.0_f64; n_bins * n_fft];
        let mut istft_sin = vec![0.0_f64; n_bins * n_fft];
        for k in 0..n_bins {
            let mult = if k == 0 || k + 1 == n_bins { 1.0 } else { 2.0 } / (n_fft as f64);
            for n in 0..n_fft {
                let angle = 2.0 * PI * (k as f64) * (n as f64) / (n_fft as f64);
                let (s, c) = angle.sin_cos();
                let w = hann_window[n];
                stft_cos[k * n_fft + n] = w * c;
                stft_sin[k * n_fft + n] = -w * s;
                istft_cos[k * n_fft + n] = mult * c;
                istft_sin[k * n_fft + n] = mult * s;
            }
        }
        Self {
            n_fft,
            hop,
            hann_window,
            hann_sq,
            stft_cos,
            stft_sin,
            istft_cos,
            istft_sin,
        }
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub(crate) fn stft_1d(&self, x: &[f32]) -> (Vec<f32>, usize) {
        let n_fft = self.n_fft;
        let hop = self.hop;
        let n_bins = n_fft / 2 + 1;
        let pad = n_fft / 2;
        let padded_len = x.len() + 2 * pad;
        let n_frames = (padded_len.saturating_sub(n_fft)) / hop + 1;
        let mut out = vec![0.0_f32; (n_bins * 2) * n_frames];
        let mut frame_buf = vec![0.0_f64; n_fft];

        for fr in 0..n_frames {
            let start = fr * hop;
            for (n, slot) in frame_buf.iter_mut().enumerate().take(n_fft) {
                let pos = start + n;
                *slot = if x.is_empty() {
                    0.0
                } else if pos < pad {
                    let off = pad - pos;
                    f64::from(x[reflect_index(off, x.len())])
                } else if pos - pad >= x.len() {
                    let off = (pos - pad) - (x.len() - 1);
                    f64::from(x[x.len() - 1 - reflect_index(off, x.len())])
                } else {
                    f64::from(x[pos - pad])
                };
            }
            for k in 0..n_bins {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let cos_row = &self.stft_cos[k * n_fft..(k + 1) * n_fft];
                let sin_row = &self.stft_sin[k * n_fft..(k + 1) * n_fft];
                for n in 0..n_fft {
                    let s = frame_buf[n];
                    re += s * cos_row[n];
                    im += s * sin_row[n];
                }
                out[k * n_frames + fr] = re as f32;
                out[(n_bins + k) * n_frames + fr] = im as f32;
            }
        }
        (out, n_frames)
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub(crate) fn istft_1d(&self, real: &[f64], imag: &[f64], n_frames: usize) -> Vec<f32> {
        let n_fft = self.n_fft;
        let hop = self.hop;
        let n_bins = n_fft / 2 + 1;
        let pad = n_fft / 2;
        let out_padded = n_fft + hop * n_frames.saturating_sub(1);
        let mut buf = vec![0.0_f64; out_padded];
        let mut win_sq = vec![0.0_f64; out_padded];

        for fr in 0..n_frames {
            let start = fr * hop;
            for n in 0..n_fft {
                let mut acc = 0.0_f64;
                for k in 0..n_bins {
                    let re = real[k * n_frames + fr];
                    let im = imag[k * n_frames + fr];
                    acc += re * self.istft_cos[k * n_fft + n] - im * self.istft_sin[k * n_fft + n];
                }
                buf[start + n] += acc * self.hann_window[n];
                win_sq[start + n] += self.hann_sq[n];
            }
        }

        let valid_end = out_padded.saturating_sub(pad);
        let target_len = valid_end.saturating_sub(pad);
        let mut wav = vec![0.0_f32; target_len];
        for (i, slot) in wav.iter_mut().enumerate() {
            let p = i + pad;
            if p < valid_end && win_sq[p] > 1e-8 {
                *slot = (buf[p] / win_sq[p]) as f32;
            }
        }
        wav
    }
}

pub(crate) struct GpuStridedConv1d<B: Backend> {
    pub(crate) weight_f32: B::Buffer,
    pub(crate) bias_f32: B::Buffer,
    pub(crate) c_out: usize,
    pub(crate) c_in: usize,
    pub(crate) kernel_size: usize,
    pub(crate) stride: usize,
}

pub(crate) struct GpuResBlock<B: Backend> {
    pub(crate) convs1: Vec<(GpuConv1d<B>, usize)>,
    pub(crate) convs2: Vec<GpuConv1d<B>>,
    pub(crate) alphas1: Vec<B::Buffer>,
    pub(crate) alphas2: Vec<B::Buffer>,
}

pub(crate) fn load_conv1d_raw_any(
    store: &WeightStore,
    prefixes: &[&str],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    for &prefix in prefixes {
        for suffix in ["", ".conv"] {
            let wk = format!("{prefix}{suffix}.weight");
            let bk = format!("{prefix}{suffix}.bias");
            if store.contains(&wk) {
                let weight = store.get_conv1d_oik(&wk, c_out, c_in, k)?;
                let bias = if store.contains(&bk) {
                    get_1d(store, &bk, c_out)?
                } else {
                    vec![0.0; c_out]
                };
                return Ok((weight, bias));
            }
        }
    }
    Err(CosyVoice3Error::weight(
        prefixes.join(" | "),
        format!("missing Conv1d [{c_out}, {c_in}, {k}]"),
    ))
}

pub(crate) fn load_gpu_conv1d_any<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefixes: &[&str],
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<GpuConv1d<B>> {
    let (weight, bias) = load_conv1d_raw_any(store, prefixes, c_out, c_in, k)?;
    GpuConv1d::upload(gpu, &weight, &bias, c_out, c_in, k, 1)
}

pub(crate) fn load_gpu_strided_conv1d<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
    stride: usize,
) -> Result<GpuStridedConv1d<B>> {
    let (weight, bias) = load_conv1d_raw_any(store, &[prefix], c_out, c_in, k)?;
    Ok(GpuStridedConv1d {
        weight_f32: gpu.upload_f32(&weight)?,
        bias_f32: gpu.upload_f32(&bias)?,
        c_out,
        c_in,
        kernel_size: k,
        stride,
    })
}

pub(crate) fn load_gpu_conv1d<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    k: usize,
) -> Result<GpuConv1d<B>> {
    load_gpu_conv1d_any(gpu, store, &[prefix], c_out, c_in, k)
}

pub(crate) fn load_gpu_resblock<B: Backend>(
    gpu: &CosyGpuRuntime<B>,
    store: &WeightStore,
    prefix: &str,
    ch: usize,
    k: usize,
    dilations: &[usize],
) -> Result<GpuResBlock<B>> {
    let mut convs1 = Vec::with_capacity(dilations.len());
    let mut convs2 = Vec::with_capacity(dilations.len());
    let mut alphas1 = Vec::with_capacity(dilations.len());
    let mut alphas2 = Vec::with_capacity(dilations.len());
    for (i, &dil) in dilations.iter().enumerate() {
        convs1.push((
            load_gpu_conv1d(gpu, store, &format!("{prefix}.convs1.{i}"), ch, ch, k)?,
            dil,
        ));
        convs2.push(load_gpu_conv1d(
            gpu,
            store,
            &format!("{prefix}.convs2.{i}"),
            ch,
            ch,
            k,
        )?);
        alphas1.push(gpu.upload_f32(&load_snake_alpha(
            store,
            &format!("{prefix}.activations1.{i}.alpha"),
            ch,
        )?)?);
        alphas2.push(gpu.upload_f32(&load_snake_alpha(
            store,
            &format!("{prefix}.activations2.{i}.alpha"),
            ch,
        )?)?);
    }
    Ok(GpuResBlock {
        convs1,
        convs2,
        alphas1,
        alphas2,
    })
}

fn load_snake_alpha(store: &WeightStore, key: &str, ch: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.data.len() != ch {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected {ch} snake alpha params, got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

pub(crate) fn get_1d(store: &WeightStore, key: &str, len: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [len] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{len}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

pub(crate) fn get_2d(store: &WeightStore, key: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    let t = store.get_f32(key)?;
    if t.shape != [rows, cols] {
        return Err(CosyVoice3Error::weight(
            key,
            format!("expected [{rows}, {cols}], got {:?}", t.shape),
        ));
    }
    Ok(t.data)
}

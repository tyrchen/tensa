//! Pure-Rust GPU `Vocos-24kHz` (`charactr/vocos-mel-24khz`) feature extractor & neural vocoder
//! on `tensa-ops` (Metal & CUDA).
//!
//! Implements both:
//! - Exact 100-bin `charactr/vocos-mel-24khz` log-Mel extraction (`sr=24000, n_fft=1024, hop=256`,
//!   `center=True`, using the checkpoint's exact `mel_scale.fb` and Hann window)
//! - Exact `VocosBackbone` (`Conv1d(100->512, k=7)` + `LayerNorm` + 8× `ConvNeXt(512, dw_k=7,
//!   mlp=1536, gamma)` + `final_layer_norm`) + `ISTFTHead(512->1026, n_fft=1024, hop=256)`
//! - Pure-Rust `KDAT001 -> TCMEL256` dataset converter for `AcousticCfm` training with zero Python.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_arguments
)]

use std::{io::Write, path::Path, sync::Arc};

use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Conv1dDwParams, Im2Col1dParams, SharedAudioOps, TrainBackend, VocosHeadParams};

use crate::{
    acoustic_cfm::{AcousticCfm, AcousticCfmConfig},
    data::write_wav_24k,
    error::{AudioTrainError, Result},
    kokoro::{KokoroExample, load_kdat},
    param::read_f32_tensor,
};

/// Sample rate for `Vocos-24kHz`.
pub const VOCOS_SR: usize = 24_000;
/// FFT window size for `Vocos-24kHz`.
pub const VOCOS_NFFT: usize = 1024;
/// Hop size in samples (`93.75 Hz` frame rate).
pub const VOCOS_HOP: usize = 256;
/// Number of Mel filterbank bins.
pub const VOCOS_NMEL: usize = 100;
/// Number of STFT frequency bins (`n_fft / 2 + 1`).
pub const VOCOS_NFREQ: usize = VOCOS_NFFT / 2 + 1; // 513
const VOCOS_DIM: usize = 512;
const VOCOS_INTER: usize = 1536;
const VOCOS_LAYERS: usize = 8;

fn alloc_f32<B: Backend>(dev: &B, n: usize, host: bool) -> Result<B::Buffer> {
    let bytes = n.max(1) * std::mem::size_of::<f32>();
    let placement = if host {
        Placement::Host
    } else {
        Placement::Device
    };
    Ok(dev.alloc_zeroed_buffer(bytes, placement)?)
}

struct ConvNeXtGpu<B: Backend> {
    dw_w: B::Buffer,  // [512, 7]
    dw_b: B::Buffer,  // [512]
    ln_w: B::Buffer,  // [512]
    ln_b: B::Buffer,  // [512]
    pw1_w: B::Buffer, // [1536, 512]
    pw1_b: B::Buffer, // [1536]
    pw2_w: B::Buffer, // [512, 1536]
    pw2_b: B::Buffer, // [512]
    gamma: Vec<f32>,  // [512]
}

/// Native GPU `Vocos-24kHz` (`charactr/vocos-mel-24khz`) feature extractor & vocoder.
pub struct Vocos24k<B: Backend> {
    dev: Arc<B>,
    ops: SharedAudioOps<B>,
    win: B::Buffer,        // [1024]
    mel_fb_t: B::Buffer,   // [100, 513] (transposed from [513, 100] for gemm_nt)
    dummy_bias: B::Buffer, // [100]
    embed_w: B::Buffer,    // [512, 100 * 7]
    embed_b: B::Buffer,    // [512]
    norm_w: B::Buffer,     // [512]
    norm_b: B::Buffer,     // [512]
    blocks: Vec<ConvNeXtGpu<B>>,
    final_ln_w: B::Buffer, // [512]
    final_ln_b: B::Buffer, // [512]
    head_w: B::Buffer,     // [1026, 512]
    head_b: B::Buffer,     // [1026]
    istft_win: B::Buffer,  // [1024]
}

impl<B: Backend> std::fmt::Debug for Vocos24k<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vocos24k").finish_non_exhaustive()
    }
}

impl<B: TrainBackend> Vocos24k<B> {
    /// Loads a converted `charactr/vocos-mel-24khz` `model.safetensors` onto the GPU.
    ///
    /// # Errors
    /// Propagates file I/O, safetensors parsing, or GPU allocation errors.
    pub fn load(dev: Arc<B>, safetensors_path: &Path) -> Result<Self> {
        let bytes = std::fs::read(safetensors_path)?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| AudioTrainError::SafeTensors(format!("vocos parse: {e}")))?;
        let ops = dev.load_audio_ops()?;

        let (_, win_v) = read_f32_tensor(&st, "feature_extractor.mel_spec.spectrogram.window")?;
        let (fb_s, fb_v) = read_f32_tensor(&st, "feature_extractor.mel_spec.mel_scale.fb")?;
        if fb_s != [VOCOS_NFREQ, VOCOS_NMEL] {
            return Err(AudioTrainError::InvalidArg(format!(
                "vocos mel_scale.fb expected [{VOCOS_NFREQ}, {VOCOS_NMEL}], got {fb_s:?}"
            )));
        }
        // Transpose [513, 100] -> [100, 513] so gemm_nt(mag[T, 513], mel_fb_t[100, 513]) = [T, 100]
        let mut fb_t = vec![0.0f32; VOCOS_NMEL * VOCOS_NFREQ];
        for f in 0..VOCOS_NFREQ {
            for m in 0..VOCOS_NMEL {
                fb_t[m * VOCOS_NFREQ + f] = fb_v[f * VOCOS_NMEL + m];
            }
        }

        let (_, embed_w_v) = read_f32_tensor(&st, "backbone.embed.weight")?;
        let (_, embed_b_v) = read_f32_tensor(&st, "backbone.embed.bias")?;
        let (_, norm_w_v) = read_f32_tensor(&st, "backbone.norm.weight")?;
        let (_, norm_b_v) = read_f32_tensor(&st, "backbone.norm.bias")?;
        let (_, fln_w_v) = read_f32_tensor(&st, "backbone.final_layer_norm.weight")?;
        let (_, fln_b_v) = read_f32_tensor(&st, "backbone.final_layer_norm.bias")?;
        let (_, head_w_v) = read_f32_tensor(&st, "head.out.weight")?;
        let (_, head_b_v) = read_f32_tensor(&st, "head.out.bias")?;
        let (_, iwin_v) = read_f32_tensor(&st, "head.istft.window")?;

        let mut blocks = Vec::with_capacity(VOCOS_LAYERS);
        for i in 0..VOCOS_LAYERS {
            let p = format!("backbone.convnext.{i}");
            let (_, dw_w) = read_f32_tensor(&st, &format!("{p}.dwconv.weight"))?;
            let (_, dw_b) = read_f32_tensor(&st, &format!("{p}.dwconv.bias"))?;
            let (_, ln_w) = read_f32_tensor(&st, &format!("{p}.norm.weight"))?;
            let (_, ln_b) = read_f32_tensor(&st, &format!("{p}.norm.bias"))?;
            let (_, pw1_w) = read_f32_tensor(&st, &format!("{p}.pwconv1.weight"))?;
            let (_, pw1_b) = read_f32_tensor(&st, &format!("{p}.pwconv1.bias"))?;
            let (_, pw2_w) = read_f32_tensor(&st, &format!("{p}.pwconv2.weight"))?;
            let (_, pw2_b) = read_f32_tensor(&st, &format!("{p}.pwconv2.bias"))?;
            let (_, gamma) = read_f32_tensor(&st, &format!("{p}.gamma"))?;
            blocks.push(ConvNeXtGpu {
                dw_w: dev.buffer_from_slice(&dw_w)?,
                dw_b: dev.buffer_from_slice(&dw_b)?,
                ln_w: dev.buffer_from_slice(&ln_w)?,
                ln_b: dev.buffer_from_slice(&ln_b)?,
                pw1_w: dev.buffer_from_slice(&pw1_w)?,
                pw1_b: dev.buffer_from_slice(&pw1_b)?,
                pw2_w: dev.buffer_from_slice(&pw2_w)?,
                pw2_b: dev.buffer_from_slice(&pw2_b)?,
                gamma,
            });
        }

        Ok(Self {
            dev: Arc::clone(&dev),
            ops,
            win: dev.buffer_from_slice(&win_v)?,
            mel_fb_t: dev.buffer_from_slice(&fb_t)?,
            dummy_bias: dev.buffer_from_slice(&vec![0.0f32; VOCOS_NMEL])?,
            embed_w: dev.buffer_from_slice(&embed_w_v)?,
            embed_b: dev.buffer_from_slice(&embed_b_v)?,
            norm_w: dev.buffer_from_slice(&norm_w_v)?,
            norm_b: dev.buffer_from_slice(&norm_b_v)?,
            blocks,
            final_ln_w: dev.buffer_from_slice(&fln_w_v)?,
            final_ln_b: dev.buffer_from_slice(&fln_b_v)?,
            head_w: dev.buffer_from_slice(&head_w_v)?,
            head_b: dev.buffer_from_slice(&head_b_v)?,
            istft_win: dev.buffer_from_slice(&iwin_v)?,
        })
    }

    /// Extracts exact 100-bin `charactr/vocos-mel-24khz` log-Mel features `[T, 100]` (channel-last)
    /// from a 24 kHz mono FP32 waveform (`T = wav.len() / 256 + 1`).
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn extract_mel_100(&self, wav_24k: &[f32]) -> Result<(Vec<f32>, usize)> {
        if wav_24k.is_empty() {
            return Err(AudioTrainError::InvalidArg("empty waveform".into()));
        }
        let stft_p =
            SharedAudioOps::<B>::stft_params(1, wav_24k.len(), VOCOS_NFFT, VOCOS_HOP, true)?;
        let n_frames = stft_p.n_frames as usize;
        let wav_buf = self.dev.buffer_from_slice(wav_24k)?;
        let spec = alloc_f32(self.dev.as_ref(), n_frames * VOCOS_NFREQ * 2, false)?;
        let mag = alloc_f32(self.dev.as_ref(), n_frames * VOCOS_NFREQ, false)?;
        let raw_mel = alloc_f32(self.dev.as_ref(), n_frames * VOCOS_NMEL, true)?;
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.stft_fwd(
                &mut enc,
                wav_buf.view(),
                self.win.view(),
                spec.view(),
                stft_p,
            )?;
            self.ops.spec_mag_fwd(
                &mut enc,
                spec.view(),
                mag.view(),
                n_frames * VOCOS_NFREQ,
                0.0,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                mag.view(),
                self.mel_fb_t.view(),
                self.dummy_bias.view(),
                raw_mel.view(),
                n_frames,
                VOCOS_NFREQ,
                VOCOS_NMEL,
                false,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let mut mel: Vec<f32> = raw_mel.to_vec()?;
        for v in &mut mel {
            *v = v.max(1e-7).ln();
        }
        Ok((mel, n_frames))
    }

    /// Decodes a 100-bin `charactr/vocos-mel-24khz` log-Mel spectrogram `[T, 100]` (channel-last)
    /// into a 24 kHz mono FP32 waveform (`(T - 1) * 256` samples) natively on GPU.
    ///
    /// # Errors
    /// Propagates GPU execution errors.
    pub fn decode_mel_100(&self, mel_cl: &[f32], t_frames: usize) -> Result<Vec<f32>> {
        if t_frames < 2 || mel_cl.len() != t_frames * VOCOS_NMEL {
            return Err(AudioTrainError::InvalidArg(format!(
                "invalid vocos mel len {} for t_frames={t_frames}",
                mel_cl.len()
            )));
        }
        let mel_buf = self.dev.buffer_from_slice(mel_cl)?;
        let col = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_NMEL * 7, false)?;
        let x0 = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_DIM, false)?;
        let x = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_DIM, true)?;
        let dw_out = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_DIM, false)?;
        let ln_out = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_DIM, false)?;
        let pw1 = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_INTER, false)?;
        let act = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_INTER, false)?;
        let pw2 = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_DIM, true)?;
        let ln_m = alloc_f32(self.dev.as_ref(), t_frames, false)?;
        let ln_r = alloc_f32(self.dev.as_ref(), t_frames, false)?;

        // Embed Conv1d(100 -> 512, k=7, pad=3) + LayerNorm(eps=1e-6)
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.im2col_1d(
                &mut enc,
                mel_buf.view(),
                col.view(),
                Im2Col1dParams {
                    batch: 1,
                    t_in: t_frames as u32,
                    c_in: VOCOS_NMEL as u32,
                    kernel_size: 7,
                    stride: 1,
                    pad: 3,
                    dilation: 1,
                    t_out: t_frames as u32,
                },
            )?;
            self.ops.gemm_nt(
                &mut enc,
                col.view(),
                self.embed_w.view(),
                self.embed_b.view(),
                x0.view(),
                t_frames,
                VOCOS_NMEL * 7,
                VOCOS_DIM,
                true,
                1.0,
                0.0,
            )?;
            self.ops.layernorm_fwd(
                &mut enc,
                x0.view(),
                self.norm_w.view(),
                self.norm_b.view(),
                x.view(),
                ln_m.view(),
                ln_r.view(),
                t_frames,
                VOCOS_DIM,
                1e-6,
            )?;
            enc.commit_and_wait()?;
        }

        // 8 ConvNeXt blocks: x = x + gamma * pw2(GELU(pw1(LN(dwconv(x)))))
        let mut cur_x: Vec<f32> = x.to_vec()?;
        for blk in &self.blocks {
            let xb = self.dev.buffer_from_slice(&cur_x)?;
            let mut enc = self.dev.begin_batch()?;
            self.ops.conv1d_dw_fwd(
                &mut enc,
                xb.view(),
                blk.dw_w.view(),
                blk.dw_b.view(),
                dw_out.view(),
                Conv1dDwParams {
                    batch: 1,
                    t_len: t_frames as u32,
                    channels: VOCOS_DIM as u32,
                    kernel_size: 7,
                    pad: 3,
                    has_bias: 1,
                    beta: 0.0,
                    _pad0: 0,
                },
            )?;
            self.ops.layernorm_fwd(
                &mut enc,
                dw_out.view(),
                blk.ln_w.view(),
                blk.ln_b.view(),
                ln_out.view(),
                ln_m.view(),
                ln_r.view(),
                t_frames,
                VOCOS_DIM,
                1e-6,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                ln_out.view(),
                blk.pw1_w.view(),
                blk.pw1_b.view(),
                pw1.view(),
                t_frames,
                VOCOS_DIM,
                VOCOS_INTER,
                true,
                1.0,
                0.0,
            )?;
            self.ops
                .gelu_fwd(&mut enc, pw1.view(), act.view(), t_frames * VOCOS_INTER)?;
            self.ops.gemm_nt(
                &mut enc,
                act.view(),
                blk.pw2_w.view(),
                blk.pw2_b.view(),
                pw2.view(),
                t_frames,
                VOCOS_INTER,
                VOCOS_DIM,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
            let h: Vec<f32> = pw2.to_vec()?;
            for t in 0..t_frames {
                let base = t * VOCOS_DIM;
                for c in 0..VOCOS_DIM {
                    cur_x[base + c] += h[base + c] * blk.gamma[c];
                }
            }
        }

        // final_layer_norm -> Linear(512 -> 1026) -> exp(clamp(mag, max=1e2)) * exp(i * ph) ->
        // iSTFT
        let xb = self.dev.buffer_from_slice(&cur_x)?;
        let raw_head = alloc_f32(self.dev.as_ref(), t_frames * (2 * VOCOS_NFREQ), false)?;
        let spec = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_NFREQ * 2, false)?;
        let wav_len = (t_frames - 1) * VOCOS_HOP;
        let frames_buf = alloc_f32(self.dev.as_ref(), t_frames * VOCOS_NFFT, false)?;
        let wav_out = alloc_f32(self.dev.as_ref(), wav_len, true)?;
        let stft_p = SharedAudioOps::<B>::stft_params(1, wav_len, VOCOS_NFFT, VOCOS_HOP, true)?;
        debug_assert_eq!(stft_p.n_frames as usize, t_frames);
        {
            let mut enc = self.dev.begin_batch()?;
            self.ops.layernorm_fwd(
                &mut enc,
                xb.view(),
                self.final_ln_w.view(),
                self.final_ln_b.view(),
                ln_out.view(),
                ln_m.view(),
                ln_r.view(),
                t_frames,
                VOCOS_DIM,
                1e-6,
            )?;
            self.ops.gemm_nt(
                &mut enc,
                ln_out.view(),
                self.head_w.view(),
                self.head_b.view(),
                raw_head.view(),
                t_frames,
                VOCOS_DIM,
                2 * VOCOS_NFREQ,
                true,
                1.0,
                0.0,
            )?;
            // Vocos ISTFTHead clamps mag = min(exp(raw_m), 100.0) <=> raw_m <= ln(100) = 4.60517
            self.ops.vocos_head_fwd(
                &mut enc,
                raw_head.view(),
                spec.view(),
                VocosHeadParams {
                    batch: 1,
                    t_len: t_frames as u32,
                    n_freq: VOCOS_NFREQ as u32,
                    min_log: -20.0,
                    max_log: 100.0f32.ln(),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                },
            )?;
            self.ops.istft_fwd(
                &mut enc,
                spec.view(),
                self.istft_win.view(),
                frames_buf.view(),
                wav_out.view(),
                stft_p,
            )?;
            enc.commit_and_wait()?;
        }
        Ok(wav_out.to_vec()?)
    }
}

/// Convenience helper loading `Vocos24k` on the default Apple Metal GPU.
///
/// # Errors
/// Propagates Metal or safetensors errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn load_vocos24k_default(
    safetensors_path: &Path,
) -> Result<Vocos24k<crate::DefaultAudioBackend>> {
    let dev = crate::default_audio_device()?;
    Vocos24k::load(dev, safetensors_path)
}

fn rescale_dur_exact(dur_old: &[i32], t_new: usize) -> Vec<u32> {
    let p = dur_old.len();
    let tot_old: f64 = dur_old
        .iter()
        .map(|&d| f64::from(d.max(1)))
        .sum::<f64>()
        .max(1.0);
    let mut bounds = vec![0usize; p + 1];
    let mut acc = 0.0f64;
    for (i, &d) in dur_old.iter().enumerate() {
        acc += f64::from(d.max(1));
        bounds[i + 1] = ((acc * t_new as f64) / tot_old).round() as usize;
    }
    bounds[p] = t_new;
    for i in 1..p {
        if bounds[i] <= bounds[i - 1] {
            bounds[i] = bounds[i - 1] + 1;
        }
    }
    for i in (1..p).rev() {
        let max_allowed = t_new - (p - i);
        if bounds[i] > max_allowed {
            bounds[i] = max_allowed;
        }
    }
    (0..p).map(|i| (bounds[i + 1] - bounds[i]) as u32).collect()
}

fn resample_f0_exact(f0_old: &[f32], t_new: usize) -> Vec<f32> {
    if f0_old.is_empty() || t_new == 0 {
        return vec![0.0f32; t_new];
    }
    let t_old = f0_old.len();
    let voiced_idx: Vec<usize> = f0_old
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v >= 50.0).then_some(i))
        .collect();
    if voiced_idx.is_empty() {
        return vec![0.0f32; t_new];
    }
    let mut out = vec![0.0f32; t_new];
    let mut vi = 0usize;
    for (i, dst) in out.iter_mut().enumerate() {
        let pos = if t_new > 1 {
            (i as f32) * (t_old - 1) as f32 / (t_new - 1) as f32
        } else {
            0.0
        };
        let nn = (pos.round() as usize).min(t_old - 1);
        if f0_old[nn] < 50.0 {
            *dst = 0.0;
            continue;
        }
        while vi + 1 < voiced_idx.len() && (voiced_idx[vi + 1] as f32) <= pos {
            vi += 1;
        }
        let hz = if pos <= voiced_idx[0] as f32 {
            f0_old[voiced_idx[0]]
        } else if vi + 1 >= voiced_idx.len() {
            f0_old[voiced_idx[vi]]
        } else {
            let i0 = voiced_idx[vi];
            let i1 = voiced_idx[vi + 1];
            let frac = (pos - i0 as f32) / (i1 - i0) as f32;
            f0_old[i0] * (1.0 - frac) + f0_old[i1] * frac
        };
        *dst = hz.clamp(50.0, 450.0);
    }
    out
}

/// Pure-Rust GPU converter: packs one or more `KDAT001` datasets `(path, domain_id)` into a
/// `TCMEL256` file with exact `Vocos-24kHz` 100-bin Mels (`hop=256`), rescaled durations,
/// resampled F0, auto-normalized loudness (`0.08` RMS), and global normalization statistics.
///
/// # Errors
/// Propagates file I/O, safetensors, or GPU execution errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn pack_kdat_to_mel256_default(
    vocos_model: &Path,
    inputs: &[(std::path::PathBuf, u32)],
    out_mel256: &Path,
    on_log: &mut dyn FnMut(&str),
) -> Result<(usize, f32, f32)> {
    let vocos = load_vocos24k_default(vocos_model)?;
    type Mel256Row = (u32, Vec<u32>, Vec<u32>, Vec<f32>, Vec<i16>);
    let mut rows: Vec<Mel256Row> = Vec::new();
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut cnt = 0usize;

    for (path, dom) in inputs {
        let exs: Vec<KokoroExample> = load_kdat(path)?;
        let mut kept = 0usize;
        for ex in exs {
            if ex.ids.len() < 4 || ex.dur.len() != ex.ids.len() || ex.wav.len() < VOCOS_NFFT {
                continue;
            }
            let mut wav = ex.wav;
            let peak = wav.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            if peak > 2.0 {
                let denom = if peak <= 40_000.0 { 32_768.0 } else { peak };
                for v in &mut wav {
                    *v /= denom;
                }
            }
            let rms = (wav.iter().map(|&x| x * x).sum::<f32>() / wav.len() as f32).sqrt();
            if rms < 1e-4 {
                continue;
            }
            let post_peak = wav.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-5);
            let gain = (0.085 / rms).clamp(0.35, 3.5).min(0.95 / post_peak);
            for v in &mut wav {
                *v *= gain;
            }
            let (mel, t_new) = vocos.extract_mel_100(&wav)?;
            if t_new <= ex.ids.len() {
                continue;
            }
            let ids_u: Vec<u32> = ex.ids.iter().map(|&v| v.max(0) as u32).collect();
            let dur_u = rescale_dur_exact(&ex.dur, t_new);
            let f0_r = resample_f0_exact(&ex.f0, t_new);
            let mut mel_q = Vec::with_capacity(mel.len());
            for &v in &mel {
                sum += f64::from(v);
                sum_sq += f64::from(v) * f64::from(v);
                cnt += 1;
                mel_q.push((v.clamp(-32.0, 32.0) * 1000.0).round() as i16);
            }
            rows.push((*dom, ids_u, dur_u, f0_r, mel_q));
            kept += 1;
        }
        on_log(&format!(
            "[vocos-pack] extracted {kept} Mel-100 items from {} (dom={dom})",
            path.display()
        ));
    }

    if rows.is_empty() || cnt == 0 {
        return Err(AudioTrainError::InvalidArg(
            "no valid items to pack into TCMEL256".into(),
        ));
    }
    let mel_mean = (sum / cnt as f64) as f32;
    let mel_std = ((sum_sq / cnt as f64 - f64::from(mel_mean).powi(2))
        .max(1e-6)
        .sqrt()) as f32;

    if let Some(p) = out_mel256.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = std::fs::File::create(out_mel256)?;
    f.write_all(b"TCMEL256")?;
    f.write_all(&(rows.len() as u32).to_le_bytes())?;
    f.write_all(&(VOCOS_NMEL as u32).to_le_bytes())?;
    f.write_all(&mel_mean.to_le_bytes())?;
    f.write_all(&mel_std.to_le_bytes())?;
    for (dom, ids, dur, f0, mel_q) in &rows {
        f.write_all(&dom.to_le_bytes())?;
        f.write_all(&(ids.len() as u32).to_le_bytes())?;
        f.write_all(&(f0.len() as u32).to_le_bytes())?;
        for &v in ids {
            f.write_all(&v.to_le_bytes())?;
        }
        for &v in dur {
            f.write_all(&v.to_le_bytes())?;
        }
        for &v in f0 {
            f.write_all(&v.to_le_bytes())?;
        }
        for &v in mel_q {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    on_log(&format!(
        "[vocos-pack] wrote {} items -> {} (mel_mean={mel_mean:.4}, mel_std={mel_std:.4})",
        rows.len(),
        out_mel256.display()
    ));
    Ok((rows.len(), mel_mean, mel_std))
}

/// Pure-Rust GPU batch synthesis: runs trained `AcousticCfm-100` + pretrained `Vocos24k` on a
/// list of `(name, ids)` utterances and writes 24 kHz WAV files to `out_dir`.
///
/// # Errors
/// Propagates model loading, GPU execution, or WAV I/O errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn synthesize_cfm100_vocos24k_batch_default(
    ac_ckpt: &Path,
    vocos_model: &Path,
    mel_mean: f32,
    mel_std: f32,
    items: &[(String, Vec<u32>)],
    domain: u32,
    cfm_steps: usize,
    temp: f32,
    cfg_scale: f32,
    speed: f32,
    out_dir: &Path,
    on_log: &mut dyn FnMut(&str),
) -> Result<()> {
    let dev = crate::default_audio_device()?;
    let audio = dev.load_audio_ops()?;
    let mut ac_cfg = AcousticCfmConfig::default();
    ac_cfg.base.n_mel = VOCOS_NMEL;
    let mut ac = AcousticCfm::new(dev.as_ref(), ac_cfg, 0)?;
    let ac_bytes = std::fs::read(ac_ckpt)?;
    let ac_st = SafeTensors::deserialize(&ac_bytes)
        .map_err(|e| AudioTrainError::SafeTensors(format!("ac100 safetensors: {e}")))?;
    ac.load_safetensors(&ac_st, "")?;
    let vocos = Vocos24k::load(Arc::clone(&dev), vocos_model)?;

    std::fs::create_dir_all(out_dir)?;
    let t0 = std::time::Instant::now();
    let mut total_sec = 0.0f64;
    for (idx, (name, ids)) in items.iter().enumerate() {
        let (mel_norm, _f0, dur_pred) = ac.infer_single(
            dev.as_ref(),
            &audio,
            ids,
            domain,
            None,
            cfm_steps,
            temp,
            0.7,
            cfg_scale,
            42 + idx as u64,
        )?;
        // Optional speaking-rate scaling via resampling duration is handled by AcousticCfm;
        // if speed != 1.0, rescale predicted durations cleanly and re-synthesize.
        let mel_norm_final = if (speed - 1.0).abs() > 1e-3 {
            let dur_s: Vec<u32> = dur_pred
                .iter()
                .map(|&d| ((d as f32 / speed).round() as u32).max(1))
                .collect();
            ac.infer_single(
                dev.as_ref(),
                &audio,
                ids,
                domain,
                Some(&dur_s),
                cfm_steps,
                temp,
                0.7,
                cfg_scale,
                42 + idx as u64,
            )?
            .0
        } else {
            mel_norm
        };
        let t_frames = mel_norm_final.len() / VOCOS_NMEL;
        let mel_denorm: Vec<f32> = mel_norm_final
            .iter()
            .map(|&v| v * mel_std + mel_mean)
            .collect();
        let wav = vocos.decode_mel_100(&mel_denorm, t_frames)?;
        total_sec += wav.len() as f64 / VOCOS_SR as f64;
        write_wav_24k(&out_dir.join(format!("{name}.wav")), &wav)?;
    }
    let dt = t0.elapsed().as_secs_f64();
    on_log(&format!(
        "[cfm100+vocos24k] synthesized {} clips ({total_sec:.1}s audio) in {dt:.2}s ({:.1}x RT) \
         -> {}",
        items.len(),
        total_sec / dt.max(1e-6),
        out_dir.display()
    ));
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn vocos24k_golden_parity() {
        let home = std::env::var("HOME").unwrap_or_default();
        let dir = std::path::PathBuf::from(&home).join(".cache/tensa/models/vocos-mel-24khz");
        let model_p = dir.join("model.safetensors");
        let golden_p = dir.join("golden.safetensors");
        if !model_p.exists() || !golden_p.exists() {
            return;
        }
        let gbytes = std::fs::read(&golden_p).expect("read golden");
        let gst = SafeTensors::deserialize(&gbytes).expect("parse golden");
        let (_, wav_in) = read_f32_tensor(&gst, "wav_in").expect("wav_in");
        let (ms, mel_ref) = read_f32_tensor(&gst, "mel_ref").expect("mel_ref");
        let (_, wav_ref) = read_f32_tensor(&gst, "wav_rec").expect("wav_rec");

        let vocos = load_vocos24k_default(&model_p).expect("load vocos");
        let (mel_rust, t_frames) = vocos.extract_mel_100(&wav_in).expect("extract mel");
        assert_eq!(t_frames, ms[0]);
        let mel_mae = mel_rust
            .iter()
            .zip(&mel_ref)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / mel_ref.len() as f32;
        let mel_max = mel_rust
            .iter()
            .zip(&mel_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[vocos24k] mel parity: mae={mel_mae:.6} max={mel_max:.6}");
        for f in [0usize, 1, 2, 50, t_frames - 2, t_frames - 1] {
            let fm = (0..100)
                .map(|m| (mel_rust[f * 100 + m] - mel_ref[f * 100 + m]).abs())
                .sum::<f32>()
                / 100.0;
            eprintln!(
                "  frame {f}: mae={fm:.6} rust[0..3]={:.3?} ref[0..3]={:.3?}",
                &mel_rust[f * 100..f * 100 + 3],
                &mel_ref[f * 100..f * 100 + 3]
            );
        }

        let wav_rust = vocos
            .decode_mel_100(&mel_ref, t_frames)
            .expect("decode mel");
        let n = wav_rust.len().min(wav_ref.len());
        let wav_mae = wav_rust[..n]
            .iter()
            .zip(&wav_ref[..n])
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / n as f32;
        let wav_max = wav_rust[..n]
            .iter()
            .zip(&wav_ref[..n])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[vocos24k] decode parity: len={} vs {} mae={wav_mae:.6} max={wav_max:.6}",
            wav_rust.len(),
            wav_ref.len()
        );
        assert!(mel_mae < 1e-3, "vocos mel_mae too high: {mel_mae}");
        assert!(wav_mae < 1e-3, "vocos decode mae too high: {wav_mae}");
    }
}

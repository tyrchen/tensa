//! Pure-Rust GPU `NSF-ISTFTNet-Mini` harmonic-source neural vocoder (~2.53M params, ~4.0 MB INT8)
//! with `ConvTranspose1d` upsampling `[5, 4, 3]` (60x), BigVGAN `Snake1d` dilated MRF ResBlocks,
//! explicit F0 `SineGen` harmonic excitation, and Radix-2 `n_fft=32, hop=5` iSTFT (300x exact).
//!
//! 100% architecturally and numerically isomorphic to `train_tierc_v2.py::NSFISTFTNetMini`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::f32::consts::PI;

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, Placement};
use tensa_ops::{Im2Col1dParams, SharedAudioOps, StftParams, VocosHeadParams};

use crate::{
    error::Result,
    param::{GpuParam, read_f32_tensor},
    spectral::{HOP, N_MEL, SR, hann_window},
};

/// Tiny Radix-2 iSTFT FFT size (`32 = 2^5`).
pub const GEN_NFFT: usize = 32;
/// Tiny iSTFT hop size (`5`: `5 * 4 * 3 * 5 = 300 == HOP` exact).
pub const GEN_HOP: usize = 5;
/// Single-sided frequency bin count (`32 / 2 + 1 = 17`).
pub const GEN_NFREQ: usize = GEN_NFFT / 2 + 1;
/// Number of harmonics in `SineGen`.
pub const N_HARMONICS: usize = 8;

const UP_CFGS: [(usize, usize, usize); 3] = [(5, 11, 3), (4, 8, 2), (3, 7, 2)];
const HAR_CFGS: [(usize, usize, usize); 3] = [(24, 12, 6), (7, 3, 2), (3, 1, 1)];
const RES_KERNELS: [usize; 3] = [3, 7, 11];
const RES_DILATIONS: [usize; 2] = [1, 3];
const LEAKY_SLOPE: f32 = 0.1;
const SNAKE_CLAMP: f32 = 4.0;

fn kaiming_vec(rng: &mut StdRng, len: usize, fan_in: usize) -> Vec<f32> {
    let bound = (1.0 / fan_in.max(1) as f32).sqrt();
    (0..len).map(|_| rng.random_range(-bound..bound)).collect()
}

fn dev_buf<B: Backend>(dev: &B, elems: usize) -> Result<B::Buffer> {
    Ok(dev.alloc_buffer(elems.max(1) * std::mem::size_of::<f32>(), Placement::Device)?)
}

/// Computes exact PyTorch-matching `SineGen` harmonic STFT `har_spec [B, 60*T, 2*GEN_NFREQ]`
/// (channel-last `[re_0..re_16, im_0..im_16]`) on CPU for zero-overhead background prefetching.
pub fn compute_har_spec_host(
    f0_batch: &[f32],
    batch: usize,
    t_len: usize,
    merge_w: &[f32; N_HARMONICS],
    merge_b: f32,
    training: bool,
    rng: &mut StdRng,
) -> Vec<f32> {
    let wav_len = t_len * HOP;
    let t60 = t_len * 60;
    let har_ch = GEN_NFREQ * 2;
    let win = hann_window(GEN_NFFT);
    // Precompute DFT cosine/sine tables for n_fft=32, n_freq=17
    let mut cos_tbl = [[0.0f32; GEN_NFFT]; GEN_NFREQ];
    let mut sin_tbl = [[0.0f32; GEN_NFFT]; GEN_NFREQ];
    for k in 0..GEN_NFREQ {
        for n in 0..GEN_NFFT {
            let ang = 2.0 * PI * (k * n) as f32 / GEN_NFFT as f32;
            cos_tbl[k][n] = ang.cos();
            sin_tbl[k][n] = -ang.sin();
        }
    }

    let mut out = vec![0.0f32; batch * t60 * har_ch];
    let mut har_wav = vec![0.0f32; wav_len];
    let half_n = (GEN_NFFT / 2) as isize;
    let scale_ratio = t_len as f64 / wav_len as f64;

    for b in 0..batch {
        let f0 = &f0_batch[b * t_len..(b + 1) * t_len];
        let mut rand_ini = [0.0f32; N_HARMONICS];
        if training {
            for r in rand_ini.iter_mut().skip(1) {
                *r = rng.random_range(0.0..(2.0 * PI));
            }
        }
        let mut cum_phase = 0.0f64;
        for (l, hw) in har_wav.iter_mut().enumerate().take(wav_len) {
            // Exact match to torch.nn.functional.interpolate(..., mode="linear",
            // align_corners=False)
            let src = ((l as f64 + 0.5) * scale_ratio - 0.5).clamp(0.0, (t_len - 1) as f64);
            let i0 = src.floor() as usize;
            let i1 = (i0 + 1).min(t_len - 1);
            let frac = (src - i0 as f64) as f32;
            let f0_l = f0[i0] * (1.0 - frac) + f0[i1] * frac;
            let uv = if f0_l > 20.0 { 1.0f32 } else { 0.0f32 };
            cum_phase += f64::from(f0_l) / SR as f64;
            let rad = (cum_phase - cum_phase.floor()) as f32;

            let mut acc = merge_b;
            for h in 0..N_HARMONICS {
                let ph = 2.0 * PI * rad * (h + 1) as f32 + rand_ini[h];
                let mut s = ph.sin() * 0.1 * uv;
                if training {
                    // Box-Muller normal sample
                    let u1: f32 = rng.random_range(1e-6f32..1.0f32);
                    let u2: f32 = rng.random_range(0.0f32..1.0f32);
                    let n = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
                    let std_n = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0);
                    s += n * std_n;
                }
                acc += s * merge_w[h];
            }
            *hw = acc.tanh();
        }

        // Exact centered reflect-padded STFT (n_fft=32, hop=5), first 60*T frames
        let l_isize = wav_len as isize;
        for f in 0..t60 {
            let start = (f * GEN_HOP) as isize - half_n;
            let mut frame = [0.0f32; GEN_NFFT];
            for i in 0..GEN_NFFT {
                let mut pos = start + i as isize;
                if pos < 0 {
                    pos = -pos;
                }
                if pos >= l_isize {
                    pos = 2 * l_isize - 2 - pos;
                }
                let idx = pos.clamp(0, l_isize - 1) as usize;
                frame[i] = har_wav[idx] * win[i];
            }
            let dst = &mut out[(b * t60 + f) * har_ch..(b * t60 + f + 1) * har_ch];
            for k in 0..GEN_NFREQ {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..GEN_NFFT {
                    re += frame[n] * cos_tbl[k][n];
                    im += frame[n] * sin_tbl[k][n];
                }
                dst[k] = re;
                dst[GEN_NFREQ + k] = im;
            }
        }
    }
    out
}

/// One dilated Conv1d + Snake1d residual block (`dilations = [1, 3]`).
#[derive(Debug)]
struct SnakeResBlock<B: Backend> {
    k: usize,
    acts1: Vec<GpuParam<B>>,
    convs1_w: Vec<GpuParam<B>>,
    convs1_b: Vec<GpuParam<B>>,
    acts2: Vec<GpuParam<B>>,
    convs2_w: Vec<GpuParam<B>>,
    convs2_b: Vec<GpuParam<B>>,
}

struct ResBlockCache<B: Backend> {
    // Per dilation layer: input snapshot, a1_out, c1_out, a2_out
    x_in: Vec<B::Buffer>,
    a1_out: Vec<B::Buffer>,
    c1_out: Vec<B::Buffer>,
    a2_out: Vec<B::Buffer>,
    out: B::Buffer,
}

struct StageCache<B: Backend> {
    t_in: usize,
    t_out: usize,
    c_in: usize,
    c_out: usize,
    lrelu_out: B::Buffer,
    up_out: B::Buffer,
    noise_out: B::Buffer,
    stage_in: B::Buffer,
    rbs: Vec<ResBlockCache<B>>,
    stage_out: B::Buffer,
}

/// Pre-allocated GPU workspace for a fixed `(batch, t_len)` step of [`NsfIstftNetMini`].
pub struct NsfVocWorkspace<B: Backend> {
    /// Batch size.
    pub batch: usize,
    /// Mel frame count `T`.
    pub t_len: usize,
    /// Normalized Mel input `[B, T, 80]`.
    pub x_norm_in: B::Buffer,
    /// Harmonic complex STFT `[B, 60*T, 34]` (uploaded from host prefetcher).
    pub har_spec: B::Buffer,
    ones_buf: B::Buffer,
    pre_out: B::Buffer,
    stages: Vec<StageCache<B>>,
    act_post_out: B::Buffer,
    post_out: B::Buffer,
    spec_t60: B::Buffer,
    spec_pad: B::Buffer,
    istft_frames: B::Buffer,
    /// Synthesized 24 kHz waveform `[B, T * 300]`.
    pub wav_out: B::Buffer,
    // Shared scratch buffers sized for largest im2col / conv / backward intermediates
    col_scratch: B::Buffer,
    d_spec_pad: B::Buffer,
    d_spec_t60: B::Buffer,
    d_post: B::Buffer,
    d_act_post: B::Buffer,
    d_stage_a: B::Buffer,
    d_stage_b: B::Buffer,
    d_rb_cur: B::Buffer,
    d_rb_tmp1: B::Buffer,
    d_rb_tmp2: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for NsfVocWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NsfVocWorkspace")
            .field("batch", &self.batch)
            .field("t_len", &self.t_len)
            .finish_non_exhaustive()
    }
}

/// GPU `NSF-ISTFTNet-Mini` harmonic-source neural vocoder (~2.53M params).
pub struct NsfIstftNetMini<B: Backend> {
    /// Initial channel width (`256`).
    pub c0: usize,
    /// `SineGen` harmonic merge weights (kept in safetensors for strict PyTorch parity).
    pub sine_merge_w: GpuParam<B>,
    /// `SineGen` harmonic merge bias.
    pub sine_merge_b: GpuParam<B>,
    /// Cached host copy of `sine_merge_w`.
    pub host_merge_w: [f32; N_HARMONICS],
    /// Cached host copy of `sine_merge_b`.
    pub host_merge_b: f32,
    conv_pre_w: GpuParam<B>,
    conv_pre_b: GpuParam<B>,
    ups_w: Vec<GpuParam<B>>,
    ups_b: Vec<GpuParam<B>>,
    noise_w: Vec<GpuParam<B>>,
    noise_b: Vec<GpuParam<B>>,
    resblocks: Vec<Vec<SnakeResBlock<B>>>,
    act_post: GpuParam<B>,
    conv_post_w: GpuParam<B>,
    conv_post_b: GpuParam<B>,
    win: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for NsfIstftNetMini<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NsfIstftNetMini")
            .field("c0", &self.c0)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> NsfIstftNetMini<B> {
    /// Initializes a new [`NsfIstftNetMini`] with PyTorch-matching Kaiming uniform weights.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, c0: usize, seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let har_ch = GEN_NFREQ * 2;
        let host_merge_w = [1.0 / N_HARMONICS as f32; N_HARMONICS];
        let host_merge_b = 0.0f32;
        let sine_merge_w = GpuParam::new(
            dev,
            "sine_gen.merge.weight",
            vec![1, N_HARMONICS],
            &host_merge_w,
            false,
        )?;
        let sine_merge_b = GpuParam::new(dev, "sine_gen.merge.bias", vec![1], &[0.0], false)?;

        let conv_pre_w = GpuParam::new(
            dev,
            "conv_pre.weight",
            vec![c0, N_MEL, 7],
            &kaiming_vec(&mut rng, c0 * N_MEL * 7, N_MEL * 7),
            true,
        )?;
        let conv_pre_b = GpuParam::new(dev, "conv_pre.bias", vec![c0], &vec![0.0; c0], false)?;

        let mut ups_w = Vec::with_capacity(3);
        let mut ups_b = Vec::with_capacity(3);
        let mut noise_w = Vec::with_capacity(3);
        let mut noise_b = Vec::with_capacity(3);
        let mut resblocks = Vec::with_capacity(3);

        let mut ch = c0;
        for (si, (&(_s, k, _p), &(hk, _hs, _hp))) in UP_CFGS.iter().zip(HAR_CFGS.iter()).enumerate()
        {
            let out_ch = ch / 2;
            ups_w.push(GpuParam::new(
                dev,
                format!("ups.{si}.weight"),
                vec![ch, out_ch, k],
                &kaiming_vec(&mut rng, ch * out_ch * k, out_ch * k),
                true,
            )?);
            ups_b.push(GpuParam::new(
                dev,
                format!("ups.{si}.bias"),
                vec![out_ch],
                &vec![0.0; out_ch],
                false,
            )?);
            noise_w.push(GpuParam::new(
                dev,
                format!("noise_convs.{si}.weight"),
                vec![out_ch, har_ch, hk],
                &kaiming_vec(&mut rng, out_ch * har_ch * hk, har_ch * hk),
                true,
            )?);
            noise_b.push(GpuParam::new(
                dev,
                format!("noise_convs.{si}.bias"),
                vec![out_ch],
                &vec![0.0; out_ch],
                false,
            )?);
            let mut stage_rbs = Vec::with_capacity(RES_KERNELS.len());
            for (ri, &rk) in RES_KERNELS.iter().enumerate() {
                let mut acts1 = Vec::new();
                let mut convs1_w = Vec::new();
                let mut convs1_b = Vec::new();
                let mut acts2 = Vec::new();
                let mut convs2_w = Vec::new();
                let mut convs2_b = Vec::new();
                for li in 0..RES_DILATIONS.len() {
                    acts1.push(GpuParam::new(
                        dev,
                        format!("resblocks.{si}.{ri}.acts1.{li}.log_alpha"),
                        vec![1, out_ch, 1],
                        &vec![0.0; out_ch],
                        false,
                    )?);
                    convs1_w.push(GpuParam::new(
                        dev,
                        format!("resblocks.{si}.{ri}.convs1.{li}.weight"),
                        vec![out_ch, out_ch, rk],
                        &kaiming_vec(&mut rng, out_ch * out_ch * rk, out_ch * rk),
                        true,
                    )?);
                    convs1_b.push(GpuParam::new(
                        dev,
                        format!("resblocks.{si}.{ri}.convs1.{li}.bias"),
                        vec![out_ch],
                        &vec![0.0; out_ch],
                        false,
                    )?);
                    acts2.push(GpuParam::new(
                        dev,
                        format!("resblocks.{si}.{ri}.acts2.{li}.log_alpha"),
                        vec![1, out_ch, 1],
                        &vec![0.0; out_ch],
                        false,
                    )?);
                    convs2_w.push(GpuParam::new(
                        dev,
                        format!("resblocks.{si}.{ri}.convs2.{li}.weight"),
                        vec![out_ch, out_ch, rk],
                        &kaiming_vec(&mut rng, out_ch * out_ch * rk, out_ch * rk),
                        true,
                    )?);
                    convs2_b.push(GpuParam::new(
                        dev,
                        format!("resblocks.{si}.{ri}.convs2.{li}.bias"),
                        vec![out_ch],
                        &vec![0.0; out_ch],
                        false,
                    )?);
                }
                stage_rbs.push(SnakeResBlock {
                    k: rk,
                    acts1,
                    convs1_w,
                    convs1_b,
                    acts2,
                    convs2_w,
                    convs2_b,
                });
            }
            resblocks.push(stage_rbs);
            ch = out_ch;
        }

        let act_post = GpuParam::new(
            dev,
            "act_post.log_alpha",
            vec![1, ch, 1],
            &vec![0.0; ch],
            false,
        )?;
        let conv_post_w = GpuParam::new(
            dev,
            "conv_post.weight",
            vec![har_ch, ch, 7],
            &kaiming_vec(&mut rng, har_ch * ch * 7, ch * 7),
            true,
        )?;
        let conv_post_b = GpuParam::new(
            dev,
            "conv_post.bias",
            vec![har_ch],
            &vec![0.0; har_ch],
            false,
        )?;
        let win = dev.buffer_from_slice(&hann_window(GEN_NFFT))?;

        Ok(Self {
            c0,
            sine_merge_w,
            sine_merge_b,
            host_merge_w,
            host_merge_b,
            conv_pre_w,
            conv_pre_b,
            ups_w,
            ups_b,
            noise_w,
            noise_b,
            resblocks,
            act_post,
            conv_post_w,
            conv_post_b,
            win,
        })
    }

    /// Loads weights from a SafeTensors bundle with optional key prefix (e.g. `""` or `"voc.w."`).
    ///
    /// # Errors
    /// Propagates tensor lookup or GPU copy errors.
    pub fn load_safetensors(&mut self, st: &SafeTensors<'_>, prefix: &str) -> Result<()> {
        let load = |p: &mut GpuParam<B>| -> Result<()> {
            let key = format!("{prefix}{}", p.name);
            let (_, data) = read_f32_tensor(st, &key)?;
            p.w.write_slice(&data)?;
            Ok(())
        };
        load(&mut self.sine_merge_w)?;
        load(&mut self.sine_merge_b)?;
        let (_, mw) = read_f32_tensor(st, &format!("{prefix}{}", self.sine_merge_w.name))?;
        self.host_merge_w.copy_from_slice(&mw[..N_HARMONICS]);
        let (_, mb) = read_f32_tensor(st, &format!("{prefix}{}", self.sine_merge_b.name))?;
        self.host_merge_b = mb[0];
        load(&mut self.conv_pre_w)?;
        load(&mut self.conv_pre_b)?;
        for i in 0..3 {
            load(&mut self.ups_w[i])?;
            load(&mut self.ups_b[i])?;
            load(&mut self.noise_w[i])?;
            load(&mut self.noise_b[i])?;
            for rb in &mut self.resblocks[i] {
                for li in 0..RES_DILATIONS.len() {
                    load(&mut rb.acts1[li])?;
                    load(&mut rb.convs1_w[li])?;
                    load(&mut rb.convs1_b[li])?;
                    load(&mut rb.acts2[li])?;
                    load(&mut rb.convs2_w[li])?;
                    load(&mut rb.convs2_b[li])?;
                }
            }
        }
        load(&mut self.act_post)?;
        load(&mut self.conv_post_w)?;
        load(&mut self.conv_post_b)?;
        Ok(())
    }

    /// Returns all trainable parameter references (excluding fixed `sine_gen.merge` mixer).
    pub fn params(&self) -> Vec<&GpuParam<B>> {
        let mut v = vec![&self.conv_pre_w, &self.conv_pre_b];
        for i in 0..3 {
            v.push(&self.ups_w[i]);
            v.push(&self.ups_b[i]);
            v.push(&self.noise_w[i]);
            v.push(&self.noise_b[i]);
            for rb in &self.resblocks[i] {
                for li in 0..RES_DILATIONS.len() {
                    v.push(&rb.acts1[li]);
                    v.push(&rb.convs1_w[li]);
                    v.push(&rb.convs1_b[li]);
                    v.push(&rb.acts2[li]);
                    v.push(&rb.convs2_w[li]);
                    v.push(&rb.convs2_b[li]);
                }
            }
        }
        v.push(&self.act_post);
        v.push(&self.conv_post_w);
        v.push(&self.conv_post_b);
        v
    }

    /// Returns all parameters including `sine_gen.merge` for strict PyTorch checkpoint saving.
    pub fn all_checkpoint_params(&self) -> Vec<&GpuParam<B>> {
        let mut v = vec![&self.sine_merge_w, &self.sine_merge_b];
        v.extend(self.params());
        v
    }

    /// Mutable list of trainable parameters for optimizer stepping.
    pub fn params_mut(&mut self) -> Vec<&mut GpuParam<B>> {
        let mut v = vec![&mut self.conv_pre_w, &mut self.conv_pre_b];
        for (((uw, ub), (nw, nb)), rbs) in self
            .ups_w
            .iter_mut()
            .zip(self.ups_b.iter_mut())
            .zip(self.noise_w.iter_mut().zip(self.noise_b.iter_mut()))
            .zip(self.resblocks.iter_mut())
        {
            v.push(uw);
            v.push(ub);
            v.push(nw);
            v.push(nb);
            for rb in rbs.iter_mut() {
                for (((((a1, c1w), c1b), a2), c2w), c2b) in rb
                    .acts1
                    .iter_mut()
                    .zip(rb.convs1_w.iter_mut())
                    .zip(rb.convs1_b.iter_mut())
                    .zip(rb.acts2.iter_mut())
                    .zip(rb.convs2_w.iter_mut())
                    .zip(rb.convs2_b.iter_mut())
                {
                    v.push(a1);
                    v.push(c1w);
                    v.push(c1b);
                    v.push(a2);
                    v.push(c2w);
                    v.push(c2b);
                }
            }
        }
        v.push(&mut self.act_post);
        v.push(&mut self.conv_post_w);
        v.push(&mut self.conv_post_b);
        v
    }

    /// Total parameter count.
    pub fn num_params(&self) -> usize {
        self.all_checkpoint_params().iter().map(|p| p.len).sum()
    }

    /// Pre-allocates all GPU activation and gradient buffers for `(batch, t_len)`.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn alloc_workspace(
        &self,
        dev: &B,
        batch: usize,
        t_len: usize,
    ) -> Result<NsfVocWorkspace<B>> {
        let har_ch = GEN_NFREQ * 2;
        let t60 = t_len * 60;
        let wav_len = t_len * HOP;
        let mut max_col = batch * t_len * N_MEL * 7;
        let mut max_stage_elems = batch * t_len * self.c0;
        let mut stages = Vec::with_capacity(3);
        let mut cur_t = t_len;
        let mut cur_c = self.c0;

        for (&(s, k, _p), &(hk, _hs, _hp)) in UP_CFGS.iter().zip(HAR_CFGS.iter()) {
            let next_t = cur_t * s;
            let next_c = cur_c / 2;
            max_col = max_col
                .max(batch * cur_t * next_c * k)
                .max(batch * next_t * har_ch * hk)
                .max(batch * next_t * next_c * 11);
            let st_elems = batch * next_t * next_c;
            max_stage_elems = max_stage_elems.max(st_elems);
            let mut rbs = Vec::with_capacity(RES_KERNELS.len());
            for _ in RES_KERNELS {
                let mut x_in = Vec::new();
                let mut a1_out = Vec::new();
                let mut c1_out = Vec::new();
                let mut a2_out = Vec::new();
                for _ in RES_DILATIONS {
                    x_in.push(dev_buf(dev, st_elems)?);
                    a1_out.push(dev_buf(dev, st_elems)?);
                    c1_out.push(dev_buf(dev, st_elems)?);
                    a2_out.push(dev_buf(dev, st_elems)?);
                }
                rbs.push(ResBlockCache {
                    x_in,
                    a1_out,
                    c1_out,
                    a2_out,
                    out: dev_buf(dev, st_elems)?,
                });
            }
            stages.push(StageCache {
                t_in: cur_t,
                t_out: next_t,
                c_in: cur_c,
                c_out: next_c,
                lrelu_out: dev_buf(dev, batch * cur_t * cur_c)?,
                up_out: dev_buf(dev, st_elems)?,
                noise_out: dev_buf(dev, st_elems)?,
                stage_in: dev_buf(dev, st_elems)?,
                rbs,
                stage_out: dev_buf(dev, st_elems)?,
            });
            cur_t = next_t;
            cur_c = next_c;
        }
        max_col = max_col.max(batch * t60 * cur_c * 7);

        let ones = vec![1.0f32; batch * t_len * N_MEL];
        Ok(NsfVocWorkspace {
            batch,
            t_len,
            x_norm_in: dev.buffer_from_slice(&vec![0.0f32; (batch * t_len * N_MEL).max(1)])?,
            har_spec: dev.buffer_from_slice(&vec![0.0f32; (batch * t60 * har_ch).max(1)])?,
            ones_buf: dev.buffer_from_slice(&ones)?,
            pre_out: dev_buf(dev, batch * t_len * self.c0)?,
            stages,
            act_post_out: dev_buf(dev, batch * t60 * cur_c)?,
            post_out: dev_buf(dev, batch * t60 * har_ch)?,
            spec_t60: dev_buf(dev, batch * t60 * har_ch)?,
            spec_pad: dev_buf(dev, batch * (t60 + 1) * har_ch)?,
            istft_frames: dev_buf(dev, batch * (t60 + 1) * GEN_NFFT)?,
            wav_out: dev.buffer_from_slice(&vec![0.0f32; (batch * wav_len).max(1)])?,
            col_scratch: dev_buf(dev, max_col)?,
            d_spec_pad: dev_buf(dev, batch * (t60 + 1) * har_ch)?,
            d_spec_t60: dev_buf(dev, batch * t60 * har_ch)?,
            d_post: dev_buf(dev, batch * t60 * har_ch)?,
            d_act_post: dev_buf(dev, batch * t60 * cur_c)?,
            d_stage_a: dev_buf(dev, max_stage_elems)?,
            d_stage_b: dev_buf(dev, max_stage_elems)?,
            d_rb_cur: dev_buf(dev, max_stage_elems)?,
            d_rb_tmp1: dev_buf(dev, max_stage_elems)?,
            d_rb_tmp2: dev_buf(dev, max_stage_elems)?,
        })
    }

    fn istft_params(&self, batch: usize, t_len: usize) -> StftParams {
        let t60 = t_len * 60;
        StftParams {
            batch: batch as u32,
            wav_len: (t_len * HOP) as u32,
            n_fft: GEN_NFFT as u32,
            hop: GEN_HOP as u32,
            n_frames: (t60 + 1) as u32,
            n_freq: GEN_NFREQ as u32,
            log2_n: GEN_NFFT.trailing_zeros(),
            center: 1,
        }
    }

    /// Encodes `(mel + 5.0) / 4.0` normalization directly on GPU followed by full forward pass.
    /// Expects `ws.har_spec` to already contain `[B, 60*T, 34]`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_forward_from_mel<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        mel: B::View<'_>,
        ws: &NsfVocWorkspace<B>,
    ) -> Result<()> {
        let n_mel_elems = ws.batch * ws.t_len * N_MEL;
        audio.axpby(
            enc,
            mel,
            ws.ones_buf.view(),
            ws.x_norm_in.view(),
            n_mel_elems,
            0.25,
            1.25,
        )?;
        self.encode_forward_normed(enc, audio, ws)
    }

    /// Encodes full forward pass assuming `ws.x_norm_in` and `ws.har_spec` are populated.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_forward_normed<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        ws: &NsfVocWorkspace<B>,
    ) -> Result<()> {
        let b = ws.batch;
        let t = ws.t_len;
        let t60 = t * 60;
        let har_ch = GEN_NFREQ * 2;

        // 1. conv_pre: Conv1d(80 -> c0, k=7, p=3)
        let p_pre = Im2Col1dParams {
            batch: b as u32,
            t_in: t as u32,
            c_in: N_MEL as u32,
            kernel_size: 7,
            stride: 1,
            pad: 3,
            dilation: 1,
            t_out: t as u32,
        };
        audio.im2col_1d(enc, ws.x_norm_in.view(), ws.col_scratch.view(), p_pre)?;
        audio.gemm_nt(
            enc,
            ws.col_scratch.view(),
            self.conv_pre_w.w.view(),
            self.conv_pre_b.w.view(),
            ws.pre_out.view(),
            b * t,
            N_MEL * 7,
            self.c0,
            true,
            1.0,
            0.0,
        )?;

        // 2. 3 Upsampling + Harmonic Injection + 3x SnakeResBlock stages
        for si in 0..3 {
            let st = &ws.stages[si];
            let (up_s, up_k, up_p) = UP_CFGS[si];
            let (hk, hs, hp) = HAR_CFGS[si];
            let x_prev = if si == 0 {
                ws.pre_out.view()
            } else {
                ws.stages[si - 1].stage_out.view()
            };
            audio.leaky_relu_fwd(
                enc,
                x_prev,
                st.lrelu_out.view(),
                b * st.t_in * st.c_in,
                LEAKY_SLOPE,
            )?;
            audio.conv_transpose_1d_fwd(
                enc,
                st.lrelu_out.view(),
                self.ups_w[si].w.view(),
                self.ups_b[si].w.view(),
                ws.col_scratch.view(),
                st.up_out.view(),
                b,
                st.t_in,
                st.c_in,
                st.c_out,
                up_k,
                up_s,
                up_p,
            )?;
            let p_har = Im2Col1dParams {
                batch: b as u32,
                t_in: t60 as u32,
                c_in: har_ch as u32,
                kernel_size: hk as u32,
                stride: hs as u32,
                pad: hp as u32,
                dilation: 1,
                t_out: st.t_out as u32,
            };
            audio.im2col_1d(enc, ws.har_spec.view(), ws.col_scratch.view(), p_har)?;
            audio.gemm_nt(
                enc,
                ws.col_scratch.view(),
                self.noise_w[si].w.view(),
                self.noise_b[si].w.view(),
                st.noise_out.view(),
                b * st.t_out,
                har_ch * hk,
                st.c_out,
                true,
                1.0,
                0.0,
            )?;
            let st_elems = b * st.t_out * st.c_out;
            audio.axpby(
                enc,
                st.up_out.view(),
                st.noise_out.view(),
                st.stage_in.view(),
                st_elems,
                1.0,
                1.0,
            )?;

            // 3 parallel SnakeResBlocks averaged (/ 3.0)
            let inv_nrb = 1.0 / RES_KERNELS.len() as f32;
            for (ri, rb) in self.resblocks[si].iter().enumerate() {
                let rbc = &st.rbs[ri];
                for (li, &dil) in RES_DILATIONS.iter().enumerate() {
                    // Copy input snapshot for residual + Snake backward
                    let src_x = if li == 0 {
                        st.stage_in.view()
                    } else {
                        rbc.out.view()
                    };
                    audio.axpby(enc, src_x, src_x, rbc.x_in[li].view(), st_elems, 1.0, 0.0)?;
                    audio.snake1d_fwd(
                        enc,
                        rbc.x_in[li].view(),
                        rb.acts1[li].w.view(),
                        rbc.a1_out[li].view(),
                        b * st.t_out,
                        st.c_out,
                        SNAKE_CLAMP,
                    )?;
                    let pad1 = (rb.k * dil - dil) / 2;
                    let p_c1 = Im2Col1dParams {
                        batch: b as u32,
                        t_in: st.t_out as u32,
                        c_in: st.c_out as u32,
                        kernel_size: rb.k as u32,
                        stride: 1,
                        pad: pad1 as u32,
                        dilation: dil as u32,
                        t_out: st.t_out as u32,
                    };
                    audio.im2col_1d(enc, rbc.a1_out[li].view(), ws.col_scratch.view(), p_c1)?;
                    audio.gemm_nt(
                        enc,
                        ws.col_scratch.view(),
                        rb.convs1_w[li].w.view(),
                        rb.convs1_b[li].w.view(),
                        rbc.c1_out[li].view(),
                        b * st.t_out,
                        st.c_out * rb.k,
                        st.c_out,
                        true,
                        1.0,
                        0.0,
                    )?;
                    audio.snake1d_fwd(
                        enc,
                        rbc.c1_out[li].view(),
                        rb.acts2[li].w.view(),
                        rbc.a2_out[li].view(),
                        b * st.t_out,
                        st.c_out,
                        SNAKE_CLAMP,
                    )?;
                    let pad2 = (rb.k - 1) / 2;
                    let p_c2 = Im2Col1dParams {
                        batch: b as u32,
                        t_in: st.t_out as u32,
                        c_in: st.c_out as u32,
                        kernel_size: rb.k as u32,
                        stride: 1,
                        pad: pad2 as u32,
                        dilation: 1,
                        t_out: st.t_out as u32,
                    };
                    audio.im2col_1d(enc, rbc.a2_out[li].view(), ws.col_scratch.view(), p_c2)?;
                    // Copy residual into rbc.out and accumulate c2 directly (beta = 1.0)!
                    audio.axpby(
                        enc,
                        rbc.x_in[li].view(),
                        rbc.x_in[li].view(),
                        rbc.out.view(),
                        st_elems,
                        1.0,
                        0.0,
                    )?;
                    audio.gemm_nt(
                        enc,
                        ws.col_scratch.view(),
                        rb.convs2_w[li].w.view(),
                        rb.convs2_b[li].w.view(),
                        rbc.out.view(),
                        b * st.t_out,
                        st.c_out * rb.k,
                        st.c_out,
                        true,
                        1.0,
                        1.0,
                    )?;
                }
                let acc_beta = if ri == 0 { 0.0 } else { 1.0 };
                audio.axpby(
                    enc,
                    st.stage_out.view(),
                    rbc.out.view(),
                    st.stage_out.view(),
                    st_elems,
                    acc_beta,
                    inv_nrb,
                )?;
            }
        }

        // 3. act_post -> conv_post -> vocos_head -> replicate-pad last frame -> iSTFT(32, 5)
        let last_st = &ws.stages[2];
        audio.snake1d_fwd(
            enc,
            last_st.stage_out.view(),
            self.act_post.w.view(),
            ws.act_post_out.view(),
            b * t60,
            last_st.c_out,
            SNAKE_CLAMP,
        )?;
        let p_post = Im2Col1dParams {
            batch: b as u32,
            t_in: t60 as u32,
            c_in: last_st.c_out as u32,
            kernel_size: 7,
            stride: 1,
            pad: 3,
            dilation: 1,
            t_out: t60 as u32,
        };
        audio.im2col_1d(enc, ws.act_post_out.view(), ws.col_scratch.view(), p_post)?;
        audio.gemm_nt(
            enc,
            ws.col_scratch.view(),
            self.conv_post_w.w.view(),
            self.conv_post_b.w.view(),
            ws.post_out.view(),
            b * t60,
            last_st.c_out * 7,
            har_ch,
            true,
            1.0,
            0.0,
        )?;
        let vp = VocosHeadParams {
            batch: b as u32,
            t_len: t60 as u32,
            n_freq: GEN_NFREQ as u32,
            min_log: -10.0,
            max_log: 5.5,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        audio.vocos_head_fwd(enc, ws.post_out.view(), ws.spec_t60.view(), vp)?;
        audio.pad_last_frame_fwd(enc, ws.spec_t60.view(), ws.spec_pad.view(), b, t60, har_ch)?;
        let sp = self.istft_params(b, t);
        audio.istft_fwd(
            enc,
            ws.spec_pad.view(),
            self.win.view(),
            ws.istft_frames.view(),
            ws.wav_out.view(),
            sp,
        )?;
        Ok(())
    }

    /// Encodes the exact backward pass from `d_wav [B, T*300]` into all trainable parameter grads.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_backward<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        d_wav: B::View<'_>,
        ws: &NsfVocWorkspace<B>,
    ) -> Result<()> {
        let b = ws.batch;
        let t = ws.t_len;
        let t60 = t * 60;
        let har_ch = GEN_NFREQ * 2;
        let last_c = ws.stages[2].c_out;

        // 1. iSTFT bwd -> pad_last_frame bwd -> vocos_head bwd
        let sp = self.istft_params(b, t);
        audio.istft_bwd(enc, d_wav, self.win.view(), ws.d_spec_pad.view(), sp)?;
        audio.pad_last_frame_bwd(
            enc,
            ws.d_spec_pad.view(),
            ws.d_spec_t60.view(),
            b,
            t60,
            har_ch,
        )?;
        let vp = VocosHeadParams {
            batch: b as u32,
            t_len: t60 as u32,
            n_freq: GEN_NFREQ as u32,
            min_log: -10.0,
            max_log: 5.5,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        audio.vocos_head_bwd(
            enc,
            ws.post_out.view(),
            ws.d_spec_t60.view(),
            ws.d_post.view(),
            vp,
        )?;

        // 2. conv_post bwd -> act_post (Snake1d) bwd -> d_stage_a
        let p_post = Im2Col1dParams {
            batch: b as u32,
            t_in: t60 as u32,
            c_in: last_c as u32,
            kernel_size: 7,
            stride: 1,
            pad: 3,
            dilation: 1,
            t_out: t60 as u32,
        };
        audio.im2col_1d(enc, ws.act_post_out.view(), ws.col_scratch.view(), p_post)?;
        audio.gemm_tn(
            enc,
            ws.d_post.view(),
            ws.col_scratch.view(),
            self.conv_post_w.g.view(),
            har_ch,
            b * t60,
            last_c * 7,
            1.0,
            1.0,
        )?;
        audio.bias_bwd(
            enc,
            ws.d_post.view(),
            self.conv_post_b.g.view(),
            b * t60,
            har_ch,
            1.0,
        )?;
        audio.gemm_nn(
            enc,
            ws.d_post.view(),
            self.conv_post_w.w.view(),
            ws.col_scratch.view(),
            b * t60,
            har_ch,
            last_c * 7,
            1.0,
            0.0,
        )?;
        audio.col2im_1d(enc, ws.col_scratch.view(), ws.d_act_post.view(), p_post)?;
        audio.snake1d_bwd(
            enc,
            ws.stages[2].stage_out.view(),
            self.act_post.w.view(),
            ws.d_act_post.view(),
            ws.d_stage_a.view(),
            self.act_post.g.view(),
            b * t60,
            last_c,
            SNAKE_CLAMP,
            0.0,
            1.0,
        )?;

        // 3. Reverse through stages 2 -> 1 -> 0 (d_stage_a holds gradient wrt current stage output)
        let inv_nrb = 1.0 / RES_KERNELS.len() as f32;

        for si in (0..3).rev() {
            let st = &ws.stages[si];
            let st_elems = b * st.t_out * st.c_out;
            let (d_out_view, d_stage_in_view) = (ws.d_stage_a.view(), ws.d_stage_b.view());

            // Backprop through 3 parallel SnakeResBlocks and sum into d_stage_in_view
            for (ri, rb) in self.resblocks[si].iter().enumerate() {
                let rbc = &st.rbs[ri];
                audio.axpby(
                    enc,
                    d_out_view,
                    d_out_view,
                    ws.d_rb_cur.view(),
                    st_elems,
                    inv_nrb,
                    0.0,
                )?;
                for (li, &dil) in RES_DILATIONS.iter().enumerate().rev() {
                    let pad2 = (rb.k - 1) / 2;
                    let p_c2 = Im2Col1dParams {
                        batch: b as u32,
                        t_in: st.t_out as u32,
                        c_in: st.c_out as u32,
                        kernel_size: rb.k as u32,
                        stride: 1,
                        pad: pad2 as u32,
                        dilation: 1,
                        t_out: st.t_out as u32,
                    };
                    // conv2 bwd: d_a2 -> ws.d_rb_tmp1
                    audio.im2col_1d(enc, rbc.a2_out[li].view(), ws.col_scratch.view(), p_c2)?;
                    audio.gemm_tn(
                        enc,
                        ws.d_rb_cur.view(),
                        ws.col_scratch.view(),
                        rb.convs2_w[li].g.view(),
                        st.c_out,
                        b * st.t_out,
                        st.c_out * rb.k,
                        1.0,
                        1.0,
                    )?;
                    audio.bias_bwd(
                        enc,
                        ws.d_rb_cur.view(),
                        rb.convs2_b[li].g.view(),
                        b * st.t_out,
                        st.c_out,
                        1.0,
                    )?;
                    audio.gemm_nn(
                        enc,
                        ws.d_rb_cur.view(),
                        rb.convs2_w[li].w.view(),
                        ws.col_scratch.view(),
                        b * st.t_out,
                        st.c_out,
                        st.c_out * rb.k,
                        1.0,
                        0.0,
                    )?;
                    audio.col2im_1d(enc, ws.col_scratch.view(), ws.d_rb_tmp1.view(), p_c2)?;

                    // snake2 bwd: d_c1 -> ws.d_rb_tmp2
                    audio.snake1d_bwd(
                        enc,
                        rbc.c1_out[li].view(),
                        rb.acts2[li].w.view(),
                        ws.d_rb_tmp1.view(),
                        ws.d_rb_tmp2.view(),
                        rb.acts2[li].g.view(),
                        b * st.t_out,
                        st.c_out,
                        SNAKE_CLAMP,
                        0.0,
                        1.0,
                    )?;

                    // conv1 bwd: d_a1 -> ws.d_rb_tmp1
                    let pad1 = (rb.k * dil - dil) / 2;
                    let p_c1 = Im2Col1dParams {
                        batch: b as u32,
                        t_in: st.t_out as u32,
                        c_in: st.c_out as u32,
                        kernel_size: rb.k as u32,
                        stride: 1,
                        pad: pad1 as u32,
                        dilation: dil as u32,
                        t_out: st.t_out as u32,
                    };
                    audio.im2col_1d(enc, rbc.a1_out[li].view(), ws.col_scratch.view(), p_c1)?;
                    audio.gemm_tn(
                        enc,
                        ws.d_rb_tmp2.view(),
                        ws.col_scratch.view(),
                        rb.convs1_w[li].g.view(),
                        st.c_out,
                        b * st.t_out,
                        st.c_out * rb.k,
                        1.0,
                        1.0,
                    )?;
                    audio.bias_bwd(
                        enc,
                        ws.d_rb_tmp2.view(),
                        rb.convs1_b[li].g.view(),
                        b * st.t_out,
                        st.c_out,
                        1.0,
                    )?;
                    audio.gemm_nn(
                        enc,
                        ws.d_rb_tmp2.view(),
                        rb.convs1_w[li].w.view(),
                        ws.col_scratch.view(),
                        b * st.t_out,
                        st.c_out,
                        st.c_out * rb.k,
                        1.0,
                        0.0,
                    )?;
                    audio.col2im_1d(enc, ws.col_scratch.view(), ws.d_rb_tmp1.view(), p_c1)?;

                    // snake1 bwd accumulated directly onto residual ws.d_rb_cur (beta_dx = 1.0)!
                    audio.snake1d_bwd(
                        enc,
                        rbc.x_in[li].view(),
                        rb.acts1[li].w.view(),
                        ws.d_rb_tmp1.view(),
                        ws.d_rb_cur.view(),
                        rb.acts1[li].g.view(),
                        b * st.t_out,
                        st.c_out,
                        SNAKE_CLAMP,
                        1.0,
                        1.0,
                    )?;
                }
                let acc_beta = if ri == 0 { 0.0 } else { 1.0 };
                audio.axpby(
                    enc,
                    d_stage_in_view,
                    ws.d_rb_cur.view(),
                    d_stage_in_view,
                    st_elems,
                    acc_beta,
                    1.0,
                )?;
            }

            // noise_conv[si] weight/bias grads from d_stage_in_view
            let (hk, hs, hp) = HAR_CFGS[si];
            let p_har = Im2Col1dParams {
                batch: b as u32,
                t_in: t60 as u32,
                c_in: har_ch as u32,
                kernel_size: hk as u32,
                stride: hs as u32,
                pad: hp as u32,
                dilation: 1,
                t_out: st.t_out as u32,
            };
            audio.im2col_1d(enc, ws.har_spec.view(), ws.col_scratch.view(), p_har)?;
            audio.gemm_tn(
                enc,
                d_stage_in_view,
                ws.col_scratch.view(),
                self.noise_w[si].g.view(),
                st.c_out,
                b * st.t_out,
                har_ch * hk,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                enc,
                d_stage_in_view,
                self.noise_b[si].g.view(),
                b * st.t_out,
                st.c_out,
                1.0,
            )?;

            // ups[si] ConvTranspose1d bwd -> d_lrelu (into ws.d_rb_cur) -> leaky_relu bwd ->
            // d_out_view
            let (up_s, up_k, up_p) = UP_CFGS[si];
            audio.conv_transpose_1d_bwd(
                enc,
                st.lrelu_out.view(),
                self.ups_w[si].w.view(),
                d_stage_in_view,
                ws.col_scratch.view(),
                ws.d_rb_cur.view(),
                self.ups_w[si].g.view(),
                self.ups_b[si].g.view(),
                b,
                st.t_in,
                st.c_in,
                st.c_out,
                up_k,
                up_s,
                up_p,
                0.0,
                1.0,
            )?;
            let x_prev = if si == 0 {
                ws.pre_out.view()
            } else {
                ws.stages[si - 1].stage_out.view()
            };
            // Write d(x_prev) into d_out_view so d_in_a stays unchanged for next iteration!
            audio.leaky_relu_bwd(
                enc,
                x_prev,
                ws.d_rb_cur.view(),
                d_out_view,
                b * st.t_in * st.c_in,
                LEAKY_SLOPE,
            )?;
            // Notice: d(x_prev) is now in d_out_view (d_stage_a), ready for si - 1!
        }

        // 4. conv_pre bwd (d(pre_out) sits in d_stage_a)
        let p_pre = Im2Col1dParams {
            batch: b as u32,
            t_in: t as u32,
            c_in: N_MEL as u32,
            kernel_size: 7,
            stride: 1,
            pad: 3,
            dilation: 1,
            t_out: t as u32,
        };
        audio.im2col_1d(enc, ws.x_norm_in.view(), ws.col_scratch.view(), p_pre)?;
        audio.gemm_tn(
            enc,
            ws.d_stage_a.view(),
            ws.col_scratch.view(),
            self.conv_pre_w.g.view(),
            self.c0,
            b * t,
            N_MEL * 7,
            1.0,
            1.0,
        )?;
        audio.bias_bwd(
            enc,
            ws.d_stage_a.view(),
            self.conv_pre_b.g.view(),
            b * t,
            self.c0,
            1.0,
        )?;
        Ok(())
    }

    /// Synthesizes a single utterance waveform `[T * 300]` from host `(mel [T*80], f0 [T])`
    /// in deterministic eval mode (Gate-1 Oracle / production inference).
    ///
    /// # Errors
    /// Propagates GPU allocation or dispatch errors.
    pub fn infer_single(
        &self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        mel_t_by_80: &[f32],
        f0: &[f32],
    ) -> Result<Vec<f32>> {
        let t_len = f0.len();
        let mut ws = self.alloc_workspace(dev, 1, t_len)?;
        let x_norm: Vec<f32> = mel_t_by_80.iter().map(|&v| (v + 5.0) * 0.25).collect();
        let mut rng = StdRng::seed_from_u64(0);
        let har = compute_har_spec_host(
            f0,
            1,
            t_len,
            &self.host_merge_w,
            self.host_merge_b,
            false,
            &mut rng,
        );
        ws.x_norm_in.write_slice(&x_norm)?;
        ws.har_spec.write_slice(&har)?;
        let mut enc = dev.begin_batch()?;
        self.encode_forward_normed(&mut enc, audio, &ws)?;
        enc.commit_and_wait()?;
        let mut wav: Vec<f32> = ws.wav_out.to_vec()?;
        for s in &mut wav {
            *s = s.clamp(-0.995, 0.995);
        }
        Ok(wav)
    }
}

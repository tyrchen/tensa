//! Pure-Rust GPU `CombinedDisc` (HiFi-GAN MPD `[2,3,5,7,11]` + MRD `(512,1024,2048)`) with
//! WeightNorm 2D convolutions, Hinge GAN loss, and Feature Matching (`clade:RFC-146`,
//! `clade:DES-481`).
//!
//! 100% architecturally and numerically isomorphic to `train_tierc.py::CombinedDisc`, executing
//! both Discriminator (D) and Generator (G: adversarial + 37-layer feature matching) steps in
//! zero-sync pre-allocated GPU command buffers.
#![forbid(unsafe_code)]

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::SafeTensors;
use tensa_core::{Backend, DeviceBuffer, KernelEncoder, Placement};
use tensa_ops::{ImplicitConv2dParams, Pad1dParams, PowerSpecParams, SharedAudioOps};

use crate::{
    error::Result,
    param::{GpuParam, read_f32_tensor},
    spectral::hann_window,
};

const MRD_CFGS: [(usize, usize); 3] = [(512, 128), (1024, 256), (2048, 512)];
const MPD_PERIODS: [usize; 5] = [2, 3, 5, 7, 11];
const LEAKY_SLOPE: f32 = 0.1;

/// Static geometry of one 2D WeightNorm convolution layer.
#[derive(Debug, Clone, Copy)]
struct Conv2dSpec {
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    has_act: bool,
}

impl Conv2dSpec {
    const fn out_hw(self, h_in: usize, w_in: usize) -> (usize, usize) {
        let h_out = (h_in + 2 * self.ph - self.kh) / self.sh + 1;
        let w_out = (w_in + 2 * self.pw - self.kw) / self.sw + 1;
        (h_out, w_out)
    }

    const fn fan_in(self) -> usize {
        self.c_in * self.kh * self.kw
    }
}

/// One WeightNorm 2D convolution layer (`w = g * v / ||v||_2`).
#[derive(Debug)]
struct WnConv2d<B: Backend> {
    spec: Conv2dSpec,
    /// Direction tensor `original1 [c_out, c_in, kh, kw]`.
    v: GpuParam<B>,
    /// Magnitude vector `original0 [c_out, 1, 1, 1]`.
    g: GpuParam<B>,
    /// Bias `[c_out]`.
    b: GpuParam<B>,
    /// Effective normalized weight `[c_out, fan_in]`.
    w_eff: B::Buffer,
    /// Temporary `d_w_eff`, `d_v`, `d_g`, `d_b` for multi-pass accumulation (D real + fake).
    dw_eff: B::Buffer,
    dv_tmp: B::Buffer,
    dg_tmp: B::Buffer,
    db_tmp: B::Buffer,
}

impl<B: Backend> WnConv2d<B> {
    fn new(dev: &B, prefix: &str, spec: Conv2dSpec, rng: &mut StdRng) -> Result<Self> {
        let fan_in = spec.fan_in();
        let bound = (1.0 / fan_in as f32).sqrt();
        let v_init: Vec<f32> = (0..spec.c_out * fan_in)
            .map(|_| rng.random_range(-bound..bound))
            .collect();
        let mut g_init = Vec::with_capacity(spec.c_out);
        for o in 0..spec.c_out {
            let mut s = 0.0f32;
            for k in 0..fan_in {
                let x = v_init[o * fan_in + k];
                s += x * x;
            }
            g_init.push(s.sqrt().max(1e-6));
        }
        let b_init = vec![0.0f32; spec.c_out];
        let dev_f32 =
            |n: usize| dev.alloc_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Device);
        Ok(Self {
            spec,
            v: GpuParam::new(
                dev,
                format!("{prefix}.parametrizations.weight.original1"),
                vec![spec.c_out, spec.c_in, spec.kh, spec.kw],
                &v_init,
                true,
            )?,
            g: GpuParam::new(
                dev,
                format!("{prefix}.parametrizations.weight.original0"),
                vec![spec.c_out, 1, 1, 1],
                &g_init,
                false,
            )?,
            b: GpuParam::new(
                dev,
                format!("{prefix}.bias"),
                vec![spec.c_out],
                &b_init,
                false,
            )?,
            w_eff: dev_f32(spec.c_out * fan_in)?,
            dw_eff: dev_f32(spec.c_out * fan_in)?,
            dv_tmp: dev_f32(spec.c_out * fan_in)?,
            dg_tmp: dev_f32(spec.c_out)?,
            db_tmp: dev_f32(spec.c_out)?,
        })
    }

    fn params(&self) -> [&GpuParam<B>; 3] {
        [&self.v, &self.g, &self.b]
    }

    fn params_mut(&mut self) -> [&mut GpuParam<B>; 3] {
        [&mut self.v, &mut self.g, &mut self.b]
    }
}

/// Pre-allocated activation & gradient buffers for one [`WnConv2d`] layer (zero `im2col`, zero
/// `d_col`, zero `d_y_nhwc`!).
struct Conv2dScratch<B: Backend> {
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    y_nchw: B::Buffer,
    act_nchw: B::Buffer,
    d_act_nchw: B::Buffer,
    d_y_nchw: B::Buffer,
}

impl<B: Backend> Conv2dScratch<B> {
    fn new(dev: &B, spec: Conv2dSpec, batch: usize, h_in: usize, w_in: usize) -> Result<Self> {
        let (h_out, w_out) = spec.out_hw(h_in, w_in);
        let out_bytes = (batch * h_out * w_out * spec.c_out).max(1) * std::mem::size_of::<f32>();
        let alloc = || dev.alloc_buffer(out_bytes, Placement::Device);
        Ok(Self {
            h_in,
            w_in,
            h_out,
            w_out,
            y_nchw: alloc()?,
            act_nchw: alloc()?,
            d_act_nchw: alloc()?,
            d_y_nchw: alloc()?,
        })
    }

    fn out_elems(&self, batch: usize, c_out: usize) -> usize {
        batch * c_out * self.h_out * self.w_out
    }
}

/// One Multi-Resolution STFT Discriminator (MRD).
struct MrdSub<B: Backend> {
    n_fft: usize,
    hop: usize,
    win: B::Buffer,
    layers: Vec<WnConv2d<B>>,
}

/// One Multi-Period Waveform Discriminator (MPD).
struct MpdSub<B: Backend> {
    period: usize,
    layers: Vec<WnConv2d<B>>,
}

struct MrdScratch<B: Backend> {
    n_frames: usize,
    n_freq: usize,
    spec: B::Buffer,
    x0: B::Buffer,
    d_x0: B::Buffer,
    d_spec: B::Buffer,
    bwd_frames: B::Buffer,
    d_wav: B::Buffer,
    layers: Vec<Conv2dScratch<B>>,
    elem_loss: B::Buffer,
}

struct MpdScratch<B: Backend> {
    out_len: usize,
    x0: B::Buffer,
    d_x0: B::Buffer,
    d_wav: B::Buffer,
    layers: Vec<Conv2dScratch<B>>,
    elem_loss: B::Buffer,
}

/// Pre-allocated GPU scratchpad for a fixed `(batch, wav_len)` pass of [`CombinedDisc`].
pub struct DiscWorkspace<B: Backend> {
    /// Batch size.
    pub batch: usize,
    /// Waveform sample length.
    pub wav_len: usize,
    mrd: Vec<MrdScratch<B>>,
    mpd: Vec<MpdScratch<B>>,
    /// Shared Split-K reduction scratch buffer reused across all 45 Conv2d layers.
    splitk_buf: B::Buffer,
    splitk_cap: usize,
    /// Scalar GPU loss accumulators: `[loss_d, loss_adv, loss_fm]`.
    pub loss_d: B::Buffer,
    /// Generator adversarial loss accumulator.
    pub loss_adv: B::Buffer,
    /// Generator feature matching loss accumulator.
    pub loss_fm: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for DiscWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscWorkspace")
            .field("batch", &self.batch)
            .field("wav_len", &self.wav_len)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> DiscWorkspace<B> {
    /// Reads the last discriminator hinge loss scalar.
    ///
    /// # Errors
    /// Propagates GPU readback errors.
    pub fn read_loss_d(&self) -> Result<f32> {
        Ok(self.loss_d.to_vec::<f32>()?[0])
    }

    /// Reads the last `(loss_adv, loss_fm)` generator GAN loss scalars.
    ///
    /// # Errors
    /// Propagates GPU readback errors.
    pub fn read_loss_g(&self) -> Result<(f32, f32)> {
        Ok((
            self.loss_adv.to_vec::<f32>()?[0],
            self.loss_fm.to_vec::<f32>()?[0],
        ))
    }
}

/// HiFi-GAN MPD `[2,3,5,7,11]` + MRD `(512,1024,2048)` composite discriminator on GPU.
pub struct CombinedDisc<B: Backend> {
    mrd: Vec<MrdSub<B>>,
    mpd: Vec<MpdSub<B>>,
    /// Use FP16-input / FP32-accumulate Implicit-GEMM Conv2d kernels (2x Apple NAX/SIMD rate).
    f16_acc: bool,
}

impl<B: Backend> std::fmt::Debug for CombinedDisc<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CombinedDisc")
            .field("n_mrd", &self.mrd.len())
            .field("n_mpd", &self.mpd.len())
            .field("f16_acc", &self.f16_acc)
            .finish_non_exhaustive()
    }
}

fn encode_conv_chain_fwd<'a, B: Backend, E: KernelEncoder<B>>(
    enc: &mut E,
    audio: &SharedAudioOps<B>,
    layers: &[WnConv2d<B>],
    scratches: &'a [Conv2dScratch<B>],
    x0: B::View<'a>,
    batch: usize,
    f16_acc: bool,
) -> Result<()> {
    for (i, (layer, sc)) in layers.iter().zip(scratches.iter()).enumerate() {
        let s = layer.spec;
        let x_in = if i == 0 {
            x0
        } else {
            scratches[i - 1].act_nchw.view()
        };
        audio.weight_norm_fwd(
            enc,
            layer.v.w.view(),
            layer.g.w.view(),
            layer.w_eff.view(),
            s.c_out,
            s.fan_in(),
            1e-12,
        )?;
        let icp = ImplicitConv2dParams {
            batch: batch as u32,
            c_in: s.c_in as u32,
            c_out: s.c_out as u32,
            h_in: sc.h_in as u32,
            w_in: sc.w_in as u32,
            kh: s.kh as u32,
            kw: s.kw as u32,
            sh: s.sh as u32,
            sw: s.sw as u32,
            ph: s.ph as u32,
            pw: s.pw as u32,
            h_out: sc.h_out as u32,
            w_out: sc.w_out as u32,
            splits: 1,
            has_act: u32::from(s.has_act),
            act_slope: LEAKY_SLOPE,
        };
        audio.conv2d_implicit_fwd_prec(
            enc,
            x_in,
            layer.w_eff.view(),
            layer.b.w.view(),
            sc.y_nchw.view(),
            sc.act_nchw.view(),
            icp,
            f16_acc,
        )?;
    }
    Ok(())
}

/// Backward through a `WnConv2d` chain using 100% Zero-Materialization Implicit-GEMM for both
/// `dw` (Split-K) and `dx` (zero `d_col` buffer, zero layout transposes!).
#[allow(clippy::too_many_arguments)]
fn encode_conv_chain_bwd<'a, B: Backend, E: KernelEncoder<B>>(
    enc: &mut E,
    audio: &SharedAudioOps<B>,
    layers: &[WnConv2d<B>],
    scratches: &'a [Conv2dScratch<B>],
    x0: B::View<'a>,
    fm_ref: Option<&[Conv2dScratch<B>]>,
    fm_scale: f32,
    batch: usize,
    update_weights: bool,
    grad_acc_beta: f32,
    d_x0: Option<B::View<'a>>,
    splitk_buf: B::View<'a>,
    splitk_cap: usize,
    f16_acc: bool,
) -> Result<()> {
    let n_layers = layers.len();
    for i in (0..n_layers).rev() {
        let layer = &layers[i];
        let sc = &scratches[i];
        let s = layer.spec;
        let rows = batch * sc.h_out * sc.w_out;
        let out_n = sc.out_elems(batch, s.c_out);

        if s.has_act {
            if let Some(ref_sc) = fm_ref
                && fm_scale > 0.0
            {
                let g_s = fm_scale / (out_n as f32);
                audio.l1_grad_acc(
                    enc,
                    sc.act_nchw.view(),
                    ref_sc[i].act_nchw.view(),
                    sc.d_act_nchw.view(),
                    out_n,
                    g_s,
                    1.0,
                )?;
            }
            audio.leaky_relu_bwd(
                enc,
                sc.y_nchw.view(),
                sc.d_act_nchw.view(),
                sc.d_y_nchw.view(),
                out_n,
                LEAKY_SLOPE,
            )?;
        }

        let icp_base = ImplicitConv2dParams {
            batch: batch as u32,
            c_in: s.c_in as u32,
            c_out: s.c_out as u32,
            h_in: sc.h_in as u32,
            w_in: sc.w_in as u32,
            kh: s.kh as u32,
            kw: s.kw as u32,
            sh: s.sh as u32,
            sw: s.sw as u32,
            ph: s.ph as u32,
            pw: s.pw as u32,
            h_out: sc.h_out as u32,
            w_out: sc.w_out as u32,
            splits: 1,
            has_act: 0,
            act_slope: 0.0,
        };

        if update_weights {
            let x_in = if i == 0 {
                x0
            } else {
                scratches[i - 1].act_nchw.view()
            };
            let mn = s.c_out * s.fan_in();
            let max_splits = splitk_cap.checked_div(mn).unwrap_or(1);
            let splits = (rows / 1024).clamp(1, 64).min(max_splits.max(1));
            let icp = ImplicitConv2dParams {
                splits: splits as u32,
                ..icp_base
            };
            audio.conv2d_implicit_bwd_dw_prec(
                enc,
                sc.d_y_nchw.view(),
                x_in,
                splitk_buf,
                layer.dw_eff.view(),
                icp,
                0.0,
                f16_acc,
            )?;
            let b_splits = (rows / 2048)
                .clamp(1, 64)
                .min((splitk_cap / s.c_out.max(1)).max(1));
            let icp_b = ImplicitConv2dParams {
                splits: b_splits as u32,
                ..icp_base
            };
            audio.bias_bwd_nchw_splitk(
                enc,
                sc.d_y_nchw.view(),
                splitk_buf,
                layer.db_tmp.view(),
                icp_b,
                0.0,
            )?;
            audio.weight_norm_bwd(
                enc,
                layer.v.w.view(),
                layer.g.w.view(),
                layer.dw_eff.view(),
                layer.dv_tmp.view(),
                layer.dg_tmp.view(),
                s.c_out,
                s.fan_in(),
                1e-12,
            )?;
            audio.axpby(
                enc,
                layer.v.g.view(),
                layer.dv_tmp.view(),
                layer.v.g.view(),
                layer.v.len,
                grad_acc_beta,
                1.0,
            )?;
            audio.axpby(
                enc,
                layer.g.g.view(),
                layer.dg_tmp.view(),
                layer.g.g.view(),
                layer.g.len,
                grad_acc_beta,
                1.0,
            )?;
            audio.axpby(
                enc,
                layer.b.g.view(),
                layer.db_tmp.view(),
                layer.b.g.view(),
                layer.b.len,
                grad_acc_beta,
                1.0,
            )?;
        }

        let need_dx = i > 0 || d_x0.is_some();
        if need_dx {
            let dx_dst = if i > 0 {
                scratches[i - 1].d_act_nchw.view()
            } else if let Some(dx0) = d_x0 {
                dx0
            } else {
                continue;
            };
            audio.conv2d_implicit_bwd_dx(
                enc,
                sc.d_y_nchw.view(),
                layer.w_eff.view(),
                dx_dst,
                icp_base,
                f16_acc,
            )?;
        }
    }
    Ok(())
}

impl<B: Backend> CombinedDisc<B> {
    /// Creates a freshly initialized [`CombinedDisc`] (`c_mrd=24, c_mpd=24`, matching
    /// `train_tierc.py`).
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, c_mrd: usize, c_mpd: usize, seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mrd_specs = [
            Conv2dSpec {
                c_in: 1,
                c_out: c_mrd,
                kh: 7,
                kw: 5,
                sh: 2,
                sw: 1,
                ph: 3,
                pw: 2,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mrd,
                c_out: c_mrd,
                kh: 7,
                kw: 5,
                sh: 2,
                sw: 1,
                ph: 3,
                pw: 2,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mrd,
                c_out: c_mrd * 2,
                kh: 7,
                kw: 5,
                sh: 2,
                sw: 1,
                ph: 3,
                pw: 2,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mrd * 2,
                c_out: c_mrd * 2,
                kh: 7,
                kw: 5,
                sh: 2,
                sw: 1,
                ph: 3,
                pw: 2,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mrd * 2,
                c_out: 1,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
                has_act: false,
            },
        ];
        let mut mrd = Vec::with_capacity(MRD_CFGS.len());
        for (mi, &(n_fft, hop)) in MRD_CFGS.iter().enumerate() {
            let mut layers = Vec::with_capacity(mrd_specs.len());
            for (li, &sp) in mrd_specs.iter().enumerate() {
                layers.push(WnConv2d::new(dev, &format!("mrd.{mi}.{li}"), sp, &mut rng)?);
            }
            mrd.push(MrdSub {
                n_fft,
                hop,
                win: dev.buffer_from_slice(&hann_window(n_fft))?,
                layers,
            });
        }

        let mpd_specs = [
            Conv2dSpec {
                c_in: 1,
                c_out: c_mpd,
                kh: 5,
                kw: 1,
                sh: 3,
                sw: 1,
                ph: 2,
                pw: 0,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mpd,
                c_out: c_mpd * 2,
                kh: 5,
                kw: 1,
                sh: 3,
                sw: 1,
                ph: 2,
                pw: 0,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mpd * 2,
                c_out: c_mpd * 4,
                kh: 5,
                kw: 1,
                sh: 3,
                sw: 1,
                ph: 2,
                pw: 0,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mpd * 4,
                c_out: c_mpd * 4,
                kh: 5,
                kw: 1,
                sh: 3,
                sw: 1,
                ph: 2,
                pw: 0,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mpd * 4,
                c_out: c_mpd * 4,
                kh: 3,
                kw: 1,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 0,
                has_act: true,
            },
            Conv2dSpec {
                c_in: c_mpd * 4,
                c_out: 1,
                kh: 3,
                kw: 1,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 0,
                has_act: false,
            },
        ];
        let mut mpd = Vec::with_capacity(MPD_PERIODS.len());
        for (pi, &period) in MPD_PERIODS.iter().enumerate() {
            let mut layers = Vec::with_capacity(mpd_specs.len());
            for (li, &sp) in mpd_specs.iter().enumerate() {
                let name = if li < 5 {
                    format!("mpd.{pi}.convs.{li}")
                } else {
                    format!("mpd.{pi}.post")
                };
                layers.push(WnConv2d::new(dev, &name, sp, &mut rng)?);
            }
            mpd.push(MpdSub { period, layers });
        }
        Ok(Self {
            mrd,
            mpd,
            f16_acc: false,
        })
    }

    /// Enables or disables FP16-input / FP32-accumulate mixed-precision Conv2d kernels.
    pub const fn set_f16_acc(&mut self, enabled: bool) {
        self.f16_acc = enabled;
    }

    /// Builder variant of [`Self::set_f16_acc`].
    #[must_use]
    pub const fn with_f16_acc(mut self, enabled: bool) -> Self {
        self.f16_acc = enabled;
        self
    }

    /// Returns total trainable parameter count across all MRD and MPD sub-discriminators.
    #[must_use]
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.len).sum()
    }

    /// Total number of sub-discriminator output heads (`8`).
    #[must_use]
    pub fn num_heads(&self) -> usize {
        self.mrd.len() + self.mpd.len()
    }

    /// Total number of hidden feature maps (`37`).
    #[must_use]
    pub fn num_fm_layers(&self) -> usize {
        let mrd_fm: usize = self.mrd.iter().map(|m| m.layers.len() - 1).sum();
        let mpd_fm: usize = self.mpd.iter().map(|m| m.layers.len() - 1).sum();
        mrd_fm + mpd_fm
    }

    /// Returns immutable references to all trainable parameters.
    #[must_use]
    pub fn params(&self) -> Vec<&GpuParam<B>> {
        let mut out = Vec::new();
        for m in &self.mrd {
            for l in &m.layers {
                out.extend(l.params());
            }
        }
        for m in &self.mpd {
            for l in &m.layers {
                out.extend(l.params());
            }
        }
        out
    }

    /// Returns mutable references to all trainable parameters.
    pub fn params_mut(&mut self) -> Vec<&mut GpuParam<B>> {
        let mut out = Vec::new();
        for m in &mut self.mrd {
            for l in &mut m.layers {
                out.extend(l.params_mut());
            }
        }
        for m in &mut self.mpd {
            for l in &mut m.layers {
                out.extend(l.params_mut());
            }
        }
        out
    }

    /// Loads all discriminator weights from a PyTorch-exported [`SafeTensors`] archive.
    ///
    /// # Errors
    /// Propagates missing tensor or shape mismatch errors.
    pub fn load_safetensors(&mut self, dev: &B, st: &SafeTensors<'_>, prefix: &str) -> Result<()> {
        for p in self.params_mut() {
            let key = format!("{prefix}{}", p.name);
            let (_, vals) = read_f32_tensor(st, &key)?;
            p.load_host(dev, &vals)?;
        }
        Ok(())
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
    ) -> Result<DiscWorkspace<B>> {
        let dev_f32 =
            |n: usize| dev.alloc_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Device);
        let host_scalar = || dev.buffer_from_slice(&[0.0f32]);
        let mut mrd_ws = Vec::with_capacity(self.mrd.len());
        for m in &self.mrd {
            let stft_p = SharedAudioOps::<B>::stft_params(batch, wav_len, m.n_fft, m.hop, true)?;
            let nf = stft_p.n_frames as usize;
            let n_freq = stft_p.n_freq as usize;
            let mut h = n_freq;
            let mut w = nf;
            let mut l_ws = Vec::with_capacity(m.layers.len());
            for l in &m.layers {
                let sc = Conv2dScratch::new(dev, l.spec, batch, h, w)?;
                h = sc.h_out;
                w = sc.w_out;
                l_ws.push(sc);
            }
            let last_n = batch * h * w;
            mrd_ws.push(MrdScratch {
                n_frames: nf,
                n_freq,
                spec: dev_f32(batch * nf * n_freq * 2)?,
                x0: dev_f32(batch * n_freq * nf)?,
                d_x0: dev_f32(batch * n_freq * nf)?,
                d_spec: dev_f32(batch * nf * n_freq * 2)?,
                bwd_frames: dev_f32(batch * nf * m.n_fft)?,
                d_wav: dev_f32(batch * wav_len)?,
                layers: l_ws,
                elem_loss: dev_f32(last_n)?,
            });
        }

        let mut mpd_ws = Vec::with_capacity(self.mpd.len());
        for m in &self.mpd {
            let out_len = wav_len.div_ceil(m.period) * m.period;
            let mut h = out_len / m.period;
            let mut w = m.period;
            let mut l_ws = Vec::with_capacity(m.layers.len());
            for l in &m.layers {
                let sc = Conv2dScratch::new(dev, l.spec, batch, h, w)?;
                h = sc.h_out;
                w = sc.w_out;
                l_ws.push(sc);
            }
            let last_n = batch * h * w;
            mpd_ws.push(MpdScratch {
                out_len,
                x0: dev_f32(batch * out_len)?,
                d_x0: dev_f32(batch * out_len)?,
                d_wav: dev_f32(batch * wav_len)?,
                layers: l_ws,
                elem_loss: dev_f32(last_n)?,
            });
        }

        // Max weight tensor size across all MRD/MPD layers is 96 * 480 = 46080 floats;
        // 64 splits = ~2.95M floats (~11.8 MB), reused sequentially by every layer.
        let max_mn = self
            .mrd
            .iter()
            .flat_map(|m| m.layers.iter())
            .chain(self.mpd.iter().flat_map(|m| m.layers.iter()))
            .map(|l| l.spec.c_out * l.spec.fan_in())
            .max()
            .unwrap_or(1024);
        let splitk_cap = max_mn * 64;

        Ok(DiscWorkspace {
            batch,
            wav_len,
            mrd: mrd_ws,
            mpd: mpd_ws,
            splitk_buf: dev_f32(splitk_cap)?,
            splitk_cap,
            loss_d: host_scalar()?,
            loss_adv: host_scalar()?,
            loss_fm: host_scalar()?,
        })
    }

    /// Encodes forward pass for all 3 MRDs + 5 MPDs into `ws`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    pub fn encode_forward<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav: B::View<'_>,
        ws: &DiscWorkspace<B>,
    ) -> Result<()> {
        for (m, s) in self.mrd.iter().zip(ws.mrd.iter()) {
            let stft_p =
                SharedAudioOps::<B>::stft_params(ws.batch, ws.wav_len, m.n_fft, m.hop, true)?;
            audio.stft_fwd(enc, wav, m.win.view(), s.spec.view(), stft_p)?;
            let pp = PowerSpecParams {
                batch: ws.batch as u32,
                n_frames: s.n_frames as u32,
                n_freq: s.n_freq as u32,
                eps: 1e-5,
                scale: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            audio.power_log_spec_fwd(enc, s.spec.view(), s.x0.view(), pp)?;
            encode_conv_chain_fwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                ws.batch,
                self.f16_acc,
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws.mpd.iter()) {
            let pp = Pad1dParams {
                batch: ws.batch as u32,
                wav_len: ws.wav_len as u32,
                out_len: s.out_len as u32,
                _pad0: 0,
            };
            audio.reflect_pad_1d_fwd(enc, wav, s.x0.view(), pp)?;
            encode_conv_chain_fwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                ws.batch,
                self.f16_acc,
            )?;
        }
        Ok(())
    }

    /// Encodes a full zero-sync Discriminator (D) step: Hinge loss on `wav_real` (+1) and
    /// `wav_fake` (-1), accumulating parameter gradients into `self.params().g`. Set
    /// `compute_scalars = true` only on logging steps to skip host-only scalar loss reductions.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_d_step<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        compute_scalars: bool,
    ) -> Result<()> {
        let n_heads = self.num_heads() as f32;
        self.encode_forward(enc, audio, wav_real, ws_real)?;
        self.encode_forward(enc, audio, wav_fake, ws_fake)?;

        // Zero loss_d accumulator via first reduction beta=0.0
        let mut first_red = true;
        // 1. Real pass (+1.0), overwrite grads (grad_acc_beta = 0.0)
        for (m, s) in self.mrd.iter().zip(ws_real.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                let b = if first_red { 0.0 } else { 1.0 };
                first_red = false;
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    b,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_real.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    1.0,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
            )?;
        }

        // 2. Fake pass (-1.0), accumulate grads onto real pass (grad_acc_beta = 1.0)
        for (m, s) in self.mrd.iter().zip(ws_fake.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                -1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    1.0,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_fake.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.hinge_disc(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                -1.0,
                1.0 / (n_heads * n as f32),
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    s.elem_loss.view(),
                    ws_real.loss_d.view(),
                    n,
                    1.0 / n_heads,
                    1.0,
                )?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
        }
        Ok(())
    }

    /// Encodes a full zero-sync Generator (G) adversarial + 37-layer Feature Matching pass,
    /// accumulating `adv_weight * d(loss_adv)/d(wav_fake) + fm_weight * d(loss_fm)/d(wav_fake)`
    /// into `d_wav_acc` (`d_wav_acc = acc_beta * d_wav_acc + d_wav_gan`).
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_g_step<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        d_wav_acc: B::View<'_>,
        adv_weight: f32,
        fm_weight: f32,
        acc_beta: f32,
        compute_scalars: bool,
    ) -> Result<()> {
        let n_heads = self.num_heads() as f32;
        let n_fm = self.num_fm_layers() as f32;
        let fm_scale = fm_weight / n_fm;
        let tot_wav = ws_fake.batch * ws_fake.wav_len;

        self.encode_forward(enc, audio, wav_real, ws_real)?;
        self.encode_forward(enc, audio, wav_fake, ws_fake)?;

        let mut first_adv = true;
        let mut first_fm = true;
        let mut cur_acc_beta = acc_beta;

        for ((m, sf), sr) in self
            .mrd
            .iter()
            .zip(ws_fake.mrd.iter())
            .zip(ws_real.mrd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            if compute_scalars {
                let ab = if first_adv { 0.0 } else { 1.0 };
                first_adv = false;
                audio.mean_reduce(
                    enc,
                    last.y_nchw.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    -1.0 / n_heads,
                    ab,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    let fb = if first_fm { 0.0 } else { 1.0 };
                    first_fm = false;
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0 / n_fm,
                        fb,
                    )?;
                }
            }
            audio.fill(
                enc,
                last.d_y_nchw.view(),
                n,
                -adv_weight / (n_heads * n as f32),
            )?;

            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_scale,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
            let pp = PowerSpecParams {
                batch: ws_fake.batch as u32,
                n_frames: sf.n_frames as u32,
                n_freq: sf.n_freq as u32,
                eps: 1e-5,
                scale: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            audio.power_log_spec_bwd(enc, sf.spec.view(), sf.d_x0.view(), sf.d_spec.view(), pp)?;
            let stft_p = SharedAudioOps::<B>::stft_params(
                ws_fake.batch,
                ws_fake.wav_len,
                m.n_fft,
                m.hop,
                true,
            )?;
            audio.stft_bwd(
                enc,
                sf.d_spec.view(),
                m.win.view(),
                sf.bwd_frames.view(),
                sf.d_wav.view(),
                stft_p,
            )?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }

        for ((m, sf), sr) in self
            .mpd
            .iter()
            .zip(ws_fake.mpd.iter())
            .zip(ws_real.mpd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    last.y_nchw.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    -1.0 / n_heads,
                    1.0,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0 / n_fm,
                        1.0,
                    )?;
                }
            }
            audio.fill(
                enc,
                last.d_y_nchw.view(),
                n,
                -adv_weight / (n_heads * n as f32),
            )?;

            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_scale,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
            let pp = Pad1dParams {
                batch: ws_fake.batch as u32,
                wav_len: ws_fake.wav_len as u32,
                out_len: sf.out_len as u32,
                _pad0: 0,
            };
            audio.reflect_pad_1d_bwd(enc, sf.d_x0.view(), sf.d_wav.view(), pp)?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }
        Ok(())
    }

    /// Encodes an un-diluted BigVGAN/HiFi-GAN **LSGAN** Discriminator step (SUM over all 8
    /// sub-discriminators: `sum_k [mean((D_k(real)-1)^2) + mean(D_k(fake)^2)]`).
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_d_step_lsgan<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        compute_scalars: bool,
    ) -> Result<()> {
        self.encode_forward(enc, audio, wav_real, ws_real)?;
        self.encode_forward(enc, audio, wav_fake, ws_fake)?;

        let mut first_scalar = true;
        // 1. Real pass (target = 1.0)
        for (m, s) in self.mrd.iter().zip(ws_real.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                1.0,
            )?;
            if compute_scalars {
                let beta = if first_scalar { 0.0 } else { 1.0 };
                first_scalar = false;
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, beta)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_real.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_real.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                1.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, 1.0)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_real.batch,
                true,
                0.0,
                None,
                ws_real.splitk_buf.view(),
                ws_real.splitk_cap,
                self.f16_acc,
            )?;
        }
        // 2. Fake pass (target = 0.0), accumulate grads onto real pass
        for (m, s) in self.mrd.iter().zip(ws_fake.mrd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                0.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, 1.0)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
        }
        for (m, s) in self.mpd.iter().zip(ws_fake.mpd.iter()) {
            let last = &s.layers[s.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                s.elem_loss.view(),
                n,
                1.0 / n as f32,
                0.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(enc, s.elem_loss.view(), ws_real.loss_d.view(), n, 1.0, 1.0)?;
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &s.layers,
                s.x0.view(),
                None,
                0.0,
                ws_fake.batch,
                true,
                1.0,
                None,
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
        }
        Ok(())
    }

    /// Encodes an un-diluted BigVGAN/HiFi-GAN **LSGAN** Generator step:
    /// `adv_weight * sum_k mean((D_k(fake)-1)^2) + fm_weight * sum_{k,l}
    /// mean(|f_{k,l}(fake)-f_{k,l}(real)|)`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_g_step_lsgan<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        wav_real: B::View<'_>,
        wav_fake: B::View<'_>,
        ws_real: &DiscWorkspace<B>,
        ws_fake: &DiscWorkspace<B>,
        d_wav_acc: B::View<'_>,
        adv_weight: f32,
        fm_weight: f32,
        acc_beta: f32,
        compute_scalars: bool,
    ) -> Result<()> {
        let tot_wav = ws_fake.batch * ws_fake.wav_len;
        self.encode_forward(enc, audio, wav_real, ws_real)?;
        self.encode_forward(enc, audio, wav_fake, ws_fake)?;

        let mut first_adv = true;
        let mut first_fm = true;
        let mut cur_acc_beta = acc_beta;

        for ((m, sf), sr) in self
            .mrd
            .iter()
            .zip(ws_fake.mrd.iter())
            .zip(ws_real.mrd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                sf.elem_loss.view(),
                n,
                adv_weight / n as f32,
                1.0,
            )?;
            if compute_scalars {
                let ab = if first_adv { 0.0 } else { 1.0 };
                first_adv = false;
                audio.mean_reduce(
                    enc,
                    sf.elem_loss.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    1.0,
                    ab,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    let fb = if first_fm { 0.0 } else { 1.0 };
                    first_fm = false;
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0,
                        fb,
                    )?;
                }
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_weight,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
            let pp = PowerSpecParams {
                batch: ws_fake.batch as u32,
                n_frames: sf.n_frames as u32,
                n_freq: sf.n_freq as u32,
                eps: 1e-5,
                scale: 0.25,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            audio.power_log_spec_bwd(enc, sf.spec.view(), sf.d_x0.view(), sf.d_spec.view(), pp)?;
            let stft_p = SharedAudioOps::<B>::stft_params(
                ws_fake.batch,
                ws_fake.wav_len,
                m.n_fft,
                m.hop,
                true,
            )?;
            audio.stft_bwd(
                enc,
                sf.d_spec.view(),
                m.win.view(),
                sf.bwd_frames.view(),
                sf.d_wav.view(),
                stft_p,
            )?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }

        for ((m, sf), sr) in self
            .mpd
            .iter()
            .zip(ws_fake.mpd.iter())
            .zip(ws_real.mpd.iter())
        {
            let last = &sf.layers[sf.layers.len() - 1];
            let n = last.out_elems(ws_fake.batch, 1);
            audio.lsgan_loss(
                enc,
                last.y_nchw.view(),
                last.d_y_nchw.view(),
                sf.elem_loss.view(),
                n,
                adv_weight / n as f32,
                1.0,
            )?;
            if compute_scalars {
                audio.mean_reduce(
                    enc,
                    sf.elem_loss.view(),
                    ws_fake.loss_adv.view(),
                    n,
                    1.0,
                    1.0,
                )?;
                for i in 0..(m.layers.len() - 1) {
                    let f_n = sf.layers[i].out_elems(ws_fake.batch, m.layers[i].spec.c_out);
                    audio.l1_mean_reduce(
                        enc,
                        sf.layers[i].act_nchw.view(),
                        sr.layers[i].act_nchw.view(),
                        ws_fake.loss_fm.view(),
                        f_n,
                        1.0,
                        1.0,
                    )?;
                }
            }
            encode_conv_chain_bwd(
                enc,
                audio,
                &m.layers,
                &sf.layers,
                sf.x0.view(),
                Some(&sr.layers),
                fm_weight,
                ws_fake.batch,
                false,
                0.0,
                Some(sf.d_x0.view()),
                ws_fake.splitk_buf.view(),
                ws_fake.splitk_cap,
                self.f16_acc,
            )?;
            let pp = Pad1dParams {
                batch: ws_fake.batch as u32,
                wav_len: ws_fake.wav_len as u32,
                out_len: sf.out_len as u32,
                _pad0: 0,
            };
            audio.reflect_pad_1d_bwd(enc, sf.d_x0.view(), sf.d_wav.view(), pp)?;
            audio.axpby(
                enc,
                d_wav_acc,
                sf.d_wav.view(),
                d_wav_acc,
                tot_wav,
                cur_acc_beta,
                1.0,
            )?;
            cur_acc_beta = 1.0;
        }
        Ok(())
    }
}

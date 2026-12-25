//! Pure-Rust GPU `Kokoro-82M-v1.1-zh` two-stage fine-tuning engine on `tensa-ops` (Metal & CUDA).
//!
//! Strictly avoids speaker-verification spoofing by training purely on ground-truth acoustic
//! reconstruction while keeping the pretrained bilingual phoneme encoders (`ALBERT` +
//! `TextEncoder`) and style vector `ref_s` fixed on-manifold:
//! - **Stage 1 (`ProsodyPredictor` adaptation)**: caches frozen front-end features `(x_dur,
//!   shared)` and fine-tunes `duration_proj`, `F0.0..2 + F0_proj`, and `N.0..2 + N_proj` to match
//!   target speaker durations, F0 contour, and energy envelope (eliminating foreign cadence &
//!   choppy pauses).
//! - **Stage 2 (`Decoder` + `ISTFTNet` voice reconstruction)**: caches frozen `asr` features and
//!   fine-tunes `decoder.encode`, `decoder.decode[0..3]`, and `generator` style/residual layers on
//!   1.0 s 24 kHz slices with `45*Mel_L1 + 15*MultiRes_STFT + CombinedDisc(5-MPD + 3-MRD) LSGAN +
//!   FM`.
//! - **Exact WeightNorm export**: writes updated parameters back into a standard Kokoro
//!   `model.safetensors` directly loadable by [`crate::kokoro::KokoroModel`].
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::{
    collections::BTreeMap,
    f32::consts::{FRAC_1_SQRT_2, PI},
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

use rand::{Rng, SeedableRng, rngs::StdRng};
use rubato::{Fft, FixedSync, Resampler, audioadapter_buffers::direct::InterleavedSlice};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Im2Col1dParams, SharedAudioOps, TrainBackend};

use crate::{
    disc::CombinedDisc,
    error::{AudioTrainError, Result},
    kokoro::{KokoroExample, KokoroModel, load_kdat},
    param::{DeviceAdamWWorkspace, GpuParam, read_f32_tensor},
    spectral::{GpuMelExtractor, GpuMultiResSpecLoss},
    verify::load_wav_mono,
};

const STYLE_D: usize = 128;
const GEN_NFFT: usize = 20;
const GEN_HOP: usize = 5;
const GEN_NFREQ: usize = GEN_NFFT / 2 + 1; // 11
const GEN_UPSAMPLE_TOTAL: usize = 10 * 6 * GEN_HOP; // 300
const WIN_L: usize = 64; // 64 acoustic frames = 38,400 samples = 1.60 s @ 24 kHz
const WIN_WAV: usize = WIN_L * 600; // 38,400 samples

fn alloc_f32<B: Backend>(dev: &B, n: usize, host: bool) -> Result<B::Buffer> {
    let bytes = n.max(1) * std::mem::size_of::<f32>();
    let placement = if host {
        Placement::Host
    } else {
        Placement::Device
    };
    Ok(dev.alloc_zeroed_buffer(bytes, placement)?)
}

fn fold_weight_norm_dim0(st: &SafeTensors<'_>, prefix: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let (gs, g) = read_f32_tensor(st, &format!("{prefix}.weight_g"))?;
    let (vs, v) = read_f32_tensor(st, &format!("{prefix}.weight_v"))?;
    let d0 = vs[0];
    if gs[0] != d0 {
        return Err(AudioTrainError::InvalidArg(format!(
            "weight_norm {prefix}: g={gs:?}, v={vs:?}"
        )));
    }
    let inner = v.len() / d0;
    let mut w = vec![0.0f32; v.len()];
    for o in 0..d0 {
        let mut n2 = 0.0f64;
        let row = &v[o * inner..(o + 1) * inner];
        for &val in row {
            n2 += f64::from(val) * f64::from(val);
        }
        let scale = g[o] / (n2.sqrt().max(1e-12) as f32);
        let dst = &mut w[o * inner..(o + 1) * inner];
        for i in 0..inner {
            dst[i] = row[i] * scale;
        }
    }
    Ok((vs, w))
}

// ============================================================================
// Trainable GPU Primitives (exact forward + backward)
// ============================================================================

struct TrainLinear<B: Backend> {
    prefix: String,
    w: GpuParam<B>,
    b: GpuParam<B>,
    in_d: usize,
    out_d: usize,
}

impl<B: Backend> TrainLinear<B> {
    fn load(
        dev: &B,
        st: &SafeTensors<'_>,
        prefix: &str,
        in_d: usize,
        out_d: usize,
    ) -> Result<Self> {
        let (ws, w) = read_f32_tensor(st, &format!("{prefix}.weight"))?;
        let (bs, b) = read_f32_tensor(st, &format!("{prefix}.bias"))?;
        if ws != [out_d, in_d] || bs != [out_d] {
            return Err(AudioTrainError::InvalidArg(format!(
                "TrainLinear {prefix}: w={ws:?}, b={bs:?}, expected [{out_d}, {in_d}]"
            )));
        }
        Ok(Self {
            prefix: prefix.to_string(),
            w: GpuParam::new(dev, format!("{prefix}.weight"), ws, &w, true)?,
            b: GpuParam::new(dev, format!("{prefix}.bias"), bs, &b, false)?,
            in_d,
            out_d,
        })
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a GpuParam<B>>) {
        out.push(&self.w);
        out.push(&self.b);
    }

    fn export_with_style_delta(
        &self,
        delta_s: Option<&[f32]>,
        map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<()> {
        let w: Vec<f32> = self.w.w.to_vec()?;
        let mut b: Vec<f32> = self.b.w.to_vec()?;
        if let Some(ds) = delta_s
            && ds.len() == self.in_d
        {
            for o in 0..self.out_d {
                let row = &w[o * self.in_d..(o + 1) * self.in_d];
                let mut acc = 0.0f64;
                for i in 0..self.in_d {
                    acc += f64::from(row[i]) * f64::from(ds[i]);
                }
                b[o] += acc as f32;
            }
        }
        map.insert(format!("{}.weight", self.prefix), (self.w.shape.clone(), w));
        map.insert(format!("{}.bias", self.prefix), (self.b.shape.clone(), b));
        Ok(())
    }

    fn export(&self, map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Result<()> {
        self.export_with_style_delta(None, map)
    }

    fn forward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        x: &B::Buffer,
        rows: usize,
        out_host: bool,
    ) -> Result<B::Buffer> {
        let y = alloc_f32(dev, rows * self.out_d, out_host)?;
        let mut enc = dev.begin_batch()?;
        ops.gemm_nt(
            &mut enc,
            x.view(),
            self.w.w.view(),
            self.b.w.view(),
            y.view(),
            rows,
            self.in_d,
            self.out_d,
            true,
            1.0,
            0.0,
        )?;
        enc.commit_and_wait()?;
        Ok(y)
    }

    fn backward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        x: &B::Buffer,
        dy: &B::Buffer,
        rows: usize,
        want_dx: bool,
    ) -> Result<Option<B::Buffer>> {
        let dx = if want_dx {
            Some(alloc_f32(dev, rows * self.in_d, false)?)
        } else {
            None
        };
        let mut enc = dev.begin_batch()?;
        if let Some(ref dx_buf) = dx {
            ops.gemm_nn(
                &mut enc,
                dy.view(),
                self.w.w.view(),
                dx_buf.view(),
                rows,
                self.out_d,
                self.in_d,
                1.0,
                0.0,
            )?;
        }
        ops.gemm_tn(
            &mut enc,
            dy.view(),
            x.view(),
            self.w.g.view(),
            self.out_d,
            rows,
            self.in_d,
            1.0,
            1.0,
        )?;
        ops.bias_bwd(&mut enc, dy.view(), self.b.g.view(), rows, self.out_d, 1.0)?;
        enc.commit_and_wait()?;
        Ok(dx)
    }
}

struct TrainConv1d<B: Backend> {
    prefix: String,
    weight_normed: bool,
    w: GpuParam<B>,
    b: Option<GpuParam<B>>,
    zero_b: B::Buffer,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
}

impl<B: Backend> TrainConv1d<B> {
    fn load(
        dev: &B,
        st: &SafeTensors<'_>,
        prefix: &str,
        weight_normed: bool,
        has_bias: bool,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Result<Self> {
        let (ws, w) = if weight_normed {
            fold_weight_norm_dim0(st, prefix)?
        } else {
            read_f32_tensor(st, &format!("{prefix}.weight"))?
        };
        let (c_out, c_in, k) = (ws[0], ws[1], ws[2]);
        let b = if has_bias {
            let (bs, bv) = read_f32_tensor(st, &format!("{prefix}.bias"))?;
            Some(GpuParam::new(
                dev,
                format!("{prefix}.bias"),
                bs,
                &bv,
                false,
            )?)
        } else {
            None
        };
        Ok(Self {
            prefix: prefix.to_string(),
            weight_normed,
            w: GpuParam::new(dev, format!("{prefix}.weight"), ws, &w, true)?,
            b,
            zero_b: dev.buffer_from_slice(&vec![0.0f32; c_out])?,
            c_in,
            c_out,
            k,
            stride,
            pad,
            dilation,
        })
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a GpuParam<B>>) {
        out.push(&self.w);
        if let Some(ref b) = self.b {
            out.push(b);
        }
    }

    fn export(&self, map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Result<()> {
        let w: Vec<f32> = self.w.w.to_vec()?;
        if self.weight_normed {
            export_weight_norm_dim0(&self.prefix, &self.w.shape, &w, map);
        } else {
            map.insert(format!("{}.weight", self.prefix), (self.w.shape.clone(), w));
        }
        if let Some(ref b) = self.b {
            map.insert(
                format!("{}.bias", self.prefix),
                (b.shape.clone(), b.w.to_vec()?),
            );
        }
        Ok(())
    }

    fn forward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        x: &B::Buffer,
        t_in: usize,
        out_host: bool,
    ) -> Result<(B::Buffer, B::Buffer, usize)> {
        let eff_k = (self.k - 1) * self.dilation + 1;
        let t_out = (t_in + 2 * self.pad - eff_k) / self.stride + 1;
        let col = alloc_f32(dev, t_out * self.c_in * self.k, false)?;
        let y = alloc_f32(dev, t_out * self.c_out, out_host)?;
        let bias_v = self
            .b
            .as_ref()
            .map_or_else(|| self.zero_b.view(), |b| b.w.view());
        let mut enc = dev.begin_batch()?;
        ops.im2col_1d(
            &mut enc,
            x.view(),
            col.view(),
            Im2Col1dParams {
                batch: 1,
                t_in: t_in as u32,
                c_in: self.c_in as u32,
                kernel_size: self.k as u32,
                stride: self.stride as u32,
                pad: self.pad as u32,
                dilation: self.dilation as u32,
                t_out: t_out as u32,
            },
        )?;
        ops.gemm_nt(
            &mut enc,
            col.view(),
            self.w.w.view(),
            bias_v,
            y.view(),
            t_out,
            self.c_in * self.k,
            self.c_out,
            self.b.is_some(),
            1.0,
            0.0,
        )?;
        enc.commit_and_wait()?;
        Ok((col, y, t_out))
    }

    fn backward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        col: &B::Buffer,
        dy: &B::Buffer,
        t_in: usize,
        t_out: usize,
        update_weights: bool,
    ) -> Result<B::Buffer> {
        let dcol = alloc_f32(dev, t_out * self.c_in * self.k, false)?;
        let dx = alloc_f32(dev, t_in * self.c_in, false)?;
        let mut enc = dev.begin_batch()?;
        ops.gemm_nn(
            &mut enc,
            dy.view(),
            self.w.w.view(),
            dcol.view(),
            t_out,
            self.c_out,
            self.c_in * self.k,
            1.0,
            0.0,
        )?;
        ops.col2im_1d(
            &mut enc,
            dcol.view(),
            dx.view(),
            Im2Col1dParams {
                batch: 1,
                t_in: t_in as u32,
                c_in: self.c_in as u32,
                kernel_size: self.k as u32,
                stride: self.stride as u32,
                pad: self.pad as u32,
                dilation: self.dilation as u32,
                t_out: t_out as u32,
            },
        )?;
        if update_weights {
            ops.gemm_tn(
                &mut enc,
                dy.view(),
                col.view(),
                self.w.g.view(),
                self.c_out,
                t_out,
                self.c_in * self.k,
                1.0,
                1.0,
            )?;
            if let Some(ref b) = self.b {
                ops.bias_bwd(&mut enc, dy.view(), b.g.view(), t_out, self.c_out, 1.0)?;
            }
        }
        enc.commit_and_wait()?;
        Ok(dx)
    }
}

struct AdainResBlkCache<B: Backend> {
    t_in: usize,
    t_out: usize,
    gb1: B::Buffer,
    m1: B::Buffer,
    r1: B::Buffer,
    n1: B::Buffer,
    col1: B::Buffer,
    c1: B::Buffer,
    gb2: B::Buffer,
    m2: B::Buffer,
    r2: B::Buffer,
    n2: B::Buffer,
    col2: B::Buffer,
    col_sc: Option<B::Buffer>,
}

struct TrainAdainResBlk1d<B: Backend> {
    norm1_fc: TrainLinear<B>,
    norm2_fc: TrainLinear<B>,
    conv1: TrainConv1d<B>,
    conv2: TrainConv1d<B>,
    conv1x1: Option<TrainConv1d<B>>,
    /// Frozen depthwise ConvTranspose1d(C, C, k=3, s=2, pad=1, out_pad=1) for upsampling blocks.
    pool: Option<(Vec<f32>, Vec<f32>)>,
    c_in: usize,
    c_out: usize,
}

impl<B: Backend> TrainAdainResBlk1d<B> {
    fn load(
        dev: &B,
        st: &SafeTensors<'_>,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        upsample: bool,
    ) -> Result<Self> {
        let norm1_fc =
            TrainLinear::load(dev, st, &format!("{prefix}.norm1.fc"), STYLE_D, 2 * c_in)?;
        let norm2_fc =
            TrainLinear::load(dev, st, &format!("{prefix}.norm2.fc"), STYLE_D, 2 * c_out)?;
        let conv1 = TrainConv1d::load(dev, st, &format!("{prefix}.conv1"), true, true, 1, 1, 1)?;
        let conv2 = TrainConv1d::load(dev, st, &format!("{prefix}.conv2"), true, true, 1, 1, 1)?;
        let conv1x1 = if c_in != c_out {
            Some(TrainConv1d::load(
                dev,
                st,
                &format!("{prefix}.conv1x1"),
                true,
                false,
                1,
                0,
                1,
            )?)
        } else {
            None
        };
        let pool = if upsample {
            let (_, pw) = fold_weight_norm_dim0(st, &format!("{prefix}.pool"))?;
            let (_, pb) = read_f32_tensor(st, &format!("{prefix}.pool.bias"))?;
            Some((pw, pb))
        } else {
            None
        };
        Ok(Self {
            norm1_fc,
            norm2_fc,
            conv1,
            conv2,
            conv1x1,
            pool,
            c_in,
            c_out,
        })
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a GpuParam<B>>) {
        self.norm1_fc.collect_params(out);
        self.norm2_fc.collect_params(out);
        self.conv1.collect_params(out);
        self.conv2.collect_params(out);
        if let Some(ref c1x1) = self.conv1x1 {
            c1x1.collect_params(out);
        }
    }

    fn collect_adain_params<'a>(&'a self, out: &mut Vec<&'a GpuParam<B>>) {
        self.norm1_fc.collect_params(out);
        self.norm2_fc.collect_params(out);
    }

    fn export_mode(
        &self,
        adain_only: bool,
        delta_s: Option<&[f32]>,
        map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<()> {
        self.norm1_fc.export_with_style_delta(delta_s, map)?;
        self.norm2_fc.export_with_style_delta(delta_s, map)?;
        if !adain_only {
            self.conv1.export(map)?;
            self.conv2.export(map)?;
            if let Some(ref c1x1) = self.conv1x1 {
                c1x1.export(map)?;
            }
        }
        Ok(())
    }

    fn export(&self, map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Result<()> {
        self.export_mode(false, None, map)
    }

    fn forward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        x: &B::Buffer,
        t_in: usize,
        s_buf: &B::Buffer,
    ) -> Result<(B::Buffer, AdainResBlkCache<B>)> {
        let gb1 = self.norm1_fc.forward(dev, ops, s_buf, 1, false)?;
        let m1 = alloc_f32(dev, self.c_in, false)?;
        let r1 = alloc_f32(dev, self.c_in, false)?;
        let n1 = alloc_f32(dev, t_in * self.c_in, false)?;
        let a1 = alloc_f32(dev, t_in * self.c_in, self.pool.is_some())?;
        {
            let mut enc = dev.begin_batch()?;
            ops.adain1d_fwd(
                &mut enc,
                x.view(),
                gb1.view(),
                n1.view(),
                m1.view(),
                r1.view(),
                1,
                t_in,
                self.c_in,
                true,
                1e-5,
            )?;
            ops.leaky_relu_fwd(&mut enc, n1.view(), a1.view(), t_in * self.c_in, 0.2)?;
            enc.commit_and_wait()?;
        }

        let (x_mid, sc_in, t_out) = if let Some((pw, pb)) = &self.pool {
            let a1_h: Vec<f32> = a1.to_vec()?;
            let t_up = t_in * 2;
            let mut pooled = vec![0.0f32; t_up * self.c_in];
            for t in 0..t_up {
                pooled[t * self.c_in..(t + 1) * self.c_in].copy_from_slice(pb);
            }
            for ti in 0..t_in {
                let row = &a1_h[ti * self.c_in..(ti + 1) * self.c_in];
                for k in 0..3 {
                    let to = (ti * 2 + k) as isize - 1;
                    if to >= 0 && (to as usize) < t_up {
                        let dst =
                            &mut pooled[(to as usize) * self.c_in..(to as usize + 1) * self.c_in];
                        for c in 0..self.c_in {
                            dst[c] += row[c] * pw[c * 3 + k];
                        }
                    }
                }
            }
            let x_h: Vec<f32> = x.to_vec()?;
            let mut x_up = Vec::with_capacity(t_up * self.c_in);
            for ti in 0..t_in {
                let sl = &x_h[ti * self.c_in..(ti + 1) * self.c_in];
                x_up.extend_from_slice(sl);
                x_up.extend_from_slice(sl);
            }
            (
                dev.buffer_from_slice(&pooled)?,
                Some(dev.buffer_from_slice(&x_up)?),
                t_up,
            )
        } else {
            (a1, None, t_in)
        };

        let (col1, c1, _) = self.conv1.forward(dev, ops, &x_mid, t_out, false)?;
        let gb2 = self.norm2_fc.forward(dev, ops, s_buf, 1, false)?;
        let m2 = alloc_f32(dev, self.c_out, false)?;
        let r2 = alloc_f32(dev, self.c_out, false)?;
        let n2 = alloc_f32(dev, t_out * self.c_out, false)?;
        let a2 = alloc_f32(dev, t_out * self.c_out, false)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.adain1d_fwd(
                &mut enc,
                c1.view(),
                gb2.view(),
                n2.view(),
                m2.view(),
                r2.view(),
                1,
                t_out,
                self.c_out,
                true,
                1e-5,
            )?;
            ops.leaky_relu_fwd(&mut enc, n2.view(), a2.view(), t_out * self.c_out, 0.2)?;
            enc.commit_and_wait()?;
        }
        let (col2, c2, _) = self.conv2.forward(dev, ops, &a2, t_out, false)?;

        let sc_src = sc_in.as_ref().unwrap_or(x);
        let (col_sc, sc_proj) = if let Some(ref c1x1) = self.conv1x1 {
            let (cs, ys, _) = c1x1.forward(dev, ops, sc_src, t_out, false)?;
            (Some(cs), Some(ys))
        } else {
            (None, None)
        };
        let sc_final = sc_proj.as_ref().unwrap_or(sc_src);
        let out = alloc_f32(dev, t_out * self.c_out, true)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.axpby(
                &mut enc,
                c2.view(),
                sc_final.view(),
                out.view(),
                t_out * self.c_out,
                FRAC_1_SQRT_2,
                FRAC_1_SQRT_2,
            )?;
            enc.commit_and_wait()?;
        }
        Ok((
            out,
            AdainResBlkCache {
                t_in,
                t_out,
                gb1,
                m1,
                r1,
                n1,
                col1,
                c1,
                gb2,
                m2,
                r2,
                n2,
                col2,
                col_sc,
            },
        ))
    }

    fn backward_with_style(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        x: &B::Buffer,
        s_buf: &B::Buffer,
        dout: &B::Buffer,
        cache: &AdainResBlkCache<B>,
        update_convs: bool,
        ds_acc: Option<&B::Buffer>,
    ) -> Result<B::Buffer> {
        let n_out = cache.t_out * self.c_out;
        let d_scaled = alloc_f32(dev, n_out, false)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.axpby(
                &mut enc,
                dout.view(),
                dout.view(),
                d_scaled.view(),
                n_out,
                FRAC_1_SQRT_2,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }

        // Main branch backward: conv2 -> lrelu(0.2) -> norm2 -> conv1 -> (pool_bwd) -> lrelu(0.2)
        // -> norm1
        let da2 = self.conv2.backward(
            dev,
            ops,
            &cache.col2,
            &d_scaled,
            cache.t_out,
            cache.t_out,
            update_convs,
        )?;
        let dn2 = alloc_f32(dev, n_out, false)?;
        let dc1 = alloc_f32(dev, n_out, false)?;
        let dgb2 = alloc_f32(dev, 2 * self.c_out, false)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.leaky_relu_bwd(
                &mut enc,
                cache.n2.view(),
                da2.view(),
                dn2.view(),
                n_out,
                0.2,
            )?;
            ops.adain1d_bwd(
                &mut enc,
                cache.c1.view(),
                cache.gb2.view(),
                cache.m2.view(),
                cache.r2.view(),
                dn2.view(),
                dc1.view(),
                dgb2.view(),
                1,
                cache.t_out,
                self.c_out,
                true,
                1e-5,
            )?;
            enc.commit_and_wait()?;
        }
        if let Some(ds2) = self
            .norm2_fc
            .backward(dev, ops, s_buf, &dgb2, 1, ds_acc.is_some())?
            && let Some(acc) = ds_acc
        {
            let mut enc = dev.begin_batch()?;
            ops.axpby(
                &mut enc,
                acc.view(),
                ds2.view(),
                acc.view(),
                STYLE_D,
                1.0,
                1.0,
            )?;
            enc.commit_and_wait()?;
        }
        let dx_mid = self.conv1.backward(
            dev,
            ops,
            &cache.col1,
            &dc1,
            cache.t_out,
            cache.t_out,
            update_convs,
        )?;

        let da1 = if let Some((pw, _)) = &self.pool {
            // Exact adjoint of depthwise ConvTranspose1d(k=3, s=2, pad=1, out_pad=1)
            let dx_mid_host = alloc_f32(dev, cache.t_out * self.c_in, true)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.axpby(
                    &mut enc,
                    dx_mid.view(),
                    dx_mid.view(),
                    dx_mid_host.view(),
                    cache.t_out * self.c_in,
                    1.0,
                    0.0,
                )?;
                enc.commit_and_wait()?;
            }
            let dm: Vec<f32> = dx_mid_host.to_vec()?;
            let mut da1_v = vec![0.0f32; cache.t_in * self.c_in];
            for ti in 0..cache.t_in {
                let dst = &mut da1_v[ti * self.c_in..(ti + 1) * self.c_in];
                for k in 0..3 {
                    let to = (ti * 2 + k) as isize - 1;
                    if to >= 0 && (to as usize) < cache.t_out {
                        let src = &dm[(to as usize) * self.c_in..(to as usize + 1) * self.c_in];
                        for c in 0..self.c_in {
                            dst[c] += src[c] * pw[c * 3 + k];
                        }
                    }
                }
            }
            dev.buffer_from_slice(&da1_v)?
        } else {
            dx_mid
        };

        let n_in = cache.t_in * self.c_in;
        let dn1 = alloc_f32(dev, n_in, false)?;
        let dx_main = alloc_f32(dev, n_in, false)?;
        let dgb1 = alloc_f32(dev, 2 * self.c_in, false)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.leaky_relu_bwd(&mut enc, cache.n1.view(), da1.view(), dn1.view(), n_in, 0.2)?;
            ops.adain1d_bwd(
                &mut enc,
                x.view(),
                cache.gb1.view(),
                cache.m1.view(),
                cache.r1.view(),
                dn1.view(),
                dx_main.view(),
                dgb1.view(),
                1,
                cache.t_in,
                self.c_in,
                true,
                1e-5,
            )?;
            enc.commit_and_wait()?;
        }
        if let Some(ds1) = self
            .norm1_fc
            .backward(dev, ops, s_buf, &dgb1, 1, ds_acc.is_some())?
            && let Some(acc) = ds_acc
        {
            let mut enc = dev.begin_batch()?;
            ops.axpby(
                &mut enc,
                acc.view(),
                ds1.view(),
                acc.view(),
                STYLE_D,
                1.0,
                1.0,
            )?;
            enc.commit_and_wait()?;
        }

        // Shortcut branch backward
        let dsc_up = if let (Some(c1x1), Some(col_sc)) = (&self.conv1x1, &cache.col_sc) {
            c1x1.backward(
                dev,
                ops,
                col_sc,
                &d_scaled,
                cache.t_out,
                cache.t_out,
                update_convs,
            )?
        } else {
            d_scaled
        };
        let dx_sc = if self.pool.is_some() {
            let dsc_host = alloc_f32(dev, cache.t_out * self.c_in, true)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.axpby(
                    &mut enc,
                    dsc_up.view(),
                    dsc_up.view(),
                    dsc_host.view(),
                    cache.t_out * self.c_in,
                    1.0,
                    0.0,
                )?;
                enc.commit_and_wait()?;
            }
            let dh: Vec<f32> = dsc_host.to_vec()?;
            let mut sum2 = vec![0.0f32; n_in];
            for ti in 0..cache.t_in {
                for c in 0..self.c_in {
                    sum2[ti * self.c_in + c] =
                        dh[(ti * 2) * self.c_in + c] + dh[(ti * 2 + 1) * self.c_in + c];
                }
            }
            dev.buffer_from_slice(&sum2)?
        } else {
            dsc_up
        };

        let dx = alloc_f32(dev, n_in, true)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.axpby(
                &mut enc,
                dx_main.view(),
                dx_sc.view(),
                dx.view(),
                n_in,
                1.0,
                1.0,
            )?;
            enc.commit_and_wait()?;
        }
        Ok(dx)
    }

    fn backward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        x: &B::Buffer,
        s_buf: &B::Buffer,
        dout: &B::Buffer,
        cache: &AdainResBlkCache<B>,
    ) -> Result<B::Buffer> {
        self.backward_with_style(dev, ops, x, s_buf, dout, cache, true, None)
    }
}

struct AdaInResBlock1LayerCache<B: Backend> {
    x_in: B::Buffer,
    gb1: B::Buffer,
    m1: B::Buffer,
    r1: B::Buffer,
    xt1: B::Buffer,
    col1: B::Buffer,
    out_c1: B::Buffer,
    gb2: B::Buffer,
    m2: B::Buffer,
    r2: B::Buffer,
    yt1: B::Buffer,
    col2: B::Buffer,
}

struct TrainAdaInResBlock1<B: Backend> {
    adain1: Vec<TrainLinear<B>>,
    adain2: Vec<TrainLinear<B>>,
    alpha1: Vec<B::Buffer>,
    alpha2: Vec<B::Buffer>,
    convs1: Vec<TrainConv1d<B>>,
    convs2: Vec<TrainConv1d<B>>,
    c: usize,
    train_convs: bool,
}

impl<B: Backend> TrainAdaInResBlock1<B> {
    fn load(
        dev: &B,
        st: &SafeTensors<'_>,
        prefix: &str,
        c: usize,
        k: usize,
        train_convs: bool,
    ) -> Result<Self> {
        let dils = [1usize, 3, 5];
        let mut adain1 = Vec::with_capacity(3);
        let mut adain2 = Vec::with_capacity(3);
        let mut alpha1 = Vec::with_capacity(3);
        let mut alpha2 = Vec::with_capacity(3);
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);
        for (i, &dil) in dils.iter().enumerate() {
            adain1.push(TrainLinear::load(
                dev,
                st,
                &format!("{prefix}.adain1.{i}.fc"),
                STYLE_D,
                2 * c,
            )?);
            adain2.push(TrainLinear::load(
                dev,
                st,
                &format!("{prefix}.adain2.{i}.fc"),
                STYLE_D,
                2 * c,
            )?);
            let (_, a1) = read_f32_tensor(st, &format!("{prefix}.alpha1.{i}"))?;
            let (_, a2) = read_f32_tensor(st, &format!("{prefix}.alpha2.{i}"))?;
            alpha1.push(dev.buffer_from_slice(&a1)?);
            alpha2.push(dev.buffer_from_slice(&a2)?);
            let pad1 = (k * dil - dil) / 2;
            let pad2 = (k - 1) / 2;
            convs1.push(TrainConv1d::load(
                dev,
                st,
                &format!("{prefix}.convs1.{i}"),
                true,
                true,
                1,
                pad1,
                dil,
            )?);
            convs2.push(TrainConv1d::load(
                dev,
                st,
                &format!("{prefix}.convs2.{i}"),
                true,
                true,
                1,
                pad2,
                1,
            )?);
        }
        Ok(Self {
            adain1,
            adain2,
            alpha1,
            alpha2,
            convs1,
            convs2,
            c,
            train_convs,
        })
    }

    fn collect_params<'a>(&'a self, out: &mut Vec<&'a GpuParam<B>>) {
        for i in 0..3 {
            self.adain1[i].collect_params(out);
            self.adain2[i].collect_params(out);
            if self.train_convs {
                self.convs1[i].collect_params(out);
                self.convs2[i].collect_params(out);
            }
        }
    }

    fn export_with_style_delta(
        &self,
        delta_s: Option<&[f32]>,
        map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<()> {
        for i in 0..3 {
            self.adain1[i].export_with_style_delta(delta_s, map)?;
            self.adain2[i].export_with_style_delta(delta_s, map)?;
            if self.train_convs {
                self.convs1[i].export(map)?;
                self.convs2[i].export(map)?;
            }
        }
        Ok(())
    }

    fn forward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        x_init: &B::Buffer,
        t_len: usize,
        s_buf: &B::Buffer,
    ) -> Result<(B::Buffer, Vec<AdaInResBlock1LayerCache<B>>)> {
        let n = t_len * self.c;
        let mut x = alloc_f32(dev, n, false)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.axpby(
                &mut enc,
                x_init.view(),
                x_init.view(),
                x.view(),
                n,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let mut caches = Vec::with_capacity(3);
        for i in 0..3 {
            let x_in = alloc_f32(dev, n, false)?;
            let gb1 = self.adain1[i].forward(dev, ops, s_buf, 1, false)?;
            let m1 = alloc_f32(dev, self.c, false)?;
            let r1 = alloc_f32(dev, self.c, false)?;
            let xt1 = alloc_f32(dev, n, false)?;
            let xt2 = alloc_f32(dev, n, false)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.axpby(&mut enc, x.view(), x.view(), x_in.view(), n, 1.0, 0.0)?;
                ops.adain1d_fwd(
                    &mut enc,
                    x_in.view(),
                    gb1.view(),
                    xt1.view(),
                    m1.view(),
                    r1.view(),
                    1,
                    t_len,
                    self.c,
                    true,
                    1e-5,
                )?;
                ops.snake1d_fwd(
                    &mut enc,
                    xt1.view(),
                    self.alpha1[i].view(),
                    xt2.view(),
                    t_len,
                    self.c,
                    0.0,
                )?;
                enc.commit_and_wait()?;
            }
            let (col1, out_c1, _) = self.convs1[i].forward(dev, ops, &xt2, t_len, false)?;

            let gb2 = self.adain2[i].forward(dev, ops, s_buf, 1, false)?;
            let m2 = alloc_f32(dev, self.c, false)?;
            let r2 = alloc_f32(dev, self.c, false)?;
            let yt1 = alloc_f32(dev, n, false)?;
            let yt2 = alloc_f32(dev, n, false)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.adain1d_fwd(
                    &mut enc,
                    out_c1.view(),
                    gb2.view(),
                    yt1.view(),
                    m2.view(),
                    r2.view(),
                    1,
                    t_len,
                    self.c,
                    true,
                    1e-5,
                )?;
                ops.snake1d_fwd(
                    &mut enc,
                    yt1.view(),
                    self.alpha2[i].view(),
                    yt2.view(),
                    t_len,
                    self.c,
                    0.0,
                )?;
                enc.commit_and_wait()?;
            }
            let (col2, out_c2, _) = self.convs2[i].forward(dev, ops, &yt2, t_len, false)?;
            let x_next = alloc_f32(dev, n, false)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.axpby(
                    &mut enc,
                    x_in.view(),
                    out_c2.view(),
                    x_next.view(),
                    n,
                    1.0,
                    1.0,
                )?;
                enc.commit_and_wait()?;
            }
            x = x_next;
            caches.push(AdaInResBlock1LayerCache {
                x_in,
                gb1,
                m1,
                r1,
                xt1,
                col1,
                out_c1,
                gb2,
                m2,
                r2,
                yt1,
                col2,
            });
        }
        Ok((x, caches))
    }

    fn backward_with_style(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        s_buf: &B::Buffer,
        dout: &B::Buffer,
        t_len: usize,
        caches: &[AdaInResBlock1LayerCache<B>],
        ds_acc: Option<&B::Buffer>,
    ) -> Result<B::Buffer> {
        let n = t_len * self.c;
        let dx = alloc_f32(dev, n, false)?;
        {
            let mut enc = dev.begin_batch()?;
            ops.axpby(&mut enc, dout.view(), dout.view(), dx.view(), n, 1.0, 0.0)?;
            enc.commit_and_wait()?;
        }
        let dummy_dalpha = alloc_f32(dev, self.c, false)?;
        for i in (0..3).rev() {
            let ca = &caches[i];
            let dyt2 =
                self.convs2[i].backward(dev, ops, &ca.col2, &dx, t_len, t_len, self.train_convs)?;
            let dyt1 = alloc_f32(dev, n, false)?;
            let dout_c1 = alloc_f32(dev, n, false)?;
            let dgb2 = alloc_f32(dev, 2 * self.c, false)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.snake1d_bwd(
                    &mut enc,
                    ca.yt1.view(),
                    self.alpha2[i].view(),
                    dyt2.view(),
                    dyt1.view(),
                    dummy_dalpha.view(),
                    t_len,
                    self.c,
                    0.0,
                    0.0,
                    0.0,
                )?;
                ops.adain1d_bwd(
                    &mut enc,
                    ca.out_c1.view(),
                    ca.gb2.view(),
                    ca.m2.view(),
                    ca.r2.view(),
                    dyt1.view(),
                    dout_c1.view(),
                    dgb2.view(),
                    1,
                    t_len,
                    self.c,
                    true,
                    1e-5,
                )?;
                enc.commit_and_wait()?;
            }
            if let Some(ds2) =
                self.adain2[i].backward(dev, ops, s_buf, &dgb2, 1, ds_acc.is_some())?
                && let Some(acc) = ds_acc
            {
                let mut enc = dev.begin_batch()?;
                ops.axpby(
                    &mut enc,
                    acc.view(),
                    ds2.view(),
                    acc.view(),
                    STYLE_D,
                    1.0,
                    1.0,
                )?;
                enc.commit_and_wait()?;
            }

            let dxt2 = self.convs1[i].backward(
                dev,
                ops,
                &ca.col1,
                &dout_c1,
                t_len,
                t_len,
                self.train_convs,
            )?;
            let dxt1 = alloc_f32(dev, n, false)?;
            let dx_branch = alloc_f32(dev, n, false)?;
            let dgb1 = alloc_f32(dev, 2 * self.c, false)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.snake1d_bwd(
                    &mut enc,
                    ca.xt1.view(),
                    self.alpha1[i].view(),
                    dxt2.view(),
                    dxt1.view(),
                    dummy_dalpha.view(),
                    t_len,
                    self.c,
                    0.0,
                    0.0,
                    0.0,
                )?;
                ops.adain1d_bwd(
                    &mut enc,
                    ca.x_in.view(),
                    ca.gb1.view(),
                    ca.m1.view(),
                    ca.r1.view(),
                    dxt1.view(),
                    dx_branch.view(),
                    dgb1.view(),
                    1,
                    t_len,
                    self.c,
                    true,
                    1e-5,
                )?;
                ops.axpby(
                    &mut enc,
                    dx.view(),
                    dx_branch.view(),
                    dx.view(),
                    n,
                    1.0,
                    1.0,
                )?;
                enc.commit_and_wait()?;
            }
            if let Some(ds1) =
                self.adain1[i].backward(dev, ops, s_buf, &dgb1, 1, ds_acc.is_some())?
                && let Some(acc) = ds_acc
            {
                let mut enc = dev.begin_batch()?;
                ops.axpby(
                    &mut enc,
                    acc.view(),
                    ds1.view(),
                    acc.view(),
                    STYLE_D,
                    1.0,
                    1.0,
                )?;
                enc.commit_and_wait()?;
            }
        }
        Ok(dx)
    }

    #[cfg(test)]
    fn backward(
        &self,
        dev: &B,
        ops: &SharedAudioOps<B>,
        s_buf: &B::Buffer,
        dout: &B::Buffer,
        t_len: usize,
        caches: &[AdaInResBlock1LayerCache<B>],
    ) -> Result<B::Buffer> {
        self.backward_with_style(dev, ops, s_buf, dout, t_len, caches, None)
    }
}

// ============================================================================
// Exact 20-pt STFT / iSTFT Forward & Adjoint Backward
// ============================================================================

struct Stft20 {
    win20: [f32; GEN_NFFT],
    dft_cos: [[f32; GEN_NFFT]; GEN_NFREQ],
    dft_sin: [[f32; GEN_NFFT]; GEN_NFREQ],
}

impl Stft20 {
    fn new() -> Self {
        let mut win20 = [0.0f32; GEN_NFFT];
        for (n, w) in win20.iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (2.0 * PI * n as f32 / GEN_NFFT as f32).cos();
        }
        let mut dft_cos = [[0.0f32; GEN_NFFT]; GEN_NFREQ];
        let mut dft_sin = [[0.0f32; GEN_NFFT]; GEN_NFREQ];
        for k in 0..GEN_NFREQ {
            for n in 0..GEN_NFFT {
                let ang = 2.0 * PI * (k * n) as f32 / GEN_NFFT as f32;
                dft_cos[k][n] = ang.cos();
                dft_sin[k][n] = ang.sin();
            }
        }
        Self {
            win20,
            dft_cos,
            dft_sin,
        }
    }

    fn stft_mag_phase(&self, wav: &[f32]) -> Vec<f32> {
        let pad = GEN_NFFT / 2;
        let n_wav = wav.len();
        let n_frames = n_wav / GEN_HOP + 1;
        let mut out = vec![0.0f32; n_frames * 22];
        let get_r = |idx: isize| -> f32 {
            let i = if idx < 0 {
                (-idx) as usize
            } else if idx >= n_wav as isize {
                (2 * (n_wav as isize - 1) - idx).max(0) as usize
            } else {
                idx as usize
            };
            wav[i.min(n_wav - 1)]
        };
        let mut frame = [0.0f32; GEN_NFFT];
        for t in 0..n_frames {
            let start = (t * GEN_HOP) as isize - pad as isize;
            for n in 0..GEN_NFFT {
                frame[n] = get_r(start + n as isize) * self.win20[n];
            }
            let base = t * 22;
            for k in 0..GEN_NFREQ {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..GEN_NFFT {
                    re += frame[n] * self.dft_cos[k][n];
                    im -= frame[n] * self.dft_sin[k][n];
                }
                out[base + k] = (re * re + im * im).sqrt();
                out[base + GEN_NFREQ + k] = im.atan2(re);
            }
        }
        out
    }

    /// Forward `spec_raw[n_frames, 22] -> (wav[out_len], win_acc[full_len])`.
    fn istft_fwd(&self, spec_raw: &[f32], n_frames: usize) -> (Vec<f32>, Vec<f32>) {
        let pad = GEN_NFFT / 2;
        let full_len = (n_frames - 1) * GEN_HOP + GEN_NFFT;
        let mut wav_acc = vec![0.0f32; full_len];
        let mut win_acc = vec![0.0f32; full_len];
        let inv_n = 1.0 / GEN_NFFT as f32;

        for t in 0..n_frames {
            let row = &spec_raw[t * 22..(t + 1) * 22];
            let mut re = [0.0f32; GEN_NFREQ];
            let mut im = [0.0f32; GEN_NFREQ];
            for k in 0..GEN_NFREQ {
                let mag = row[k].clamp(-12.0, 12.0).exp();
                let ph = row[GEN_NFREQ + k].sin();
                re[k] = mag * ph.cos();
                im[k] = mag * ph.sin();
            }
            let pos = t * GEN_HOP;
            for n in 0..GEN_NFFT {
                let mut val = re[0] + re[GEN_NFREQ - 1] * self.dft_cos[GEN_NFREQ - 1][n];
                for k in 1..(GEN_NFREQ - 1) {
                    val += 2.0 * (re[k] * self.dft_cos[k][n] - im[k] * self.dft_sin[k][n]);
                }
                val *= inv_n;
                let w = self.win20[n];
                wav_acc[pos + n] += val * w;
                win_acc[pos + n] += w * w;
            }
        }
        let out_len = full_len.saturating_sub(2 * pad);
        let mut out = vec![0.0f32; out_len];
        for i in 0..out_len {
            let d = win_acc[i + pad];
            out[i] = if d > 1e-8 { wav_acc[i + pad] / d } else { 0.0 };
        }
        (out, win_acc)
    }

    /// Exact adjoint backward `d_wav[out_len] -> d_spec_raw[n_frames, 22]`.
    fn istft_bwd(
        &self,
        spec_raw: &[f32],
        win_acc: &[f32],
        d_wav: &[f32],
        n_frames: usize,
    ) -> Vec<f32> {
        let pad = GEN_NFFT / 2;
        let full_len = (n_frames - 1) * GEN_HOP + GEN_NFFT;
        let mut d_acc = vec![0.0f32; full_len];
        for (i, &g) in d_wav.iter().enumerate() {
            let d = win_acc[i + pad];
            if d > 1e-8 {
                d_acc[i + pad] = g / d;
            }
        }
        let inv_n = 1.0 / GEN_NFFT as f32;
        let mut d_spec = vec![0.0f32; n_frames * 22];
        for t in 0..n_frames {
            let row = &spec_raw[t * 22..(t + 1) * 22];
            let pos = t * GEN_HOP;
            let mut dw = [0.0f32; GEN_NFFT];
            for n in 0..GEN_NFFT {
                dw[n] = d_acc[pos + n] * self.win20[n] * inv_n;
            }
            for k in 0..GEN_NFREQ {
                let mult = if k == 0 || k == GEN_NFREQ - 1 {
                    1.0
                } else {
                    2.0
                };
                let mut d_re = 0.0f32;
                let mut d_im = 0.0f32;
                for n in 0..GEN_NFFT {
                    d_re += dw[n] * mult * self.dft_cos[k][n];
                    if k > 0 && k < GEN_NFREQ - 1 {
                        d_im -= dw[n] * mult * self.dft_sin[k][n];
                    }
                }
                let raw_m = row[k];
                let clamped = !(-12.0..=12.0).contains(&raw_m);
                let mag = raw_m.clamp(-12.0, 12.0).exp();
                let raw_p = row[GEN_NFREQ + k];
                let ph = raw_p.sin();
                let cph = ph.cos();
                let sph = ph.sin();
                let d_mag = d_re * cph + d_im * sph;
                let d_ph = (-d_re * sph + d_im * cph) * mag;
                d_spec[t * 22 + k] = if clamped { 0.0 } else { d_mag * mag };
                d_spec[t * 22 + GEN_NFREQ + k] = d_ph * raw_p.cos();
            }
        }
        d_spec
    }
}

fn export_weight_norm_dim0(
    prefix: &str,
    shape: &[usize],
    w: &[f32],
    map: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
) {
    let d0 = shape[0];
    let inner = w.len() / d0;
    let mut g = vec![0.0f32; d0];
    for o in 0..d0 {
        let mut n2 = 0.0f64;
        for &v in &w[o * inner..(o + 1) * inner] {
            n2 += f64::from(v) * f64::from(v);
        }
        g[o] = n2.sqrt().max(1e-12) as f32;
    }
    let g_shape: Vec<usize> = std::iter::once(d0)
        .chain(std::iter::repeat_n(1, shape.len() - 1))
        .collect();
    map.insert(format!("{prefix}.weight_g"), (g_shape, g));
    map.insert(format!("{prefix}.weight_v"), (shape.to_vec(), w.to_vec()));
}

/// Computes Kokoro-calibrated 80 Hz energy contour `N_gt[2*L]` from 80-bin GPU log-Mel
/// (`r = 0.9924` match against Kokoro `predictor.N` across `[-9.5, +8.5]`).
fn compute_kokoro_n_from_mel(log_mel_cl: &[f32], n_frames: usize) -> Vec<f32> {
    let t_mel = log_mel_cl.len() / 80;
    let mut out = vec![-9.5f32; n_frames];
    for (t, dst) in out.iter_mut().enumerate() {
        let mt = t.min(t_mel.saturating_sub(1));
        let row = &log_mel_cl[mt * 80..(mt + 1) * 80];
        let mut sum_sq = 0.0f64;
        for &lm in row {
            let mag = f64::from(lm).exp();
            sum_sq += mag * mag;
        }
        let l2_log = sum_sq.sqrt().max(1e-5).ln() as f32;
        *dst = (1.837 * l2_log + 6.925).clamp(-10.0, 9.5);
    }
    out
}

/// Repairs isolated 1-2 frame YIN unvoiced dropouts inside continuous voiced segments.
fn bridge_f0_dropouts(f0: &mut [f32]) {
    let n = f0.len();
    if n < 4 {
        return;
    }
    let orig = f0.to_vec();
    for i in 1..n.saturating_sub(1) {
        if orig[i] <= 10.0 {
            // 1-frame gap
            if orig[i - 1] > 50.0 && orig[i + 1] > 50.0 && (orig[i - 1] - orig[i + 1]).abs() < 55.0
            {
                f0[i] = 0.5 * (orig[i - 1] + orig[i + 1]);
            } else if i + 2 < n
                && orig[i - 1] > 50.0
                && orig[i + 1] <= 10.0
                && orig[i + 2] > 50.0
                && (orig[i - 1] - orig[i + 2]).abs() < 55.0
            {
                f0[i] = orig[i - 1] * (2.0 / 3.0) + orig[i + 2] * (1.0 / 3.0);
                f0[i + 1] = orig[i - 1] * (1.0 / 3.0) + orig[i + 2] * (2.0 / 3.0);
            }
        }
    }
}

fn compute_har_80hz(
    f0_80hz: &[f32],
    source_w: &[f32; 9],
    source_b: f32,
    stft: &Stft20,
    rng: &mut StdRng,
) -> Vec<f32> {
    let t_f0 = f0_80hz.len();
    let n_wav = t_f0 * GEN_UPSAMPLE_TOTAL;
    let mut rand_ini = [0.0f32; 9];
    for r in &mut rand_ini[1..] {
        *r = rng.random::<f32>();
    }
    let mut phase_low = vec![0.0f64; t_f0 * 9];
    for h in 0..9 {
        let mult = (h + 1) as f64;
        let mut acc = 0.0f64;
        for t in 0..t_f0 {
            let mut rad = (f64::from(f0_80hz[t]) * mult / 24_000.0).rem_euclid(1.0);
            if t == 0 {
                rad += f64::from(rand_ini[h]);
            }
            acc += rad;
            phase_low[t * 9 + h] = acc * 2.0 * std::f64::consts::PI * GEN_UPSAMPLE_TOTAL as f64;
        }
    }
    let mut har_wav = vec![0.0f32; n_wav];
    let scale_f = GEN_UPSAMPLE_TOTAL as f64;
    for (s, dst) in har_wav.iter_mut().enumerate() {
        let t_uv = s / GEN_UPSAMPLE_TOTAL;
        let uv = if f0_80hz[t_uv] > 10.0 { 1.0f32 } else { 0.0f32 };
        let noise_std = if uv > 0.5 { 0.003f32 } else { 0.1f32 / 3.0 };
        let src_pos = ((s as f64 + 0.5) / scale_f - 0.5).clamp(0.0, (t_f0 - 1) as f64);
        let t0 = src_pos.floor() as usize;
        let t1 = (t0 + 1).min(t_f0 - 1);
        let frac = src_pos - t0 as f64;
        let mut acc = source_b;
        for h in 0..9 {
            let p = phase_low[t0 * 9 + h] * (1.0 - frac) + phase_low[t1 * 9 + h] * frac;
            let sine = (p.sin() as f32) * 0.1 * uv;
            let u1 = rng.random::<f32>().max(1e-7);
            let u2 = rng.random::<f32>();
            let n = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos() * noise_std;
            acc += source_w[h] * (sine + n);
        }
        *dst = acc.tanh();
    }
    stft.stft_mag_phase(&har_wav)
}

fn cosine_lr(step: usize, total: usize, warmup: usize, min_frac: f32) -> f32 {
    if step < warmup {
        return (step + 1) as f32 / warmup.max(1) as f32;
    }
    let p = (step - warmup) as f32 / total.saturating_sub(warmup).max(1) as f32;
    min_frac + (1.0 - min_frac) * 0.5 * (1.0 + (PI * p.clamp(0.0, 1.0)).cos())
}

// ============================================================================
// Two-Stage Kokoro Fine-Tuning Configuration & Runner
// ============================================================================

/// Configuration for pure-Rust two-stage `Kokoro-82M-v1.1-zh` fine-tuning.
#[derive(Debug, Clone)]
pub struct KokoroTrainConfig {
    /// Base pretrained `kokoro-v1_1-zh/model.safetensors`.
    pub base_model: PathBuf,
    /// Fixed on-manifold `[256]` style anchor (`s_ac[0..128]`, `s_pr[128..256]`).
    pub fixed_style_256: Vec<f32>,
    /// One or more `KDAT001` datasets with relative sampling weights `(path, weight)`.
    pub datasets: Vec<(PathBuf, f32)>,
    /// Output directory for trained `model.safetensors` and checkpoints.
    pub out_dir: PathBuf,
    /// Stage 1 steps (`ProsodyPredictor` duration + F0 + N adaptation).
    pub s1_steps: usize,
    /// Stage 1 learning rate.
    pub s1_lr: f32,
    /// Stage 2 steps (`Decoder` + `ISTFTNet` waveform + Mel + STFT + MPD/MRD LSGAN).
    pub s2_steps: usize,
    /// Stage 2 generator/decoder learning rate.
    pub s2_lr: f32,
    /// Stage 2 discriminator learning rate.
    pub disc_lr: f32,
    /// Steps before enabling MPD/MRD adversarial loss in Stage 2.
    pub gan_warmup_steps: usize,
    /// Peak MPD/MRD LSGAN weight in Stage 2 (`0.0` disables GAN for pure Mel+STFT decoder tuning).
    pub gan_weight: f32,
    /// Gradient accumulation micro-steps per optimizer step in Stage 2 (effective batch size).
    pub grad_accum: usize,
    /// Freeze all 82M convolutional weights in Stage 2 and adapt only the shared 128-dim acoustic
    /// style vector `s_ac` + all 34 `AdaIN` style layers (zero conv overfitting, zero buzz).
    pub adain_only: bool,
    /// Also fine-tune `generator` stage-0 (`noise_res.0` + `resblocks.0..2`, 800 Hz) convs while
    /// keeping stage-1 (`noise_res.1` + `resblocks.3..5`, 4800 Hz) convs frozen to prevent 9.6 kHz
    /// Nyquist aliasing spikes (AdaIN layers remain trainable across all stages).
    pub train_gen_stage0: bool,
    /// Also fine-tune ALL `generator` resblock conv weights (including stage-1 4800 Hz blocks).
    pub train_gen_convs: bool,
    /// Peak EMA decay applied per Stage 2 optimizer step (`0.0` disables EMA; `0.995` default).
    pub ema_decay: f32,
    /// Logging cadence in steps.
    pub log_every: usize,
    /// Checkpoint export cadence in Stage 2 (0 disables intermediate checkpoints).
    pub save_every: usize,
    /// RNG seed.
    pub seed: u64,
}

struct CachedItem {
    x_dur: Vec<f32>,
    dur_gt: Vec<f32>,
    shared: Vec<f32>,
    asr: Vec<f32>,
    f0_gt: Vec<f32>,
    n_gt: Vec<f32>,
    wav_gt: Vec<f32>,
    l_frames: usize,
    weight: f32,
}

fn export_merged_model(
    base_model_path: &Path,
    updates: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    out_path: &Path,
) -> Result<()> {
    let base_bytes = std::fs::read(base_model_path)?;
    let base_st = SafeTensors::deserialize(&base_bytes)
        .map_err(|e| AudioTrainError::SafeTensors(format!("base parse: {e}")))?;

    let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    for name in base_st.names() {
        let tv = base_st
            .tensor(name)
            .map_err(|e| AudioTrainError::SafeTensors(format!("{e}")))?;
        owned.insert(name.to_string(), (tv.shape().to_vec(), tv.data().to_vec()));
    }
    for (k, (sh, vals)) in updates {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        owned.insert(k.clone(), (sh.clone(), raw));
    }
    let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (k, (sh, raw)) in &owned {
        let tv = TensorView::new(Dtype::F32, sh.clone(), raw)
            .map_err(|e| AudioTrainError::SafeTensors(format!("view {k}: {e}")))?;
        views.insert(k.clone(), tv);
    }
    let bytes = safetensors::serialize(&views, None)
        .map_err(|e| AudioTrainError::SafeTensors(format!("serialize: {e}")))?;
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(out_path, bytes)?;
    Ok(())
}

/// Runs complete two-stage pure-Rust GPU fine-tuning of `Kokoro-82M-v1.1-zh`.
///
/// # Errors
/// Propagates dataset I/O, safetensors, or GPU execution errors.
pub fn run_kokoro_training<B: TrainBackend>(
    dev: Arc<B>,
    cfg: &KokoroTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<PathBuf> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    if cfg.fixed_style_256.len() != 256 {
        return Err(AudioTrainError::InvalidArg(
            "fixed_style_256 must have length 256".into(),
        ));
    }
    let ops = dev.load_audio_ops()?;
    let base_bytes = std::fs::read(&cfg.base_model)?;
    let st = SafeTensors::deserialize(&base_bytes)
        .map_err(|e| AudioTrainError::SafeTensors(format!("base kokoro: {e}")))?;

    // 1. Pre-extract frozen front-end features using KokoroModel + calibrated Kokoro N energy
    on_log("[kokoro-train] loading base Kokoro model to cache frozen front-end features...");
    let mut cached: Vec<CachedItem> = Vec::new();
    {
        let frozen = KokoroModel::load(Arc::clone(&dev), &cfg.base_model)?;
        let mel_ext = GpuMelExtractor::new(dev.as_ref())?;
        let s_pr = &cfg.fixed_style_256[STYLE_D..2 * STYLE_D];
        for (ds_path, weight) in &cfg.datasets {
            let exs: Vec<KokoroExample> = load_kdat(ds_path)?;
            let mut kept = 0usize;
            for ex in exs {
                if ex.ids.len() < 4 || ex.ids.len() > 480 || ex.dur.len() != ex.ids.len() {
                    continue;
                }
                let dur_u: Vec<usize> = ex.dur.iter().map(|&d| d.max(1) as usize).collect();
                let l_frames: usize = dur_u.iter().sum();
                if l_frames < WIN_L + 2 || ex.wav.len() < l_frames * 600 {
                    continue;
                }
                let (x_dur, shared, asr) = frozen.extract_frozen_features(&ex.ids, &dur_u, s_pr)?;
                let mut f0_gt = vec![0.0f32; 2 * l_frames];
                let n_copy = (2 * l_frames).min(ex.f0.len());
                f0_gt[..n_copy].copy_from_slice(&ex.f0[..n_copy]);
                bridge_f0_dropouts(&mut f0_gt);
                let mut wav_gt = ex.wav[..l_frames * 600].to_vec();
                let peak = wav_gt.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
                if peak > 2.0 {
                    // Auto-normalize int16-scale PCM waveforms stored as f32 into [-1, 1]
                    let denom = if peak <= 40_000.0 { 32_768.0 } else { peak };
                    for v in &mut wav_gt {
                        *v /= denom;
                    }
                }
                // Loudness-match active waveform RMS to Kokoro's ~0.065 reference scale so all
                // datasets align cleanly with frozen `predictor.N` without clipping.
                let rms = (wav_gt.iter().map(|&x| x * x).sum::<f32>() / wav_gt.len().max(1) as f32)
                    .sqrt();
                if rms > 1e-4 {
                    let post_peak = wav_gt
                        .iter()
                        .map(|x| x.abs())
                        .fold(0.0f32, f32::max)
                        .max(1e-5);
                    let gain = (0.065 / rms).clamp(0.35, 3.5).min(0.95 / post_peak);
                    for v in &mut wav_gt {
                        *v *= gain;
                    }
                }
                let wav_b = dev.buffer_from_slice(&wav_gt)?;
                let log_mel = mel_ext.extract_host(dev.as_ref(), &ops, &wav_b, 1, wav_gt.len())?;
                let n_gt = compute_kokoro_n_from_mel(&log_mel, 2 * l_frames);
                cached.push(CachedItem {
                    x_dur,
                    dur_gt: dur_u.iter().map(|&d| d as f32).collect(),
                    shared,
                    asr,
                    f0_gt,
                    n_gt,
                    wav_gt,
                    l_frames,
                    weight: *weight,
                });
                kept += 1;
            }
            on_log(&format!(
                "[kokoro-train] cached {kept} aligned items from {} (weight={weight:.2})",
                ds_path.display()
            ));
        }
    }
    if cached.is_empty() {
        return Err(AudioTrainError::InvalidArg(
            "no valid aligned examples for Kokoro training".into(),
        ));
    }

    // Build weighted sampling CDF
    let mut cdf = Vec::with_capacity(cached.len());
    let mut w_sum = 0.0f32;
    for it in &cached {
        w_sum += it.weight.max(0.01);
        cdf.push(w_sum);
    }
    let pick_idx = |rng: &mut StdRng| -> usize {
        let r = rng.random::<f32>() * w_sum;
        cdf.partition_point(|&v| v < r).min(cached.len() - 1)
    };

    let mut updates: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let mut rng = StdRng::seed_from_u64(cfg.seed);

    // ========================================================================
    // STAGE 1: ProsodyPredictor Adaptation (duration_proj + voiced-only F0; N stays frozen!)
    // ========================================================================
    if cfg.s1_steps > 0 {
        on_log(&format!(
            "[kokoro-train] Stage 1: ProsodyPredictor adaptation ({} steps, lr={:.1e}, voiced-F0 \
             + frozen N)...",
            cfg.s1_steps, cfg.s1_lr
        ));
        let s_pr_buf = dev.buffer_from_slice(&cfg.fixed_style_256[STYLE_D..2 * STYLE_D])?;
        let dur_proj = TrainLinear::load(
            dev.as_ref(),
            &st,
            "predictor.duration_proj.linear_layer",
            512,
            50,
        )?;
        let f0_blks = [
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "predictor.F0.0", 512, 512, false)?,
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "predictor.F0.1", 512, 256, true)?,
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "predictor.F0.2", 256, 256, false)?,
        ];
        let f0_proj =
            TrainConv1d::load(dev.as_ref(), &st, "predictor.F0_proj", false, true, 1, 0, 1)?;

        // Pre-cache base F0 & duration predictions once so unvoiced consonants stay anchored to
        // pristine 0 Hz and phoneme durations cannot be crushed below safe intelligibility bounds
        let mut f0_base_cache: Vec<Vec<f32>> = Vec::with_capacity(cached.len());
        let mut dur_base_cache: Vec<Vec<f32>> = Vec::with_capacity(cached.len());
        for it in &cached {
            let t_tok = it.dur_gt.len();
            let x_dur_buf = dev.buffer_from_slice(&it.x_dur)?;
            let d_logits_buf = dur_proj.forward(dev.as_ref(), &ops, &x_dur_buf, t_tok, true)?;
            let d_logits: Vec<f32> = d_logits_buf.to_vec()?;
            let mut base_d = Vec::with_capacity(t_tok);
            for t in 0..t_tok {
                let mut pred = 0.0f32;
                for k in 0..50 {
                    pred += 1.0 / (1.0 + (-d_logits[t * 50 + k]).exp());
                }
                base_d.push(pred);
            }
            dur_base_cache.push(base_d);

            let l = it.l_frames;
            let shared_buf = dev.buffer_from_slice(&it.shared)?;
            let (h0, _) = f0_blks[0].forward(dev.as_ref(), &ops, &shared_buf, l, &s_pr_buf)?;
            let (h1, _) = f0_blks[1].forward(dev.as_ref(), &ops, &h0, l, &s_pr_buf)?;
            let (h2, _) = f0_blks[2].forward(dev.as_ref(), &ops, &h1, 2 * l, &s_pr_buf)?;
            let (_, out, _) = f0_proj.forward(dev.as_ref(), &ops, &h2, 2 * l, true)?;
            f0_base_cache.push(out.to_vec()?);
        }

        let mut dur_refs: Vec<&GpuParam<B>> = Vec::new();
        dur_proj.collect_params(&mut dur_refs);
        let mut f0_refs: Vec<&GpuParam<B>> = Vec::new();
        for b in &f0_blks {
            b.collect_params(&mut f0_refs);
        }
        f0_proj.collect_params(&mut f0_refs);
        let opt_dur = DeviceAdamWWorkspace::new(dev.as_ref(), dur_refs.len())?;
        let opt_f0 = DeviceAdamWWorkspace::new(dev.as_ref(), f0_refs.len())?;

        let (mut loss_dur_acc, mut loss_f0_acc, mut loss_uv_acc) = (0.0f64, 0.0f64, 0.0f64);
        let mut log_cnt = 0usize;

        for step in 0..cfg.s1_steps {
            let idx = pick_idx(&mut rng);
            let it = &cached[idx];
            let f0_base = &f0_base_cache[idx];
            let dur_base = &dur_base_cache[idx];
            let t_tok = it.dur_gt.len();
            let l = it.l_frames;

            // Zero grads
            {
                let mut enc = dev.begin_batch()?;
                for p in dur_refs.iter().chain(f0_refs.iter()) {
                    ops.fill(&mut enc, p.g.view(), p.len, 0.0)?;
                }
                enc.commit_and_wait()?;
            }

            // 1a. Duration loss: sum_k sigmoid(logits[t, k]) vs bounded target duration.
            // Anchor BOS/EOS (`t == 0`, `t + 1 == t_tok`) to pretrained durations so leading/
            // trailing recording silence never crushes the first or last spoken word, and clamp
            // interior phoneme targets to `[0.78, 1.25] * dur_base` so cadence adapts naturally
            // without clipping syllables.
            let x_dur_buf = dev.buffer_from_slice(&it.x_dur)?;
            let logits_buf = dur_proj.forward(dev.as_ref(), &ops, &x_dur_buf, t_tok, true)?;
            let logits: Vec<f32> = logits_buf.to_vec()?;
            let mut d_logits = vec![0.0f32; t_tok * 50];
            let mut dur_loss = 0.0f64;
            for t in 0..t_tok {
                let mut pred = 0.0f32;
                let mut sigs = [0.0f32; 50];
                for k in 0..50 {
                    let s = 1.0 / (1.0 + (-logits[t * 50 + k]).exp());
                    sigs[k] = s;
                    pred += s;
                }
                let base_t = dur_base[t];
                let tgt = if t == 0 || t + 1 == t_tok {
                    base_t
                } else {
                    it.dur_gt[t].clamp(0.78 * base_t, 1.25 * base_t)
                };
                let diff = pred - tgt;
                dur_loss += f64::from(diff.abs());
                // Protect head & tail spoken tokens against premature clipping when pred > tgt
                // (shrinking)
                let edge_guard = if (t < 4 || t + 4 >= t_tok) && diff > 0.0 {
                    0.05f32
                } else {
                    1.0f32
                };
                let g = edge_guard
                    * (if diff.abs() < 0.5 {
                        diff / 0.5
                    } else {
                        diff.signum()
                    })
                    / t_tok as f32;
                for k in 0..50 {
                    d_logits[t * 50 + k] = g * sigs[k] * (1.0 - sigs[k]);
                }
            }
            let d_logits_buf = dev.buffer_from_slice(&d_logits)?;
            dur_proj.backward(dev.as_ref(), &ops, &x_dur_buf, &d_logits_buf, t_tok, false)?;

            // 1b. F0 branch: supervise target F0 ONLY on voiced GT frames (55..300 Hz) and anchor
            // unvoiced base frames (<15 Hz) to f0_base so consonants stay crisp with zero buzz!
            let shared_buf = dev.buffer_from_slice(&it.shared)?;
            let (f0_h0, fc0) = f0_blks[0].forward(dev.as_ref(), &ops, &shared_buf, l, &s_pr_buf)?;
            let (f0_h1, fc1) = f0_blks[1].forward(dev.as_ref(), &ops, &f0_h0, l, &s_pr_buf)?;
            let (f0_h2, fc2) = f0_blks[2].forward(dev.as_ref(), &ops, &f0_h1, 2 * l, &s_pr_buf)?;
            let (f0_col, f0_out, _) = f0_proj.forward(dev.as_ref(), &ops, &f0_h2, 2 * l, true)?;
            let f0_pred: Vec<f32> = f0_out.to_vec()?;
            let mut d_f0 = vec![0.0f32; 2 * l];
            let (mut f0_v_loss, mut f0_v_cnt, mut df0_loss, mut df0_cnt, mut uv_loss, mut uv_cnt) =
                (0.0f64, 0usize, 0.0f64, 0usize, 0.0f64, 0usize);
            let is_voiced_i = |idx: usize| -> bool {
                it.f0_gt[idx] > 55.0 && it.f0_gt[idx] < 300.0 && f0_base[idx] > 20.0
            };
            for i in 0..(2 * l) {
                if is_voiced_i(i) {
                    let diff = f0_pred[i] - it.f0_gt[i];
                    f0_v_loss += f64::from(diff.abs());
                    f0_v_cnt += 1;
                    let g = if diff.abs() < 8.0 {
                        diff / 8.0
                    } else {
                        diff.signum()
                    };
                    d_f0[i] += 0.04 * g / (2 * l) as f32;
                    // First-derivative pitch slope loss (df0, weight 2.0x) for natural sentence
                    // melody
                    if i > 0 && is_voiced_i(i - 1) {
                        let dpred = f0_pred[i] - f0_pred[i - 1];
                        let dgt = it.f0_gt[i] - it.f0_gt[i - 1];
                        let dd = dpred - dgt;
                        df0_loss += f64::from(dd.abs());
                        df0_cnt += 1;
                        let gd = if dd.abs() < 4.0 {
                            dd / 4.0
                        } else {
                            dd.signum()
                        };
                        let s_df0 = 0.08 * gd / (2 * l) as f32;
                        d_f0[i] += s_df0;
                        d_f0[i - 1] -= s_df0;
                    }
                } else if f0_base[i] < 15.0 {
                    let diff = f0_pred[i] - f0_base[i];
                    uv_loss += f64::from(diff.abs());
                    uv_cnt += 1;
                    let g = if diff.abs() < 2.0 {
                        diff / 2.0
                    } else {
                        diff.signum()
                    };
                    d_f0[i] += 0.04 * g / (2 * l) as f32;
                }
            }
            let _ = (df0_loss, df0_cnt);
            let d_f0_buf = dev.buffer_from_slice(&d_f0)?;
            let df0_h2 =
                f0_proj.backward(dev.as_ref(), &ops, &f0_col, &d_f0_buf, 2 * l, 2 * l, true)?;
            let df0_h1 =
                f0_blks[2].backward(dev.as_ref(), &ops, &f0_h1, &s_pr_buf, &df0_h2, &fc2)?;
            let df0_h0 =
                f0_blks[1].backward(dev.as_ref(), &ops, &f0_h0, &s_pr_buf, &df0_h1, &fc1)?;
            let _ =
                f0_blks[0].backward(dev.as_ref(), &ops, &shared_buf, &s_pr_buf, &df0_h0, &fc0)?;

            // AdamW step (dur_proj gets 1.5x LR with bounded targets + head/tail guard so cadence
            // adapts cleanly without swallowing opening/closing syllables)
            let lr_f0 = cfg.s1_lr * cosine_lr(step, cfg.s1_steps, cfg.s1_steps.min(40), 0.1);
            let lr_dur =
                (cfg.s1_lr * 1.5) * cosine_lr(step, cfg.s1_steps, cfg.s1_steps.min(40), 0.1);
            {
                let mut enc = dev.begin_batch()?;
                opt_dur.encode_step(
                    &mut enc,
                    &ops,
                    &dur_refs,
                    (step + 1) as u64,
                    lr_dur,
                    0.9,
                    0.99,
                    1e-8,
                    1e-4,
                    5.0,
                )?;
                opt_f0.encode_step(
                    &mut enc,
                    &ops,
                    &f0_refs,
                    (step + 1) as u64,
                    lr_f0,
                    0.9,
                    0.99,
                    1e-8,
                    1e-4,
                    5.0,
                )?;
                enc.commit_and_wait()?;
            }

            loss_dur_acc += dur_loss / t_tok as f64;
            loss_f0_acc += f0_v_loss / f0_v_cnt.max(1) as f64;
            loss_uv_acc += uv_loss / uv_cnt.max(1) as f64;
            log_cnt += 1;
            if (step + 1) % cfg.log_every == 0 || step + 1 == cfg.s1_steps {
                on_log(&format!(
                    "[S1 step {:4}/{}] dur_mae={:.3} voiced_f0_mae={:.2}Hz uv_anchor_mae={:.2}Hz \
                     lr={:.2e}",
                    step + 1,
                    cfg.s1_steps,
                    loss_dur_acc / log_cnt as f64,
                    loss_f0_acc / log_cnt as f64,
                    loss_uv_acc / log_cnt as f64,
                    lr_f0
                ));
                loss_dur_acc = 0.0;
                loss_f0_acc = 0.0;
                loss_uv_acc = 0.0;
                log_cnt = 0;
            }
        }

        dur_proj.export(&mut updates)?;
        for b in &f0_blks {
            b.export(&mut updates)?;
        }
        f0_proj.export(&mut updates)?;
        let s1_path = cfg.out_dir.join("kokoro_s1.safetensors");
        export_merged_model(&cfg.base_model, &updates, &s1_path)?;
        on_log(&format!(
            "[kokoro-train] exported Stage 1 checkpoint -> {}",
            s1_path.display()
        ));
    }

    // ========================================================================
    // STAGE 2: Decoder + ISTFTNet Voice Reconstruction (Mel + STFT + MPD/MRD LSGAN)
    // ========================================================================
    if cfg.s2_steps > 0 {
        on_log(&format!(
            "[kokoro-train] Stage 2: Decoder voice reconstruction ({} steps, lr={:.1e}, \
             adain_only={}, gen_s0={}, gen_all={}, ema={:.3})...",
            cfg.s2_steps,
            cfg.s2_lr,
            cfg.adain_only,
            cfg.train_gen_stage0,
            cfg.train_gen_convs,
            cfg.ema_decay
        ));
        let s_ac_init = cfg.fixed_style_256[..STYLE_D].to_vec();
        let s_ac_param = GpuParam::new(dev.as_ref(), "s_ac", vec![STYLE_D], &s_ac_init, false)?;
        let f0_conv = TrainConv1d::load(dev.as_ref(), &st, "decoder.F0_conv", true, true, 2, 1, 1)?;
        let n_conv = TrainConv1d::load(dev.as_ref(), &st, "decoder.N_conv", true, true, 2, 1, 1)?;
        let asr_res_conv =
            TrainConv1d::load(dev.as_ref(), &st, "decoder.asr_res.0", true, true, 1, 0, 1)?;
        let encode =
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.encode", 514, 1024, false)?;
        let decodes = [
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.0", 1090, 1024, false)?,
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.1", 1090, 1024, false)?,
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.2", 1090, 1024, false)?,
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.3", 1090, 512, true)?,
        ];

        // Generator (frozen ups/noise_convs/conv_post by default; AdaIN style layers always
        // trainable!)
        let (_, sw_vec) = read_f32_tensor(&st, "decoder.generator.m_source.l_linear.weight")?;
        let (_, sb_vec) = read_f32_tensor(&st, "decoder.generator.m_source.l_linear.bias")?;
        let mut source_w = [0.0f32; 9];
        source_w.copy_from_slice(&sw_vec[..9]);
        let source_b = sb_vec[0];

        let up_specs = [
            (512usize, 256usize, 20usize, 10usize, 5usize),
            (256, 128, 12, 6, 3),
        ];
        let mut up_w = Vec::with_capacity(2);
        let mut up_b = Vec::with_capacity(2);
        for (i, &(ci, co, k, _, _)) in up_specs.iter().enumerate() {
            let (_, uw) = fold_weight_norm_dim0(&st, &format!("decoder.generator.ups.{i}"))?;
            let (_, ub) = read_f32_tensor(&st, &format!("decoder.generator.ups.{i}.bias"))?;
            up_w.push(GpuParam::new(
                dev.as_ref(),
                format!("up{i}.w"),
                vec![ci, co, k],
                &uw,
                true,
            )?);
            up_b.push(GpuParam::new(
                dev.as_ref(),
                format!("up{i}.b"),
                vec![co],
                &ub,
                false,
            )?);
        }
        let noise_convs = [
            TrainConv1d::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_convs.0",
                false,
                true,
                6,
                3,
                1,
            )?,
            TrainConv1d::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_convs.1",
                false,
                true,
                1,
                0,
                1,
            )?,
        ];
        let train_s0_convs = (cfg.train_gen_stage0 || cfg.train_gen_convs) && !cfg.adain_only;
        let train_s1_convs = cfg.train_gen_convs && !cfg.adain_only;
        let noise_res = [
            TrainAdaInResBlock1::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_res.0",
                256,
                7,
                train_s0_convs,
            )?,
            TrainAdaInResBlock1::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_res.1",
                128,
                11,
                train_s1_convs,
            )?,
        ];
        let rb_specs = [(256, 3), (256, 7), (256, 11), (128, 3), (128, 7), (128, 11)];
        let mut resblocks = Vec::with_capacity(6);
        for (i, &(c, k)) in rb_specs.iter().enumerate() {
            let train_c = if i < 3 {
                train_s0_convs
            } else {
                train_s1_convs
            };
            resblocks.push(TrainAdaInResBlock1::load(
                dev.as_ref(),
                &st,
                &format!("decoder.generator.resblocks.{i}"),
                c,
                k,
                train_c,
            )?);
        }
        let conv_post = TrainConv1d::load(
            dev.as_ref(),
            &st,
            "decoder.generator.conv_post",
            true,
            true,
            1,
            3,
            1,
        )?;
        let stft20 = Stft20::new();

        // Collect trainable generator/decoder params.
        let mut g_params: Vec<&GpuParam<B>> = Vec::new();
        if cfg.adain_only {
            encode.collect_adain_params(&mut g_params);
            for d in &decodes {
                d.collect_adain_params(&mut g_params);
            }
        } else {
            f0_conv.collect_params(&mut g_params);
            n_conv.collect_params(&mut g_params);
            asr_res_conv.collect_params(&mut g_params);
            encode.collect_params(&mut g_params);
            for d in &decodes {
                d.collect_params(&mut g_params);
            }
        }
        for nr in &noise_res {
            nr.collect_params(&mut g_params);
        }
        for rb in &resblocks {
            rb.collect_params(&mut g_params);
        }
        let opt_g = DeviceAdamWWorkspace::new(dev.as_ref(), g_params.len())?;
        let s_params: Vec<&GpuParam<B>> = vec![&s_ac_param];
        let opt_s = DeviceAdamWWorkspace::new(dev.as_ref(), 1)?;

        // Optional GPU-side EMA shadow weights for all Stage 2 trainable params + s_ac
        let use_ema = cfg.ema_decay > 0.0 && cfg.ema_decay < 1.0;
        let mut ema_g: Vec<B::Buffer> = Vec::new();
        let mut live_g: Vec<B::Buffer> = Vec::new();
        let ema_s = if use_ema {
            for p in &g_params {
                let b_e = alloc_f32(dev.as_ref(), p.len, false)?;
                let b_l = alloc_f32(dev.as_ref(), p.len, false)?;
                ema_g.push(b_e);
                live_g.push(b_l);
            }
            let es = alloc_f32(dev.as_ref(), STYLE_D, true)?;
            let mut enc = dev.begin_batch()?;
            for (p, eb) in g_params.iter().zip(ema_g.iter()) {
                ops.axpby(&mut enc, p.w.view(), p.w.view(), eb.view(), p.len, 1.0, 0.0)?;
            }
            ops.axpby(
                &mut enc,
                s_ac_param.w.view(),
                s_ac_param.w.view(),
                es.view(),
                STYLE_D,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
            Some(es)
        } else {
            None
        };

        // Losses & Discriminator (100% native GPU!)
        let mel_ext = GpuMelExtractor::new(dev.as_ref())?;
        let spec_loss = GpuMultiResSpecLoss::new(dev.as_ref())?;
        let disc = CombinedDisc::new(dev.as_ref(), 32, 32, cfg.seed + 77)?;
        let d_params = disc.params();
        let opt_d = DeviceAdamWWorkspace::new(dev.as_ref(), d_params.len())?;

        let mws_r = mel_ext.alloc_workspace(dev.as_ref(), 1, WIN_WAV)?;
        let mws_f = mel_ext.alloc_workspace(dev.as_ref(), 1, WIN_WAV)?;
        let sws = spec_loss.alloc_workspace(dev.as_ref(), 1, WIN_WAV)?;
        let dws_r = disc.alloc_workspace(dev.as_ref(), 1, WIN_WAV)?;
        let dws_f = disc.alloc_workspace(dev.as_ref(), 1, WIN_WAV)?;
        let d_wav_buf = alloc_f32(dev.as_ref(), WIN_WAV, true)?;

        let (mut mel_acc, mut spec_acc, mut adv_acc, mut fm_acc, mut dl_acc) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut lcnt = 0usize;
        let grad_accum = cfg.grad_accum.max(1);
        let total_opt_steps = cfg.s2_steps.div_ceil(grad_accum).max(1);
        let mut opt_step = 0usize;

        for step in 0..cfg.s2_steps {
            let it = &cached[pick_idx(&mut rng)];
            let max_s = it.l_frames - WIN_L;
            let l0 = if max_s > 0 {
                rng.random_range(0..=max_s)
            } else {
                0
            };

            let asr_win = &it.asr[l0 * 512..(l0 + WIN_L) * 512];
            let f0_win = &it.f0_gt[l0 * 2..(l0 + WIN_L) * 2];
            let n_win = &it.n_gt[l0 * 2..(l0 + WIN_L) * 2];
            let wav_win = &it.wav_gt[l0 * 600..(l0 + WIN_L) * 600];

            // Zero G & s_ac grads at the start of each accumulation window
            if step % grad_accum == 0 {
                let mut enc = dev.begin_batch()?;
                for p in &g_params {
                    ops.fill(&mut enc, p.g.view(), p.len, 0.0)?;
                }
                ops.fill(&mut enc, s_ac_param.g.view(), s_ac_param.len, 0.0)?;
                enc.commit_and_wait()?;
            }
            let s_ac_buf = &s_ac_param.w;

            // Trainable decoder feature prep (save im2col caches for exact backward)
            let asr_buf = dev.buffer_from_slice(asr_win)?;
            let f0_buf = dev.buffer_from_slice(f0_win)?;
            let n_buf = dev.buffer_from_slice(n_win)?;
            let (f0_col, f0_ds_b, _) =
                f0_conv.forward(dev.as_ref(), &ops, &f0_buf, 2 * WIN_L, true)?;
            let (n_col, n_ds_b, _) = n_conv.forward(dev.as_ref(), &ops, &n_buf, 2 * WIN_L, true)?;
            let (asr_res_col, asr_res_b, _) =
                asr_res_conv.forward(dev.as_ref(), &ops, &asr_buf, WIN_L, true)?;
            let f0_ds: Vec<f32> = f0_ds_b.to_vec()?;
            let n_ds: Vec<f32> = n_ds_b.to_vec()?;
            let asr_res: Vec<f32> = asr_res_b.to_vec()?;

            // encode
            let mut enc_in = Vec::with_capacity(WIN_L * 514);
            for t in 0..WIN_L {
                enc_in.extend_from_slice(&asr_win[t * 512..(t + 1) * 512]);
                enc_in.push(f0_ds[t]);
                enc_in.push(n_ds[t]);
            }
            let enc_in_buf = dev.buffer_from_slice(&enc_in)?;
            let (enc_out, enc_cache) =
                encode.forward(dev.as_ref(), &ops, &enc_in_buf, WIN_L, s_ac_buf)?;

            // decode[0..4]
            let mut dec_ins = Vec::with_capacity(4);
            let mut dec_caches = Vec::with_capacity(4);
            let mut cur_x = enc_out;
            for d_blk in &decodes {
                let x_h: Vec<f32> = cur_x.to_vec()?;
                let mut dec_in = Vec::with_capacity(WIN_L * 1090);
                for t in 0..WIN_L {
                    dec_in.extend_from_slice(&x_h[t * 1024..(t + 1) * 1024]);
                    dec_in.extend_from_slice(&asr_res[t * 64..(t + 1) * 64]);
                    dec_in.push(f0_ds[t]);
                    dec_in.push(n_ds[t]);
                }
                let dib = dev.buffer_from_slice(&dec_in)?;
                let (nx, dc) = d_blk.forward(dev.as_ref(), &ops, &dib, WIN_L, s_ac_buf)?;
                dec_ins.push(dib);
                dec_caches.push(dc);
                cur_x = nx;
            }
            // cur_x is [2 * WIN_L, 512]

            // Generator forward
            let har = compute_har_80hz(f0_win, &source_w, source_b, &stft20, &mut rng);
            let har_frames = har.len() / 22;
            let har_buf = dev.buffer_from_slice(&har)?;

            let mut gen_stage_inputs = Vec::with_capacity(2);
            let mut gen_lrelus = Vec::with_capacity(2);
            let mut gen_nc_cols = Vec::with_capacity(2);
            let mut gen_nr_caches = Vec::with_capacity(2);
            let mut gen_rb_caches = Vec::with_capacity(6);
            let mut gen_t_in = [0usize; 2];
            let mut gen_t_stage = [0usize; 2];

            let mut gx = cur_x;
            let mut t_gx = 2 * WIN_L;
            let mut c_gx = 512usize;
            for i in 0..2 {
                gen_t_in[i] = t_gx;
                let (ci, co, up_k, up_s, up_pad) = up_specs[i];
                let lrelu = alloc_f32(dev.as_ref(), t_gx * c_gx, false)?;
                let t_up = (t_gx - 1) * up_s + up_k - 2 * up_pad;
                let col_scr = alloc_f32(dev.as_ref(), t_gx * co * up_k, false)?;
                let up_out = alloc_f32(dev.as_ref(), t_up * co, i == 1)?;
                {
                    let mut enc = dev.begin_batch()?;
                    ops.leaky_relu_fwd(&mut enc, gx.view(), lrelu.view(), t_gx * c_gx, 0.1)?;
                    ops.conv_transpose_1d_fwd(
                        &mut enc,
                        lrelu.view(),
                        up_w[i].w.view(),
                        up_b[i].w.view(),
                        col_scr.view(),
                        up_out.view(),
                        1,
                        t_gx,
                        ci,
                        co,
                        up_k,
                        up_s,
                        up_pad,
                    )?;
                    enc.commit_and_wait()?;
                }
                let (up_ready, t_st) = if i == 1 {
                    let uh: Vec<f32> = up_out.to_vec()?;
                    let mut padded = Vec::with_capacity((t_up + 1) * co);
                    padded.extend_from_slice(&uh[co..2 * co]);
                    padded.extend_from_slice(&uh);
                    (dev.buffer_from_slice(&padded)?, t_up + 1)
                } else {
                    (up_out, t_up)
                };
                gen_t_stage[i] = t_st;
                let (nc_col, ns_c, _) =
                    noise_convs[i].forward(dev.as_ref(), &ops, &har_buf, har_frames, false)?;
                let (ns_r, nrc) =
                    noise_res[i].forward(dev.as_ref(), &ops, &ns_c, t_st, s_ac_buf)?;
                let stage_in = alloc_f32(dev.as_ref(), t_st * co, false)?;
                {
                    let mut enc = dev.begin_batch()?;
                    ops.axpby(
                        &mut enc,
                        up_ready.view(),
                        ns_r.view(),
                        stage_in.view(),
                        t_st * co,
                        1.0,
                        1.0,
                    )?;
                    enc.commit_and_wait()?;
                }
                let (rb0, c0) =
                    resblocks[i * 3].forward(dev.as_ref(), &ops, &stage_in, t_st, s_ac_buf)?;
                let (rb1, c1) =
                    resblocks[i * 3 + 1].forward(dev.as_ref(), &ops, &stage_in, t_st, s_ac_buf)?;
                let (rb2, c2) =
                    resblocks[i * 3 + 2].forward(dev.as_ref(), &ops, &stage_in, t_st, s_ac_buf)?;
                let stage_out = alloc_f32(dev.as_ref(), t_st * co, false)?;
                {
                    let mut enc = dev.begin_batch()?;
                    ops.axpby(
                        &mut enc,
                        rb0.view(),
                        rb1.view(),
                        stage_out.view(),
                        t_st * co,
                        1.0 / 3.0,
                        1.0 / 3.0,
                    )?;
                    ops.axpby(
                        &mut enc,
                        stage_out.view(),
                        rb2.view(),
                        stage_out.view(),
                        t_st * co,
                        1.0,
                        1.0 / 3.0,
                    )?;
                    enc.commit_and_wait()?;
                }
                gen_stage_inputs.push(gx);
                gen_lrelus.push(lrelu);
                gen_nc_cols.push(nc_col);
                gen_nr_caches.push(nrc);
                gen_rb_caches.push(c0);
                gen_rb_caches.push(c1);
                gen_rb_caches.push(c2);
                gx = stage_out;
                t_gx = t_st;
                c_gx = co;
            }

            let post_act = alloc_f32(dev.as_ref(), t_gx * c_gx, false)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.leaky_relu_fwd(&mut enc, gx.view(), post_act.view(), t_gx * c_gx, 0.01)?;
                enc.commit_and_wait()?;
            }
            let (post_col, post_out, post_t) =
                conv_post.forward(dev.as_ref(), &ops, &post_act, t_gx, true)?;
            let spec_raw: Vec<f32> = post_out.to_vec()?;
            let (wav_fake, win_acc) = stft20.istft_fwd(&spec_raw, post_t);

            // Losses + optional Discriminator on GPU!
            let wav_real_buf = dev.buffer_from_slice(wav_win)?;
            let wav_fake_buf = dev.buffer_from_slice(&wav_fake[..WIN_WAV])?;
            let is_log = (step + 1) % cfg.log_every == 0 || step + 1 == cfg.s2_steps;
            let lr_scale = cosine_lr(opt_step, total_opt_steps, total_opt_steps.min(50), 0.1);
            let gan_w = if cfg.gan_weight > 0.0 && step >= cfg.gan_warmup_steps {
                cfg.gan_weight * ((step - cfg.gan_warmup_steps + 1) as f32 / 150.0).min(1.0)
            } else {
                0.0
            };
            let inv_acc = 1.0 / grad_accum as f32;

            {
                let mut enc = dev.begin_batch()?;
                if gan_w > 0.0 {
                    disc.encode_d_step_lsgan(
                        &mut enc,
                        &ops,
                        wav_real_buf.view(),
                        wav_fake_buf.view(),
                        &dws_r,
                        &dws_f,
                        is_log,
                    )?;
                    opt_d.encode_step(
                        &mut enc,
                        &ops,
                        &d_params,
                        (step + 1) as u64,
                        cfg.disc_lr * lr_scale,
                        0.8,
                        0.99,
                        1e-8,
                        0.0,
                        10.0,
                    )?;
                    disc.encode_g_step_lsgan(
                        &mut enc,
                        &ops,
                        wav_real_buf.view(),
                        wav_fake_buf.view(),
                        &dws_r,
                        &dws_f,
                        d_wav_buf.view(),
                        gan_w * 1.0,
                        gan_w * 2.0,
                        0.0,
                        is_log,
                    )?;
                } else {
                    ops.fill(&mut enc, d_wav_buf.view(), WIN_WAV, 0.0)?;
                }
                mel_ext.encode_extract(&mut enc, &ops, wav_real_buf.view(), &mws_r)?;
                mel_ext.encode_extract(&mut enc, &ops, wav_fake_buf.view(), &mws_f)?;
                mel_ext.encode_mel_l1_from_ws(
                    &mut enc,
                    &ops,
                    &mws_f,
                    &mws_r,
                    d_wav_buf.view(),
                    45.0,
                    1.0,
                )?;
                spec_loss.encode_loss_and_grad(
                    &mut enc,
                    &ops,
                    wav_fake_buf.view(),
                    wav_real_buf.view(),
                    &sws,
                    15.0,
                )?;
                ops.axpby(
                    &mut enc,
                    d_wav_buf.view(),
                    sws.d_wav.view(),
                    d_wav_buf.view(),
                    WIN_WAV,
                    inv_acc,
                    inv_acc,
                )?;
                enc.commit_and_wait()?;
            }

            if step == 0 || is_log {
                let ml: f32 = mws_f.loss_buf.to_vec()?[0];
                let sl = sws.read_loss()?;
                let (adv, fm) = if gan_w > 0.0 {
                    dws_f.read_loss_g()?
                } else {
                    (0.0, 0.0)
                };
                let dl = if gan_w > 0.0 {
                    dws_r.read_loss_d()?
                } else {
                    0.0
                };
                if !ml.is_finite() || !sl.is_finite() || !adv.is_finite() || !fm.is_finite() {
                    return Err(AudioTrainError::InvalidArg(format!(
                        "Stage 2 non-finite loss at step {step}: mel={ml} spec={sl} adv={adv} \
                         fm={fm}"
                    )));
                }
                if step == 0 {
                    let rms_r =
                        (wav_win.iter().map(|&x| x * x).sum::<f32>() / wav_win.len() as f32).sqrt();
                    let rms_f = (wav_fake[..WIN_WAV].iter().map(|&x| x * x).sum::<f32>()
                        / WIN_WAV as f32)
                        .sqrt();
                    let f0_max = f0_win.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let n_min = n_win.iter().copied().fold(f32::INFINITY, f32::min);
                    let n_max = n_win.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let spec_max = spec_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    on_log(&format!(
                        "[S2 step    0 sanity] mel={ml:.4} spec={sl:.4} rms_r={rms_r:.4} \
                         rms_f={rms_f:.4} f0_max={f0_max:.1} n=[{n_min:.2},{n_max:.2}] \
                         spec_max={spec_max:.2} (gate: mel < 3.5)"
                    ));
                    if ml > 3.5 {
                        return Err(AudioTrainError::InvalidArg(format!(
                            "Stage 2 step-0 sanity gate failed: mel_l1={ml:.4} > 3.5"
                        )));
                    }
                }
                if is_log {
                    mel_acc += f64::from(ml);
                    spec_acc += f64::from(sl);
                    adv_acc += f64::from(adv);
                    fm_acc += f64::from(fm);
                    dl_acc += f64::from(dl);
                    lcnt += 1;
                }
            }

            // Backward through iSTFT -> conv_post -> LeakyReLU(0.01) -> Generator stages ->
            // decode[3..0] -> encode!
            let d_wav: Vec<f32> = d_wav_buf.to_vec()?;
            let d_spec = stft20.istft_bwd(&spec_raw, &win_acc, &d_wav, post_t);
            let d_spec_buf = dev.buffer_from_slice(&d_spec)?;
            let d_post_act = conv_post.backward(
                dev.as_ref(),
                &ops,
                &post_col,
                &d_spec_buf,
                t_gx,
                post_t,
                false,
            )?;
            let mut dgx = alloc_f32(dev.as_ref(), t_gx * c_gx, false)?;
            {
                let mut enc = dev.begin_batch()?;
                ops.leaky_relu_bwd(
                    &mut enc,
                    gx.view(),
                    d_post_act.view(),
                    dgx.view(),
                    t_gx * c_gx,
                    0.01,
                )?;
                enc.commit_and_wait()?;
            }

            for i in (0..2).rev() {
                let (ci, co, up_k, up_s, up_pad) = up_specs[i];
                let t_st = gen_t_stage[i];
                let t_in = gen_t_in[i];
                let d_rb_scaled = alloc_f32(dev.as_ref(), t_st * co, false)?;
                {
                    let mut enc = dev.begin_batch()?;
                    ops.axpby(
                        &mut enc,
                        dgx.view(),
                        dgx.view(),
                        d_rb_scaled.view(),
                        t_st * co,
                        1.0 / 3.0,
                        0.0,
                    )?;
                    enc.commit_and_wait()?;
                }
                let ds_opt = Some(&s_ac_param.g);
                let d0 = resblocks[i * 3].backward_with_style(
                    dev.as_ref(),
                    &ops,
                    s_ac_buf,
                    &d_rb_scaled,
                    t_st,
                    &gen_rb_caches[i * 3],
                    ds_opt,
                )?;
                let d1 = resblocks[i * 3 + 1].backward_with_style(
                    dev.as_ref(),
                    &ops,
                    s_ac_buf,
                    &d_rb_scaled,
                    t_st,
                    &gen_rb_caches[i * 3 + 1],
                    ds_opt,
                )?;
                let d2 = resblocks[i * 3 + 2].backward_with_style(
                    dev.as_ref(),
                    &ops,
                    s_ac_buf,
                    &d_rb_scaled,
                    t_st,
                    &gen_rb_caches[i * 3 + 2],
                    ds_opt,
                )?;
                let d_stage_in = alloc_f32(dev.as_ref(), t_st * co, i == 1)?;
                {
                    let mut enc = dev.begin_batch()?;
                    ops.axpby(
                        &mut enc,
                        d0.view(),
                        d1.view(),
                        d_stage_in.view(),
                        t_st * co,
                        1.0,
                        1.0,
                    )?;
                    ops.axpby(
                        &mut enc,
                        d_stage_in.view(),
                        d2.view(),
                        d_stage_in.view(),
                        t_st * co,
                        1.0,
                        1.0,
                    )?;
                    enc.commit_and_wait()?;
                }
                // Noise res branch backward (updates noise_res[i] AdaIN + s_ac; noise_convs stays
                // frozen)
                let _ = noise_res[i].backward_with_style(
                    dev.as_ref(),
                    &ops,
                    s_ac_buf,
                    &d_stage_in,
                    t_st,
                    &gen_nr_caches[i],
                    ds_opt,
                )?;
                let _ = &gen_nc_cols[i];

                // Unpad ReflectionPad1d((1, 0)) if i == 1
                let d_up_out = if i == 1 {
                    let ds_h: Vec<f32> = d_stage_in.to_vec()?;
                    let mut unp = ds_h[co..].to_vec();
                    for c in 0..co {
                        unp[co + c] += ds_h[c]; // reflected frame[1]
                    }
                    dev.buffer_from_slice(&unp)?
                } else {
                    d_stage_in
                };

                // ConvTranspose1d backward (ups[i] stays frozen to preserve harmonic purity)
                let d_col_scr = alloc_f32(dev.as_ref(), t_in * co * up_k, false)?;
                let d_lrelu = alloc_f32(dev.as_ref(), t_in * ci, false)?;
                let dummy_dw = alloc_f32(dev.as_ref(), ci * co * up_k, false)?;
                let dummy_db = alloc_f32(dev.as_ref(), co, false)?;
                let next_dgx = alloc_f32(dev.as_ref(), t_in * ci, i == 0)?;
                {
                    let mut enc = dev.begin_batch()?;
                    ops.conv_transpose_1d_bwd(
                        &mut enc,
                        gen_lrelus[i].view(),
                        up_w[i].w.view(),
                        d_up_out.view(),
                        d_col_scr.view(),
                        d_lrelu.view(),
                        dummy_dw.view(),
                        dummy_db.view(),
                        1,
                        t_in,
                        ci,
                        co,
                        up_k,
                        up_s,
                        up_pad,
                        0.0,
                        0.0,
                    )?;
                    ops.leaky_relu_bwd(
                        &mut enc,
                        gen_stage_inputs[i].view(),
                        d_lrelu.view(),
                        next_dgx.view(),
                        t_in * ci,
                        0.1,
                    )?;
                    enc.commit_and_wait()?;
                }
                dgx = next_dgx;
            }

            // Backward through decode[3..0] -> encode -> (optional asr_res, f0_conv, n_conv)!
            let ds_opt = Some(&s_ac_param.g);
            let update_dec_convs = !cfg.adain_only;
            let mut d_dec = dgx;
            let mut d_asr_res = vec![0.0f32; WIN_L * 64];
            let mut d_f0_ds = vec![0.0f32; WIN_L];
            let mut d_n_ds = vec![0.0f32; WIN_L];
            for di in (0..4).rev() {
                let d_in_full = decodes[di].backward_with_style(
                    dev.as_ref(),
                    &ops,
                    &dec_ins[di],
                    s_ac_buf,
                    &d_dec,
                    &dec_caches[di],
                    update_dec_convs,
                    ds_opt,
                )?;
                let df_h: Vec<f32> = d_in_full.to_vec()?;
                // Split [WIN_L, 1090] = [x(1024), asr_res(64), f0_ds(1), n_ds(1)]
                let mut dx_1024 = Vec::with_capacity(WIN_L * 1024);
                for t in 0..WIN_L {
                    let row = &df_h[t * 1090..(t + 1) * 1090];
                    dx_1024.extend_from_slice(&row[..1024]);
                    if update_dec_convs {
                        for c in 0..64 {
                            d_asr_res[t * 64 + c] += row[1024 + c];
                        }
                        d_f0_ds[t] += row[1088];
                        d_n_ds[t] += row[1089];
                    }
                }
                d_dec = dev.buffer_from_slice(&dx_1024)?;
            }
            let d_enc_in = encode.backward_with_style(
                dev.as_ref(),
                &ops,
                &enc_in_buf,
                s_ac_buf,
                &d_dec,
                &enc_cache,
                update_dec_convs,
                ds_opt,
            )?;
            if update_dec_convs {
                let de_h: Vec<f32> = d_enc_in.to_vec()?;
                for t in 0..WIN_L {
                    d_f0_ds[t] += de_h[t * 514 + 512];
                    d_n_ds[t] += de_h[t * 514 + 513];
                }
                let d_asr_res_buf = dev.buffer_from_slice(&d_asr_res)?;
                let d_f0_ds_buf = dev.buffer_from_slice(&d_f0_ds)?;
                let d_n_ds_buf = dev.buffer_from_slice(&d_n_ds)?;
                let _ = asr_res_conv.backward(
                    dev.as_ref(),
                    &ops,
                    &asr_res_col,
                    &d_asr_res_buf,
                    WIN_L,
                    WIN_L,
                    true,
                )?;
                let _ = f0_conv.backward(
                    dev.as_ref(),
                    &ops,
                    &f0_col,
                    &d_f0_ds_buf,
                    2 * WIN_L,
                    WIN_L,
                    true,
                )?;
                let _ = n_conv.backward(
                    dev.as_ref(),
                    &ops,
                    &n_col,
                    &d_n_ds_buf,
                    2 * WIN_L,
                    WIN_L,
                    true,
                )?;
            }

            // AdamW step for Decoder/AdaIN + shared s_ac[128] at end of each accumulation window
            if (step + 1) % grad_accum == 0 || step + 1 == cfg.s2_steps {
                opt_step += 1;
                let mut enc = dev.begin_batch()?;
                opt_g.encode_step(
                    &mut enc,
                    &ops,
                    &g_params,
                    opt_step as u64,
                    cfg.s2_lr * lr_scale,
                    0.8,
                    0.99,
                    1e-8,
                    1e-4,
                    5.0,
                )?;
                opt_s.encode_step(
                    &mut enc,
                    &ops,
                    &s_params,
                    opt_step as u64,
                    (cfg.s2_lr * 20.0) * lr_scale,
                    0.8,
                    0.99,
                    1e-8,
                    1e-3,
                    5.0,
                )?;
                if let Some(ref es) = ema_s {
                    let dec = cfg
                        .ema_decay
                        .min(opt_step as f32 / (opt_step as f32 + 20.0));
                    for (p, eb) in g_params.iter().zip(ema_g.iter()) {
                        ops.axpby(
                            &mut enc,
                            eb.view(),
                            p.w.view(),
                            eb.view(),
                            p.len,
                            dec,
                            1.0 - dec,
                        )?;
                    }
                    ops.axpby(
                        &mut enc,
                        es.view(),
                        s_ac_param.w.view(),
                        es.view(),
                        STYLE_D,
                        dec,
                        1.0 - dec,
                    )?;
                }
                enc.commit_and_wait()?;
            }

            let compute_delta_s = |use_ema_s: bool| -> Result<(Vec<f32>, f32)> {
                let cur: Vec<f32> = if use_ema_s {
                    if let Some(ref es) = ema_s {
                        es.to_vec()?
                    } else {
                        s_ac_param.w.to_vec()?
                    }
                } else {
                    s_ac_param.w.to_vec()?
                };
                let mut ds = Vec::with_capacity(STYLE_D);
                let mut n2 = 0.0f64;
                for i in 0..STYLE_D {
                    let d = cur[i] - s_ac_init[i];
                    ds.push(d);
                    n2 += f64::from(d) * f64::from(d);
                }
                Ok((ds, n2.sqrt() as f32))
            };

            if is_log {
                let lc = lcnt.max(1) as f64;
                let (_, ds_norm) = compute_delta_s(false)?;
                on_log(&format!(
                    "[S2 step {:4}/{}] mel={:.4} spec={:.4} adv={:.3} fm={:.3} d={:.3} |ds|={:.3} \
                     gan_w={:.2} lr={:.2e}",
                    step + 1,
                    cfg.s2_steps,
                    mel_acc / lc,
                    spec_acc / lc,
                    adv_acc / lc,
                    fm_acc / lc,
                    dl_acc / lc,
                    ds_norm,
                    gan_w,
                    cfg.s2_lr * lr_scale
                ));
                mel_acc = 0.0;
                spec_acc = 0.0;
                adv_acc = 0.0;
                fm_acc = 0.0;
                dl_acc = 0.0;
                lcnt = 0;
            }

            if cfg.save_every > 0 && ((step + 1) % cfg.save_every == 0 || step + 1 == cfg.s2_steps)
            {
                let (ds, _) = compute_delta_s(use_ema)?;
                if use_ema {
                    let mut enc = dev.begin_batch()?;
                    for ((p, eb), lb) in g_params.iter().zip(ema_g.iter()).zip(live_g.iter()) {
                        ops.axpby(&mut enc, p.w.view(), p.w.view(), lb.view(), p.len, 1.0, 0.0)?;
                        ops.axpby(&mut enc, eb.view(), eb.view(), p.w.view(), p.len, 1.0, 0.0)?;
                    }
                    enc.commit_and_wait()?;
                }
                let mut ckpt_updates = updates.clone();
                if !cfg.adain_only {
                    f0_conv.export(&mut ckpt_updates)?;
                    n_conv.export(&mut ckpt_updates)?;
                    asr_res_conv.export(&mut ckpt_updates)?;
                }
                encode.export_mode(cfg.adain_only, Some(&ds), &mut ckpt_updates)?;
                for d in &decodes {
                    d.export_mode(cfg.adain_only, Some(&ds), &mut ckpt_updates)?;
                }
                for nr in &noise_res {
                    nr.export_with_style_delta(Some(&ds), &mut ckpt_updates)?;
                }
                for rb in &resblocks {
                    rb.export_with_style_delta(Some(&ds), &mut ckpt_updates)?;
                }
                if use_ema {
                    let mut enc = dev.begin_batch()?;
                    for (p, lb) in g_params.iter().zip(live_g.iter()) {
                        ops.axpby(&mut enc, lb.view(), lb.view(), p.w.view(), p.len, 1.0, 0.0)?;
                    }
                    enc.commit_and_wait()?;
                }
                let p = cfg
                    .out_dir
                    .join(format!("kokoro_s2_step{:04}.safetensors", step + 1));
                export_merged_model(&cfg.base_model, &ckpt_updates, &p)?;
                on_log(&format!(
                    "[kokoro-train] exported checkpoint -> {}",
                    p.display()
                ));
            }
        }

        let cur_s: Vec<f32> = if let Some(ref es) = ema_s {
            es.to_vec()?
        } else {
            s_ac_param.w.to_vec()?
        };
        if use_ema {
            let mut enc = dev.begin_batch()?;
            for (p, eb) in g_params.iter().zip(ema_g.iter()) {
                ops.axpby(&mut enc, eb.view(), eb.view(), p.w.view(), p.len, 1.0, 0.0)?;
            }
            enc.commit_and_wait()?;
        }
        let ds_final: Vec<f32> = cur_s.iter().zip(&s_ac_init).map(|(a, b)| a - b).collect();
        if !cfg.adain_only {
            f0_conv.export(&mut updates)?;
            n_conv.export(&mut updates)?;
            asr_res_conv.export(&mut updates)?;
        }
        encode.export_mode(cfg.adain_only, Some(&ds_final), &mut updates)?;
        for d in &decodes {
            d.export_mode(cfg.adain_only, Some(&ds_final), &mut updates)?;
        }
        for nr in &noise_res {
            nr.export_with_style_delta(Some(&ds_final), &mut updates)?;
        }
        for rb in &resblocks {
            rb.export_with_style_delta(Some(&ds_final), &mut updates)?;
        }
    }

    let final_path = cfg.out_dir.join("model_finetuned.safetensors");
    export_merged_model(&cfg.base_model, &updates, &final_path)?;
    on_log(&format!(
        "[kokoro-train] finished! saved final model -> {}",
        final_path.display()
    ));
    Ok(final_path)
}

/// Convenience wrapper running [`run_kokoro_training`] on the default Apple Metal GPU.
///
/// # Errors
/// Propagates Metal initialization or training errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn run_kokoro_training_default(
    cfg: &KokoroTrainConfig,
    on_log: &mut dyn FnMut(&str),
) -> Result<PathBuf> {
    let dev = crate::default_audio_device()?;
    run_kokoro_training(dev, cfg, on_log)
}

fn resample_to_24k(samples: &[f32], src_sr: u32) -> Result<Vec<f32>> {
    if src_sr == 24_000 || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let chunk = 1024.min(samples.len().max(64));
    let mut r = Fft::<f32>::new(src_sr as usize, 24_000, chunk, 1, FixedSync::Input)
        .map_err(|e| AudioTrainError::InvalidArg(format!("rubato 24k init: {e}")))?;
    let adapter = InterleavedSlice::new(samples, 1, samples.len())
        .map_err(|e| AudioTrainError::InvalidArg(format!("rubato 24k input: {e}")))?;
    let out = r
        .process_all(&adapter, samples.len(), None)
        .map_err(|e| AudioTrainError::InvalidArg(format!("rubato 24k process: {e}")))?;
    Ok(out.take_data())
}

fn yin_f0_80hz_24k(wav_24k: &[f32], n_frames: usize) -> Vec<f32> {
    // 24 kHz, hop = 300 (12.5 ms = 80 Hz), centered 40 ms window (960 samples, half = 480),
    // lags 60..400 (60..400 Hz).
    let frame_len = 960usize;
    let half = 480usize;
    let min_tau = 60usize;
    let max_tau = 400usize;
    let mut out = vec![0.0f32; n_frames];
    let mut diff = vec![0.0f32; max_tau + 1];
    let mut cmndf = vec![1.0f32; max_tau + 1];
    let mut rms_all = Vec::with_capacity(n_frames);
    let n_wav = wav_24k.len();
    for fi in 0..n_frames {
        let center = fi * 300;
        let s = center.saturating_sub(half);
        let e = (s + frame_len).min(n_wav);
        let r = if e > s {
            (wav_24k[s..e].iter().map(|&x| x * x).sum::<f32>() / (e - s) as f32).sqrt()
        } else {
            0.0
        };
        rms_all.push(r);
    }
    let mut rs = rms_all.clone();
    rs.sort_by(f32::total_cmp);
    let p95 = rs
        .get((rs.len() * 95) / 100)
        .copied()
        .unwrap_or(0.01)
        .max(1e-6);

    for (fi, dst) in out.iter_mut().enumerate() {
        let center = fi * 300;
        let s = center.saturating_sub(half);
        if rms_all[fi] < p95 * 0.025 || s + frame_len > n_wav {
            continue;
        }
        let fr = &wav_24k[s..s + frame_len];
        let mut run_sum = 0.0f32;
        for tau in 1..=max_tau {
            let mut acc = 0.0f32;
            for i in 0..half {
                let d = fr[i] - fr[i + tau];
                acc += d * d;
            }
            diff[tau] = acc;
            run_sum += acc;
            cmndf[tau] = if run_sum > 1e-12 {
                acc * (tau as f32) / run_sum
            } else {
                1.0
            };
        }
        let mut best: Option<usize> = None;
        let mut t = min_tau;
        while t <= max_tau {
            if cmndf[t] < 0.35 {
                while t < max_tau && cmndf[t + 1] < cmndf[t] {
                    t += 1;
                }
                best = Some(t);
                break;
            }
            t += 1;
        }
        if best.is_none() {
            let mut min_v = 0.50f32;
            for (tau, &val) in cmndf.iter().enumerate().take(max_tau + 1).skip(min_tau) {
                if val < min_v {
                    min_v = val;
                    best = Some(tau);
                }
            }
        }
        if let Some(tau) = best {
            let refined = if tau > min_tau && tau < max_tau {
                let s0 = cmndf[tau - 1];
                let s1 = cmndf[tau];
                let s2 = cmndf[tau + 1];
                let den = 2.0 * (2.0 * s1 - s2 - s0);
                if den.abs() > 1e-12 {
                    tau as f32 + (s0 - s2) / den
                } else {
                    tau as f32
                }
            } else {
                tau as f32
            };
            *dst = 24_000.0 / refined;
        }
    }
    out
}

fn dtw_align_mel(
    mel_r: &[f32],
    t1: usize,
    mel_t: &[f32],
    t2: usize,
    ref_dur: &[usize],
    l_tgt: usize,
) -> (Vec<i32>, f32) {
    let norm_rows = |m: &[f32], t: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; t * 80];
        for i in 0..t {
            let row = &m[i * 80..(i + 1) * 80];
            let mean: f32 = row.iter().sum::<f32>() / 80.0;
            let mut n2 = 0.0f32;
            for c in 0..80 {
                let v = row[c] - mean;
                out[i * 80 + c] = v;
                n2 += v * v;
            }
            let inv = (n2.sqrt() + 1e-6).recip();
            for c in 0..80 {
                out[i * 80 + c] *= inv;
            }
        }
        out
    };
    let nr = norm_rows(mel_r, t1);
    let nt = norm_rows(mel_t, t2);
    let mut dp = vec![f64::INFINITY; t1 * t2];
    let mut bt = vec![0u8; t1 * t2]; // 0=diag, 1=up(i-1), 2=left(j-1)
    let cost = |i: usize, j: usize| -> f64 {
        let a = &nr[i * 80..(i + 1) * 80];
        let b = &nt[j * 80..(j + 1) * 80];
        let mut dot = 0.0f32;
        for c in 0..80 {
            dot += a[c] * b[c];
        }
        f64::from(1.0 - dot)
    };
    dp[0] = cost(0, 0);
    for i in 1..t1 {
        dp[i * t2] = dp[(i - 1) * t2] + cost(i, 0);
        bt[i * t2] = 1;
    }
    for j in 1..t2 {
        dp[j] = dp[j - 1] + cost(0, j);
        bt[j] = 2;
    }
    for i in 1..t1 {
        for j in 1..t2 {
            let c = cost(i, j);
            let d0 = dp[(i - 1) * t2 + (j - 1)];
            let d1 = dp[(i - 1) * t2 + j];
            let d2 = dp[i * t2 + (j - 1)];
            if d0 <= d1 && d0 <= d2 {
                dp[i * t2 + j] = d0 + c;
                bt[i * t2 + j] = 0;
            } else if d1 <= d2 {
                dp[i * t2 + j] = d1 + c;
                bt[i * t2 + j] = 1;
            } else {
                dp[i * t2 + j] = d2 + c;
                bt[i * t2 + j] = 2;
            }
        }
    }
    // Backtrack path and record last target frame per reference frame
    let mut map_r2t = vec![0usize; t1];
    let (mut i, mut j) = (t1 - 1, t2 - 1);
    let mut path_len = 0usize;
    loop {
        map_r2t[i] = map_r2t[i].max(j);
        path_len += 1;
        if i == 0 && j == 0 {
            break;
        }
        match bt[i * t2 + j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => {
                i -= 1;
            }
            _ => {
                j -= 1;
            }
        }
    }
    let mean_sim = (1.0 - dp[t1 * t2 - 1] / path_len.max(1) as f64) as f32;

    // Map cumulative ref_dur boundaries to target 40 Hz frames summing exactly to l_tgt
    let ref_l: usize = ref_dur.iter().sum::<usize>().max(1);
    let n_tok = ref_dur.len();
    let mut bounds = Vec::with_capacity(n_tok + 1);
    bounds.push(0usize);
    let mut acc = 0usize;
    for &d in ref_dur {
        acc += d;
        let ri = ((acc * t1) / ref_l).min(t1 - 1);
        let tj = map_r2t[ri];
        let lt = ((tj + 1) * l_tgt) / t2.max(1);
        bounds.push(lt.min(l_tgt));
    }
    bounds[n_tok] = l_tgt;

    // Ensure every token has dur >= 1 while summing exactly to l_tgt
    let mut dur = vec![1i32; n_tok];
    if l_tgt >= n_tok {
        for k in 0..n_tok {
            let b0 = bounds[k].max(k);
            let b1 = bounds[k + 1].max(b0 + 1).min(l_tgt - (n_tok - 1 - k));
            bounds[k + 1] = b1;
            dur[k] = (b1 - b0) as i32;
        }
        let sum: i32 = dur.iter().sum();
        dur[n_tok - 1] += l_tgt as i32 - sum;
    }
    (dur, mean_sim)
}

/// Pure-Rust GPU dataset packer: aligns `(ids, wav_path)` pairs against a base `KokoroModel` via
/// GPU 80-Mel speaker-invariant DTW + pure-Rust YIN 80 Hz F0 and writes a `KDAT001` dataset.
///
/// # Errors
/// Propagates file I/O, resampling, or GPU errors.
#[cfg(any(target_os = "macos", feature = "cuda"))]
pub fn pack_kdat_from_wavs_default(
    base_model: &Path,
    anchor_style_256: &[f32],
    entries: &[(Vec<i32>, PathBuf)],
    out_kdat: &Path,
    min_dtw_sim: f32,
    on_log: &mut dyn FnMut(&str),
) -> Result<usize> {
    let dev = crate::default_audio_device()?;
    let ops = dev.load_audio_ops()?;
    let kokoro = KokoroModel::load(Arc::clone(&dev), base_model)?;
    let mel_ext = GpuMelExtractor::new(dev.as_ref())?;

    let mut packed: Vec<KokoroExample> = Vec::new();
    let mut sim_sum = 0.0f64;
    for (idx, (ids, wav_path)) in entries.iter().enumerate() {
        if ids.len() < 4 || !wav_path.exists() {
            continue;
        }
        let (raw, sr) = load_wav_mono(wav_path)?;
        let wav24 = resample_to_24k(&raw, sr)?;
        let l_tgt = wav24.len() / 600;
        if l_tgt < WIN_L + 2 || l_tgt <= ids.len() {
            continue;
        }
        let wav_trim = &wav24[..l_tgt * 600];
        let (ref_wav, pros) = kokoro.synthesize_tokens(ids, anchor_style_256, 1.0, Some(0))?;
        let r_buf = dev.buffer_from_slice(&ref_wav)?;
        let t_buf = dev.buffer_from_slice(wav_trim)?;
        let mel_r = mel_ext.extract_host(dev.as_ref(), &ops, &r_buf, 1, ref_wav.len())?;
        let mel_t = mel_ext.extract_host(dev.as_ref(), &ops, &t_buf, 1, wav_trim.len())?;
        let t1 = mel_r.len() / 80;
        let t2 = mel_t.len() / 80;
        if t1 < 4 || t2 < 4 {
            continue;
        }
        let (dur, sim) = dtw_align_mel(&mel_r, t1, &mel_t, t2, &pros.pred_dur, l_tgt);
        if sim < min_dtw_sim {
            continue;
        }
        let f0 = yin_f0_80hz_24k(wav_trim, 2 * l_tgt);
        sim_sum += f64::from(sim);
        packed.push(KokoroExample {
            ids: ids.clone(),
            wav: wav_trim.to_vec(),
            f0,
            dur,
        });
        if (idx + 1) % 25 == 0 || idx + 1 == entries.len() {
            on_log(&format!(
                "[kokoro-pack] {}/{} aligned (kept={}, mean_dtw_sim={:.3})",
                idx + 1,
                entries.len(),
                packed.len(),
                sim_sum / packed.len().max(1) as f64
            ));
        }
    }

    if let Some(p) = out_kdat.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut f = std::fs::File::create(out_kdat)?;
    f.write_all(b"KDAT001\0")?;
    f.write_all(&(packed.len() as u32).to_le_bytes())?;
    for ex in &packed {
        f.write_all(&(ex.ids.len() as u32).to_le_bytes())?;
        for &v in &ex.ids {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(&(ex.wav.len() as u32).to_le_bytes())?;
        for &v in &ex.wav {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(&(ex.f0.len() as u32).to_le_bytes())?;
        for &v in &ex.f0 {
            f.write_all(&v.to_le_bytes())?;
        }
        f.write_all(&(ex.dur.len() as u32).to_le_bytes())?;
        for &v in &ex.dur {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    on_log(&format!(
        "[kokoro-pack] wrote {} aligned examples -> {}",
        packed.len(),
        out_kdat.display()
    ));
    Ok(packed.len())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn istft20_exact_adjoint_gradcheck() {
        let stft = Stft20::new();
        let n_frames = 15usize;
        let mut rng = StdRng::seed_from_u64(42);
        let spec: Vec<f32> = (0..n_frames * 22)
            .map(|_| rng.random_range(-0.8..0.8))
            .collect();
        let (wav, win_acc) = stft.istft_fwd(&spec, n_frames);
        let d_wav: Vec<f32> = (0..wav.len())
            .map(|_| rng.random_range(-0.5..0.5))
            .collect();
        let d_spec = stft.istft_bwd(&spec, &win_acc, &d_wav, n_frames);

        let eval = |s: &[f32]| -> f64 {
            let (w, _) = stft.istft_fwd(s, n_frames);
            w.iter()
                .zip(&d_wav)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        };
        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        for i in (0..spec.len()).step_by(7) {
            let mut sp = spec.clone();
            sp[i] += eps;
            let mut sm = spec.clone();
            sm[i] -= eps;
            let num = ((eval(&sp) - eval(&sm)) / (2.0 * f64::from(eps))) as f32;
            max_err = max_err.max((d_spec[i] - num).abs());
        }
        assert!(
            max_err < 2e-3,
            "istft20 gradcheck failed: max_err={max_err}"
        );
    }

    #[test]
    fn adain_resblk1d_gpu_gradcheck() {
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let ops = dev.load_audio_ops().expect("ops");
        let (t_in, c_in, c_out) = (6usize, 8usize, 6usize);
        let mut rng = StdRng::seed_from_u64(99);
        let rv = |n: usize, r: &mut StdRng| -> Vec<f32> {
            (0..n).map(|_| r.random_range(-0.4..0.4)).collect()
        };
        let blk = TrainAdainResBlk1d {
            norm1_fc: TrainLinear {
                prefix: "n1".into(),
                w: GpuParam::new(
                    dev.as_ref(),
                    "n1.w",
                    vec![2 * c_in, STYLE_D],
                    &rv(2 * c_in * STYLE_D, &mut rng),
                    true,
                )
                .unwrap(),
                b: GpuParam::new(
                    dev.as_ref(),
                    "n1.b",
                    vec![2 * c_in],
                    &rv(2 * c_in, &mut rng),
                    false,
                )
                .unwrap(),
                in_d: STYLE_D,
                out_d: 2 * c_in,
            },
            norm2_fc: TrainLinear {
                prefix: "n2".into(),
                w: GpuParam::new(
                    dev.as_ref(),
                    "n2.w",
                    vec![2 * c_out, STYLE_D],
                    &rv(2 * c_out * STYLE_D, &mut rng),
                    true,
                )
                .unwrap(),
                b: GpuParam::new(
                    dev.as_ref(),
                    "n2.b",
                    vec![2 * c_out],
                    &rv(2 * c_out, &mut rng),
                    false,
                )
                .unwrap(),
                in_d: STYLE_D,
                out_d: 2 * c_out,
            },
            conv1: TrainConv1d {
                prefix: "c1".into(),
                weight_normed: false,
                w: GpuParam::new(
                    dev.as_ref(),
                    "c1.w",
                    vec![c_out, c_in, 3],
                    &rv(c_out * c_in * 3, &mut rng),
                    true,
                )
                .unwrap(),
                b: Some(
                    GpuParam::new(
                        dev.as_ref(),
                        "c1.b",
                        vec![c_out],
                        &rv(c_out, &mut rng),
                        false,
                    )
                    .unwrap(),
                ),
                zero_b: dev.buffer_from_slice(&vec![0.0f32; c_out]).unwrap(),
                c_in,
                c_out,
                k: 3,
                stride: 1,
                pad: 1,
                dilation: 1,
            },
            conv2: TrainConv1d {
                prefix: "c2".into(),
                weight_normed: false,
                w: GpuParam::new(
                    dev.as_ref(),
                    "c2.w",
                    vec![c_out, c_out, 3],
                    &rv(c_out * c_out * 3, &mut rng),
                    true,
                )
                .unwrap(),
                b: Some(
                    GpuParam::new(
                        dev.as_ref(),
                        "c2.b",
                        vec![c_out],
                        &rv(c_out, &mut rng),
                        false,
                    )
                    .unwrap(),
                ),
                zero_b: dev.buffer_from_slice(&vec![0.0f32; c_out]).unwrap(),
                c_in: c_out,
                c_out,
                k: 3,
                stride: 1,
                pad: 1,
                dilation: 1,
            },
            conv1x1: Some(TrainConv1d {
                prefix: "sc".into(),
                weight_normed: false,
                w: GpuParam::new(
                    dev.as_ref(),
                    "sc.w",
                    vec![c_out, c_in, 1],
                    &rv(c_out * c_in, &mut rng),
                    true,
                )
                .unwrap(),
                b: None,
                zero_b: dev.buffer_from_slice(&vec![0.0f32; c_out]).unwrap(),
                c_in,
                c_out,
                k: 1,
                stride: 1,
                pad: 0,
                dilation: 1,
            }),
            pool: Some((rv(c_in * 3, &mut rng), rv(c_in, &mut rng))),
            c_in,
            c_out,
        };
        let x = rv(t_in * c_in, &mut rng);
        let s = rv(STYLE_D, &mut rng);
        let dout = rv(t_in * 2 * c_out, &mut rng);
        let xb = dev.buffer_from_slice(&x).unwrap();
        let sb = dev.buffer_from_slice(&s).unwrap();
        let db = dev.buffer_from_slice(&dout).unwrap();

        let (_, cache) = blk.forward(dev.as_ref(), &ops, &xb, t_in, &sb).unwrap();
        let dx_buf = blk
            .backward(dev.as_ref(), &ops, &xb, &sb, &db, &cache)
            .unwrap();
        let dx_gpu: Vec<f32> = dx_buf.to_vec().unwrap();

        let eval = |xv: &[f32]| -> f64 {
            let b = dev.buffer_from_slice(xv).unwrap();
            let (out, _) = blk.forward(dev.as_ref(), &ops, &b, t_in, &sb).unwrap();
            let ov: Vec<f32> = out.to_vec().unwrap();
            ov.iter()
                .zip(&dout)
                .map(|(&a, &d)| f64::from(a) * f64::from(d))
                .sum()
        };
        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        for i in (0..x.len()).step_by(5) {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut xm = x.clone();
            xm[i] -= eps;
            let num = ((eval(&xp) - eval(&xm)) / (2.0 * f64::from(eps))) as f32;
            max_err = max_err.max((dx_gpu[i] - num).abs());
        }
        assert!(
            max_err < 3e-3,
            "AdainResBlk1d gradcheck failed: max_err={max_err}"
        );
    }

    #[test]
    fn adain_resblock1_gpu_gradcheck() {
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let ops = dev.load_audio_ops().expect("ops");
        let (t_len, c, k) = (12usize, 8usize, 3usize);
        let mut rng = StdRng::seed_from_u64(123);
        let rv = |n: usize, r: &mut StdRng| -> Vec<f32> {
            (0..n).map(|_| r.random_range(-0.35..0.35)).collect()
        };
        let dils = [1usize, 3, 5];
        let mut adain1 = Vec::new();
        let mut adain2 = Vec::new();
        let mut alpha1 = Vec::new();
        let mut alpha2 = Vec::new();
        let mut convs1 = Vec::new();
        let mut convs2 = Vec::new();
        for (i, &dil) in dils.iter().enumerate() {
            adain1.push(TrainLinear {
                prefix: format!("a1.{i}"),
                w: GpuParam::new(
                    dev.as_ref(),
                    format!("a1.{i}.w"),
                    vec![2 * c, STYLE_D],
                    &rv(2 * c * STYLE_D, &mut rng),
                    true,
                )
                .unwrap(),
                b: GpuParam::new(
                    dev.as_ref(),
                    format!("a1.{i}.b"),
                    vec![2 * c],
                    &rv(2 * c, &mut rng),
                    false,
                )
                .unwrap(),
                in_d: STYLE_D,
                out_d: 2 * c,
            });
            adain2.push(TrainLinear {
                prefix: format!("a2.{i}"),
                w: GpuParam::new(
                    dev.as_ref(),
                    format!("a2.{i}.w"),
                    vec![2 * c, STYLE_D],
                    &rv(2 * c * STYLE_D, &mut rng),
                    true,
                )
                .unwrap(),
                b: GpuParam::new(
                    dev.as_ref(),
                    format!("a2.{i}.b"),
                    vec![2 * c],
                    &rv(2 * c, &mut rng),
                    false,
                )
                .unwrap(),
                in_d: STYLE_D,
                out_d: 2 * c,
            });
            // Include negative alpha values just like Kokoro!
            alpha1.push(dev.buffer_from_slice(&rv(c, &mut rng)).unwrap());
            alpha2.push(dev.buffer_from_slice(&rv(c, &mut rng)).unwrap());
            let pad1 = (k * dil - dil) / 2;
            let pad2 = (k - 1) / 2;
            convs1.push(TrainConv1d {
                prefix: format!("c1.{i}"),
                weight_normed: false,
                w: GpuParam::new(
                    dev.as_ref(),
                    format!("c1.{i}.w"),
                    vec![c, c, k],
                    &rv(c * c * k, &mut rng),
                    true,
                )
                .unwrap(),
                b: Some(
                    GpuParam::new(
                        dev.as_ref(),
                        format!("c1.{i}.b"),
                        vec![c],
                        &rv(c, &mut rng),
                        false,
                    )
                    .unwrap(),
                ),
                zero_b: dev.buffer_from_slice(&vec![0.0f32; c]).unwrap(),
                c_in: c,
                c_out: c,
                k,
                stride: 1,
                pad: pad1,
                dilation: dil,
            });
            convs2.push(TrainConv1d {
                prefix: format!("c2.{i}"),
                weight_normed: false,
                w: GpuParam::new(
                    dev.as_ref(),
                    format!("c2.{i}.w"),
                    vec![c, c, k],
                    &rv(c * c * k, &mut rng),
                    true,
                )
                .unwrap(),
                b: Some(
                    GpuParam::new(
                        dev.as_ref(),
                        format!("c2.{i}.b"),
                        vec![c],
                        &rv(c, &mut rng),
                        false,
                    )
                    .unwrap(),
                ),
                zero_b: dev.buffer_from_slice(&vec![0.0f32; c]).unwrap(),
                c_in: c,
                c_out: c,
                k,
                stride: 1,
                pad: pad2,
                dilation: 1,
            });
        }
        let blk = TrainAdaInResBlock1 {
            adain1,
            adain2,
            alpha1,
            alpha2,
            convs1,
            convs2,
            c,
            train_convs: true,
        };
        let x = rv(t_len * c, &mut rng);
        let s = rv(STYLE_D, &mut rng);
        let dout = rv(t_len * c, &mut rng);
        let xb = dev.buffer_from_slice(&x).unwrap();
        let sb = dev.buffer_from_slice(&s).unwrap();
        let db = dev.buffer_from_slice(&dout).unwrap();
        let (_, caches) = blk.forward(dev.as_ref(), &ops, &xb, t_len, &sb).unwrap();
        let dx_buf = blk
            .backward(dev.as_ref(), &ops, &sb, &db, t_len, &caches)
            .unwrap();
        let dx_host = alloc_f32(dev.as_ref(), t_len * c, true).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            ops.axpby(
                &mut enc,
                dx_buf.view(),
                dx_buf.view(),
                dx_host.view(),
                t_len * c,
                1.0,
                0.0,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let dx_gpu: Vec<f32> = dx_host.to_vec().unwrap();
        let eval = |xv: &[f32]| -> f64 {
            let b = dev.buffer_from_slice(xv).unwrap();
            let (out, _) = blk.forward(dev.as_ref(), &ops, &b, t_len, &sb).unwrap();
            let oh = alloc_f32(dev.as_ref(), t_len * c, true).unwrap();
            let mut enc = dev.begin_batch().unwrap();
            ops.axpby(
                &mut enc,
                out.view(),
                out.view(),
                oh.view(),
                t_len * c,
                1.0,
                0.0,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
            let ov: Vec<f32> = oh.to_vec().unwrap();
            ov.iter()
                .zip(&dout)
                .map(|(&a, &d)| f64::from(a) * f64::from(d))
                .sum()
        };
        let eps = 1e-3f32;
        let mut max_err = 0.0f32;
        for i in (0..x.len()).step_by(5) {
            let mut xp = x.clone();
            xp[i] += eps;
            let mut xm = x.clone();
            xm[i] -= eps;
            let num = ((eval(&xp) - eval(&xm)) / (2.0 * f64::from(eps))) as f32;
            max_err = max_err.max((dx_gpu[i] - num).abs());
        }
        assert!(
            max_err < 5e-3,
            "AdaInResBlock1 gradcheck failed: max_err={max_err}"
        );
    }

    #[test]
    fn kokoro_train_step0_diagnostics() {
        let home = std::env::var("HOME").unwrap_or_default();
        let dir = PathBuf::from(&home).join(".cache/tensa/models/kokoro-v1_1-zh");
        let model_path = dir.join("model.safetensors");
        let golden_path = dir.join("golden_zm057.safetensors");
        if !model_path.exists() || !golden_path.exists() {
            return;
        }
        let gbytes = std::fs::read(&golden_path).unwrap();
        let gst = SafeTensors::deserialize(&gbytes).unwrap();
        let (_, f0_ref) = read_f32_tensor(&gst, "f0_pred").unwrap();
        let (_, n_ref) = read_f32_tensor(&gst, "n_pred").unwrap();
        let (_, wav_ref) = read_f32_tensor(&gst, "audio").unwrap();
        let (_, ref_s) = read_f32_tensor(&gst, "ref_s").unwrap();
        let ids_view = gst.tensor("ids").unwrap();
        let ids: Vec<i32> = ids_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();

        let stats = |name: &str, v: &[f32]| {
            let min = v.iter().copied().fold(f32::INFINITY, f32::min);
            let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mean = v.iter().sum::<f32>() / v.len().max(1) as f32;
            let mut s = v.to_vec();
            s.sort_by(f32::total_cmp);
            let p10 = s[s.len() / 10];
            let p50 = s[s.len() / 2];
            let p90 = s[s.len() * 9 / 10];
            eprintln!(
                "[DIAG] {name}: len={} min={min:.3} p10={p10:.3} p50={p50:.3} p90={p90:.3} \
                 max={max:.3} mean={mean:.3}",
                v.len()
            );
        };
        let f0_yin = yin_f0_80hz_24k(&wav_ref, f0_ref.len());
        stats("golden f0_pred", &f0_ref);
        stats("yin_f0(golden)", &f0_yin);
        stats("golden n_pred", &n_ref);
        let f0_yin_vfrac =
            f0_yin.iter().filter(|&&x| x > 10.0).count() as f32 / f0_yin.len() as f32;
        eprintln!("[DIAG] yin_f0 voiced_frac={f0_yin_vfrac:.2}");
        assert!(
            f0_yin_vfrac > 0.40 && f0_yin_vfrac < 0.80,
            "yin_f0 voiced_frac out of range: {f0_yin_vfrac}"
        );

        // Compare our calibrated compute_kokoro_n_from_mel against golden n_pred!
        let dev = Arc::new(tensa_metal::MetalContext::new().unwrap());
        let ops = dev.load_audio_ops().unwrap();
        let mel_ext = GpuMelExtractor::new(dev.as_ref()).unwrap();
        let wb = dev.buffer_from_slice(&wav_ref).unwrap();
        let mel = mel_ext
            .extract_host(dev.as_ref(), &ops, &wb, 1, wav_ref.len())
            .unwrap();
        let n_cal = compute_kokoro_n_from_mel(&mel, n_ref.len());
        stats("calibrated n_gt", &n_cal);
        let n_cal_mae = n_cal
            .iter()
            .zip(&n_ref)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / n_ref.len() as f32;
        eprintln!("[DIAG] calibrated n_gt vs golden n_pred MAE = {n_cal_mae:.4}");
        assert!(
            n_cal_mae < 0.85,
            "calibrated n_gt MAE too high: {n_cal_mae}"
        );

        // Check step-0 export round-trip AND Stage 2 step-0 forward on golden_zm057!
        let base_bytes = std::fs::read(&model_path).unwrap();
        let st = SafeTensors::deserialize(&base_bytes).unwrap();
        let encode =
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.encode", 514, 1024, false)
                .unwrap();
        let mut updates = BTreeMap::new();
        encode.export(&mut updates).unwrap();
        let tmp_p = std::env::temp_dir().join("kokoro_rt_test.safetensors");
        export_merged_model(&model_path, &updates, &tmp_p).unwrap();
        // Compare folded weights of every updated prefix directly!
        let rt_bytes = std::fs::read(&tmp_p).unwrap();
        let rt_st = SafeTensors::deserialize(&rt_bytes).unwrap();
        for pfx in [
            "decoder.encode.conv1",
            "decoder.encode.conv2",
            "decoder.encode.conv1x1",
        ] {
            let (s0, w0) = fold_weight_norm_dim0(&st, pfx).unwrap();
            let (s1, w1) = fold_weight_norm_dim0(&rt_st, pfx).unwrap();
            let md = w0
                .iter()
                .zip(&w1)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[DIAG] folded {pfx}: s0={s0:?} s1={s1:?} max_diff={md:.8}");
        }
        for k in [
            "decoder.encode.norm1.fc.weight",
            "decoder.encode.norm1.fc.bias",
            "decoder.encode.norm2.fc.weight",
            "decoder.encode.norm2.fc.bias",
            "decoder.encode.conv1.bias",
            "decoder.encode.conv2.bias",
        ] {
            let (_, v0) = read_f32_tensor(&st, k).unwrap();
            let (_, v1) = read_f32_tensor(&rt_st, k).unwrap();
            let md = v0
                .iter()
                .zip(&v1)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[DIAG] tensor {k}: len={} vs {} max_diff={md:.8}",
                v0.len(),
                v1.len()
            );
        }
        let m_orig = KokoroModel::load(Arc::clone(&dev), &model_path).unwrap();
        let m_rt = KokoroModel::load(Arc::clone(&dev), &tmp_p).unwrap();
        let (w_orig, pros) = m_orig
            .synthesize_tokens(&ids, &ref_s, 1.0, Some(0))
            .unwrap();
        let (w_orig2, _) = m_orig
            .synthesize_tokens(&ids, &ref_s, 1.0, Some(0))
            .unwrap();
        let (w_rt, pros_rt) = m_rt.synthesize_tokens(&ids, &ref_s, 1.0, Some(0)).unwrap();
        let self_diff = w_orig
            .iter()
            .zip(&w_orig2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let f0_rt_diff = pros
            .f0
            .iter()
            .zip(&pros_rt.f0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_rt_diff = w_orig
            .iter()
            .zip(&w_rt)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[DIAG] self_diff={self_diff:.8} f0_rt_diff={f0_rt_diff:.8} export round-trip \
             max_diff={max_rt_diff:.8}"
        );
        let _ = std::fs::remove_file(&tmp_p);

        // Check Stage 2 forward on WIN_L slice of golden_zm057 using GT pros.asr / pros.f0 /
        // pros.n!
        let l0 = 10usize;
        let asr_win = &pros.asr[l0 * 512..(l0 + WIN_L) * 512];
        let f0_win = &pros.f0[l0 * 2..(l0 + WIN_L) * 2];
        let n_win = &pros.n[l0 * 2..(l0 + WIN_L) * 2];
        let wav_win = &w_orig[l0 * 600..(l0 + WIN_L) * 600];
        let s_ac_buf = dev.buffer_from_slice(&ref_s[..STYLE_D]).unwrap();
        let f0_conv =
            TrainConv1d::load(dev.as_ref(), &st, "decoder.F0_conv", true, true, 2, 1, 1).unwrap();
        let n_conv =
            TrainConv1d::load(dev.as_ref(), &st, "decoder.N_conv", true, true, 2, 1, 1).unwrap();
        let asr_res_conv =
            TrainConv1d::load(dev.as_ref(), &st, "decoder.asr_res.0", true, true, 1, 0, 1).unwrap();
        let decodes = [
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.0", 1090, 1024, false)
                .unwrap(),
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.1", 1090, 1024, false)
                .unwrap(),
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.2", 1090, 1024, false)
                .unwrap(),
            TrainAdainResBlk1d::load(dev.as_ref(), &st, "decoder.decode.3", 1090, 512, true)
                .unwrap(),
        ];
        let (_, sw_vec) =
            read_f32_tensor(&st, "decoder.generator.m_source.l_linear.weight").unwrap();
        let (_, sb_vec) = read_f32_tensor(&st, "decoder.generator.m_source.l_linear.bias").unwrap();
        let mut source_w = [0.0f32; 9];
        source_w.copy_from_slice(&sw_vec[..9]);
        let source_b = sb_vec[0];
        let up_specs = [
            (512usize, 256usize, 20usize, 10usize, 5usize),
            (256, 128, 12, 6, 3),
        ];
        let mut up_w = Vec::new();
        let mut up_b = Vec::new();
        for (i, &(ci, co, k, _, _)) in up_specs.iter().enumerate() {
            let (_, uw) =
                fold_weight_norm_dim0(&st, &format!("decoder.generator.ups.{i}")).unwrap();
            let (_, ub) = read_f32_tensor(&st, &format!("decoder.generator.ups.{i}.bias")).unwrap();
            up_w.push(
                GpuParam::new(dev.as_ref(), format!("up{i}.w"), vec![ci, co, k], &uw, true)
                    .unwrap(),
            );
            up_b.push(
                GpuParam::new(dev.as_ref(), format!("up{i}.b"), vec![co], &ub, false).unwrap(),
            );
        }
        let noise_convs = [
            TrainConv1d::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_convs.0",
                false,
                true,
                6,
                3,
                1,
            )
            .unwrap(),
            TrainConv1d::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_convs.1",
                false,
                true,
                1,
                0,
                1,
            )
            .unwrap(),
        ];
        let noise_res = [
            TrainAdaInResBlock1::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_res.0",
                256,
                7,
                false,
            )
            .unwrap(),
            TrainAdaInResBlock1::load(
                dev.as_ref(),
                &st,
                "decoder.generator.noise_res.1",
                128,
                11,
                false,
            )
            .unwrap(),
        ];
        let rb_specs = [(256, 3), (256, 7), (256, 11), (128, 3), (128, 7), (128, 11)];
        let mut resblocks = Vec::new();
        for (i, &(c, k)) in rb_specs.iter().enumerate() {
            resblocks.push(
                TrainAdaInResBlock1::load(
                    dev.as_ref(),
                    &st,
                    &format!("decoder.generator.resblocks.{i}"),
                    c,
                    k,
                    false,
                )
                .unwrap(),
            );
        }
        let conv_post = TrainConv1d::load(
            dev.as_ref(),
            &st,
            "decoder.generator.conv_post",
            true,
            true,
            1,
            3,
            1,
        )
        .unwrap();
        let stft20 = Stft20::new();
        let mut rng = StdRng::seed_from_u64(42);

        let asr_buf = dev.buffer_from_slice(asr_win).unwrap();
        let f0_buf = dev.buffer_from_slice(f0_win).unwrap();
        let n_buf = dev.buffer_from_slice(n_win).unwrap();
        let (_, f0_ds_b, _) = f0_conv
            .forward(dev.as_ref(), &ops, &f0_buf, 2 * WIN_L, true)
            .unwrap();
        let (_, n_ds_b, _) = n_conv
            .forward(dev.as_ref(), &ops, &n_buf, 2 * WIN_L, true)
            .unwrap();
        let (_, asr_res_b, _) = asr_res_conv
            .forward(dev.as_ref(), &ops, &asr_buf, WIN_L, true)
            .unwrap();
        let f0_ds: Vec<f32> = f0_ds_b.to_vec().unwrap();
        let n_ds: Vec<f32> = n_ds_b.to_vec().unwrap();
        let asr_res: Vec<f32> = asr_res_b.to_vec().unwrap();
        let mut enc_in = Vec::with_capacity(WIN_L * 514);
        for t in 0..WIN_L {
            enc_in.extend_from_slice(&asr_win[t * 512..(t + 1) * 512]);
            enc_in.push(f0_ds[t]);
            enc_in.push(n_ds[t]);
        }
        let enc_in_buf = dev.buffer_from_slice(&enc_in).unwrap();
        let (mut cur_x, _) = encode
            .forward(dev.as_ref(), &ops, &enc_in_buf, WIN_L, &s_ac_buf)
            .unwrap();
        for d_blk in &decodes {
            let x_h: Vec<f32> = cur_x.to_vec().unwrap();
            let mut dec_in = Vec::with_capacity(WIN_L * 1090);
            for t in 0..WIN_L {
                dec_in.extend_from_slice(&x_h[t * 1024..(t + 1) * 1024]);
                dec_in.extend_from_slice(&asr_res[t * 64..(t + 1) * 64]);
                dec_in.push(f0_ds[t]);
                dec_in.push(n_ds[t]);
            }
            let dib = dev.buffer_from_slice(&dec_in).unwrap();
            cur_x = d_blk
                .forward(dev.as_ref(), &ops, &dib, WIN_L, &s_ac_buf)
                .unwrap()
                .0;
        }
        let har = compute_har_80hz(f0_win, &source_w, source_b, &stft20, &mut rng);
        let har_frames = har.len() / 22;
        let har_buf = dev.buffer_from_slice(&har).unwrap();
        let mut gx = cur_x;
        let mut t_gx = 2 * WIN_L;
        let mut c_gx = 512usize;
        for i in 0..2 {
            let (ci, co, up_k, up_s, up_pad) = up_specs[i];
            let lrelu = alloc_f32(dev.as_ref(), t_gx * c_gx, false).unwrap();
            let t_up = (t_gx - 1) * up_s + up_k - 2 * up_pad;
            let col_scr = alloc_f32(dev.as_ref(), t_gx * co * up_k, false).unwrap();
            let up_out = alloc_f32(dev.as_ref(), t_up * co, i == 1).unwrap();
            {
                let mut enc = dev.begin_batch().unwrap();
                ops.leaky_relu_fwd(&mut enc, gx.view(), lrelu.view(), t_gx * c_gx, 0.1)
                    .unwrap();
                ops.conv_transpose_1d_fwd(
                    &mut enc,
                    lrelu.view(),
                    up_w[i].w.view(),
                    up_b[i].w.view(),
                    col_scr.view(),
                    up_out.view(),
                    1,
                    t_gx,
                    ci,
                    co,
                    up_k,
                    up_s,
                    up_pad,
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
            }
            let (up_ready, t_st) = if i == 1 {
                let uh: Vec<f32> = up_out.to_vec().unwrap();
                let mut padded = Vec::with_capacity((t_up + 1) * co);
                padded.extend_from_slice(&uh[co..2 * co]);
                padded.extend_from_slice(&uh);
                (dev.buffer_from_slice(&padded).unwrap(), t_up + 1)
            } else {
                (up_out, t_up)
            };
            let (_, ns_c, _) = noise_convs[i]
                .forward(dev.as_ref(), &ops, &har_buf, har_frames, false)
                .unwrap();
            let (ns_r, _) = noise_res[i]
                .forward(dev.as_ref(), &ops, &ns_c, t_st, &s_ac_buf)
                .unwrap();
            let stage_in = alloc_f32(dev.as_ref(), t_st * co, false).unwrap();
            {
                let mut enc = dev.begin_batch().unwrap();
                ops.axpby(
                    &mut enc,
                    up_ready.view(),
                    ns_r.view(),
                    stage_in.view(),
                    t_st * co,
                    1.0,
                    1.0,
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
            }
            let (rb0, _) = resblocks[i * 3]
                .forward(dev.as_ref(), &ops, &stage_in, t_st, &s_ac_buf)
                .unwrap();
            let (rb1, _) = resblocks[i * 3 + 1]
                .forward(dev.as_ref(), &ops, &stage_in, t_st, &s_ac_buf)
                .unwrap();
            let (rb2, _) = resblocks[i * 3 + 2]
                .forward(dev.as_ref(), &ops, &stage_in, t_st, &s_ac_buf)
                .unwrap();
            let stage_out = alloc_f32(dev.as_ref(), t_st * co, false).unwrap();
            {
                let mut enc = dev.begin_batch().unwrap();
                ops.axpby(
                    &mut enc,
                    rb0.view(),
                    rb1.view(),
                    stage_out.view(),
                    t_st * co,
                    1.0 / 3.0,
                    1.0 / 3.0,
                )
                .unwrap();
                ops.axpby(
                    &mut enc,
                    stage_out.view(),
                    rb2.view(),
                    stage_out.view(),
                    t_st * co,
                    1.0,
                    1.0 / 3.0,
                )
                .unwrap();
                enc.commit_and_wait().unwrap();
            }
            gx = stage_out;
            t_gx = t_st;
            c_gx = co;
        }
        let post_act = alloc_f32(dev.as_ref(), t_gx * c_gx, false).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            ops.leaky_relu_fwd(&mut enc, gx.view(), post_act.view(), t_gx * c_gx, 0.01)
                .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let (_, post_out, post_t) = conv_post
            .forward(dev.as_ref(), &ops, &post_act, t_gx, true)
            .unwrap();
        let spec_raw: Vec<f32> = post_out.to_vec().unwrap();
        let (wav_fake, _) = stft20.istft_fwd(&spec_raw, post_t);

        let mws_r = mel_ext.alloc_workspace(dev.as_ref(), 1, WIN_WAV).unwrap();
        let mws_f = mel_ext.alloc_workspace(dev.as_ref(), 1, WIN_WAV).unwrap();
        let wr_b = dev.buffer_from_slice(wav_win).unwrap();
        let wf_b = dev.buffer_from_slice(&wav_fake[..WIN_WAV]).unwrap();
        let dw_b = alloc_f32(dev.as_ref(), WIN_WAV, true).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            mel_ext
                .encode_extract(&mut enc, &ops, wr_b.view(), &mws_r)
                .unwrap();
            mel_ext
                .encode_extract(&mut enc, &ops, wf_b.view(), &mws_f)
                .unwrap();
            mel_ext
                .encode_mel_l1_from_ws(&mut enc, &ops, &mws_f, &mws_r, dw_b.view(), 45.0, 0.0)
                .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let mel_l1 = mws_f.loss_buf.to_vec::<f32>().unwrap()[0];
        let rms_r = (wav_win.iter().map(|&x| x * x).sum::<f32>() / wav_win.len() as f32).sqrt();
        let rms_f =
            (wav_fake[..WIN_WAV].iter().map(|&x| x * x).sum::<f32>() / WIN_WAV as f32).sqrt();
        // Compare against KokoroModel::decode_with_style on the EXACT same 40-frame slice!
        let sub_pros = crate::kokoro::CachedProsody {
            asr: asr_win.to_vec(),
            f0: f0_win.to_vec(),
            n: n_win.to_vec(),
            l_frames: WIN_L,
            pred_dur: vec![1; WIN_L],
        };
        let wav_kokoro_slice = m_orig
            .decode_with_style(&sub_pros, &ref_s[..STYLE_D], Some(0))
            .unwrap();
        let rms_ks = (wav_kokoro_slice[..WIN_WAV]
            .iter()
            .map(|&x| x * x)
            .sum::<f32>()
            / WIN_WAV as f32)
            .sqrt();
        let slice_diff = wav_fake[..WIN_WAV]
            .iter()
            .zip(&wav_kokoro_slice[..WIN_WAV])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "[DIAG] Stage2 step0 on golden slice: mel_l1={mel_l1:.4} rms_full_slice={rms_r:.4} \
             rms_train_slice={rms_f:.4} rms_kokoro_slice={rms_ks:.4} \
             train_vs_kokoro_slice_maxdiff={slice_diff:.5}"
        );
        // Also check Mel L1 between wav_kokoro_slice and wav_win (full-utterance audio)
        let wk_b = dev.buffer_from_slice(&wav_kokoro_slice[..WIN_WAV]).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            mel_ext
                .encode_extract(&mut enc, &ops, wk_b.view(), &mws_f)
                .unwrap();
            mel_ext
                .encode_mel_l1_from_ws(&mut enc, &ops, &mws_f, &mws_r, dw_b.view(), 45.0, 0.0)
                .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let mel_ks = mws_f.loss_buf.to_vec::<f32>().unwrap()[0];
        eprintln!(
            "[DIAG] KokoroModel::decode_with_style(40-frame slice) vs full-utterance \
             mel_l1={mel_ks:.4}"
        );

        // Check CombinedDisc LSGAN step-0 losses on wav_win vs wav_fake
        let disc = CombinedDisc::new(dev.as_ref(), 32, 32, 42 + 77).unwrap();
        let dws_r = disc.alloc_workspace(dev.as_ref(), 1, WIN_WAV).unwrap();
        let dws_f = disc.alloc_workspace(dev.as_ref(), 1, WIN_WAV).unwrap();
        {
            let mut enc = dev.begin_batch().unwrap();
            disc.encode_d_step_lsgan(
                &mut enc,
                &ops,
                wr_b.view(),
                wf_b.view(),
                &dws_r,
                &dws_f,
                true,
            )
            .unwrap();
            disc.encode_g_step_lsgan(
                &mut enc,
                &ops,
                wr_b.view(),
                wf_b.view(),
                &dws_r,
                &dws_f,
                dw_b.view(),
                1.0,
                2.0,
                0.0,
                true,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }
        let dl = dws_r.read_loss_d().unwrap();
        let (adv, fm) = dws_f.read_loss_g().unwrap();
        eprintln!("[DIAG] CombinedDisc step0: d={dl:.4} adv={adv:.4} fm={fm:.4}");
        assert!(dl.is_finite() && dl < 25.0 && adv.is_finite() && fm.is_finite() && fm < 5.0);
        assert!(self_diff < 1e-6 && f0_rt_diff < 1e-6 && max_rt_diff < 1e-6);
    }
}

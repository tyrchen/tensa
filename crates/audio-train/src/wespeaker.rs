//! Pure-Rust GPU differentiable `WeSpeakerResNet34` (`Wespeaker/wespeaker-voxceleb-resnet34-LM`)
//! speaker embedding and cosine similarity loss (`wss_loss`).
//!
//! All `BatchNorm2d(eval)` layers are folded into their preceding `Conv2d` weights at load time,
//! and every `Conv2d` runs through a zero-copy [`CustomFunction`] backed by
//! `SharedAudioOps::conv2d_implicit_fwd` / `conv2d_implicit_bwd_dx` (CUDA Tensor Cores & Metal).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{collections::BTreeMap, f64::consts::PI, fmt, fs, path::Path, sync::Arc};

use safetensors::SafeTensors;
use tensa_autograd::{CustomFunction, FunctionCtx, Variable, apply_custom, no_grad, stft_diff};
use tensa_core::{CommandList, DType};
use tensa_ops::{ImplicitConv2dParams, SharedAudioOps, TrainBackend};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{
    error::{AudioTrainError, Result},
    param::read_f32_tensor,
};

const PEER_SR: usize = 16_000;
const SR_24K: usize = 24_000;

fn alloc_contig_f32<B: PrimBackend>(
    device: &Device<B>,
    dims: &[usize],
) -> tensa_autograd::Result<Tensor<B>> {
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

#[derive(Debug)]
struct FrozenGpuConv2dFn<B: PrimBackend + TrainBackend> {
    audio: Arc<SharedAudioOps<B>>,
    weight: Tensor<B>,
    bias: Tensor<B>,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FrozenGpuConv2dFn<B> {
    fn name(&self) -> &'static str {
        "FrozenGpuConv2d"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let x = inputs[0].contiguous()?;
        let dims = x.dims();
        let (bsz, c_in, h_in, w_in) = (dims[0], dims[1], dims[2], dims[3]);
        let h_out = (h_in + 2 * self.pad - self.kh) / self.stride + 1;
        let w_out = (w_in + 2 * self.pad - self.kw) / self.stride + 1;
        let y = alloc_contig_f32(x.device(), &[bsz, self.c_out, h_out, w_out])?;
        let dummy_act = alloc_contig_f32(x.device(), &[1])?;
        let params = ImplicitConv2dParams {
            batch: bsz as u32,
            c_in: c_in as u32,
            c_out: self.c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            kh: self.kh as u32,
            kw: self.kw as u32,
            sh: self.stride as u32,
            sw: self.stride as u32,
            ph: self.pad as u32,
            pw: self.pad as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            splits: 1,
            has_act: 0,
            act_slope: 0.0,
        };
        x.device().flush()?;
        let backend = x.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio.conv2d_implicit_fwd(
            &mut enc,
            x.storage().view()?,
            self.weight.storage().view()?,
            self.bias.storage().view()?,
            y.storage().view()?,
            dummy_act.storage().view()?,
            params,
        )?;
        enc.commit_and_wait()?;
        ctx.save_for_backward(vec![x]);
        Ok(y)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let x = &ctx.saved_tensors()[0];
        let x_dims = x.dims();
        let (bsz, c_in, h_in, w_in) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3]);
        let dy = grad_output.data().contiguous()?;
        let dy_dims = dy.dims();
        let (h_out, w_out) = (dy_dims[2], dy_dims[3]);
        let dx = alloc_contig_f32(x.device(), &[bsz, c_in, h_in, w_in])?;
        let params = ImplicitConv2dParams {
            batch: bsz as u32,
            c_in: c_in as u32,
            c_out: self.c_out as u32,
            h_in: h_in as u32,
            w_in: w_in as u32,
            kh: self.kh as u32,
            kw: self.kw as u32,
            sh: self.stride as u32,
            sw: self.stride as u32,
            ph: self.pad as u32,
            pw: self.pad as u32,
            h_out: h_out as u32,
            w_out: w_out as u32,
            splits: 1,
            has_act: 0,
            act_slope: 0.0,
        };
        dy.device().flush()?;
        let backend = dy.device().backend();
        let mut enc = backend.begin_batch()?;
        self.audio.conv2d_implicit_bwd_dx(
            &mut enc,
            dy.storage().view()?,
            self.weight.storage().view()?,
            dx.storage().view()?,
            params,
            false,
        )?;
        enc.commit_and_wait()?;
        Ok(vec![Some(Variable::constant(dx))])
    }
}

#[derive(Clone)]
struct FoldedConv2d<B: PrimBackend + TrainBackend> {
    audio: Arc<SharedAudioOps<B>>,
    weight: Tensor<B>,
    bias: Tensor<B>,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
}

impl<B: PrimBackend + TrainBackend> FoldedConv2d<B> {
    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let f = FrozenGpuConv2dFn {
            audio: Arc::clone(&self.audio),
            weight: self.weight.clone(),
            bias: self.bias.clone(),
            c_out: self.c_out,
            kh: self.kh,
            kw: self.kw,
            stride: self.stride,
            pad: self.pad,
        };
        Ok(apply_custom(f, &[x])?)
    }
}

struct ResNetBasicBlock<B: PrimBackend + TrainBackend> {
    conv1: FoldedConv2d<B>,
    conv2: FoldedConv2d<B>,
    shortcut: Option<FoldedConv2d<B>>,
}

impl<B: PrimBackend + TrainBackend> ResNetBasicBlock<B> {
    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h = self.conv1.forward(x)?.relu()?;
        let h = self.conv2.forward(&h)?;
        let sc = match &self.shortcut {
            Some(s) => s.forward(x)?,
            None => x.clone(),
        };
        Ok(h.add(&sc)?.relu()?)
    }
}

/// Frozen GPU differentiable `WeSpeakerResNet34` speaker embedder (256-dim).
pub struct WeSpeakerResNet34<B: PrimBackend + TrainBackend> {
    dev: Device<B>,
    conv1: FoldedConv2d<B>,
    layers: Vec<ResNetBasicBlock<B>>,
    seg_w: Tensor<B>,
    seg_b: Tensor<B>,
    mel_fb_t: Tensor<B>,
    hamming: Vec<f32>,
}

impl<B: PrimBackend + TrainBackend> fmt::Debug for WeSpeakerResNet34<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeSpeakerResNet34")
            .field("blocks", &self.layers.len())
            .finish_non_exhaustive()
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_conv_bn<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    audio: &Arc<SharedAudioOps<B>>,
    st: &SafeTensors<'_>,
    conv_key: &str,
    bn_prefix: &str,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> Result<FoldedConv2d<B>> {
    let (_, w_raw) = read_f32_tensor(st, conv_key)?;
    let (_, gamma) = read_f32_tensor(st, &format!("{bn_prefix}.weight"))?;
    let (_, beta) = read_f32_tensor(st, &format!("{bn_prefix}.bias"))?;
    let (_, mean) = read_f32_tensor(st, &format!("{bn_prefix}.running_mean"))?;
    let (_, var) = read_f32_tensor(st, &format!("{bn_prefix}.running_var"))?;
    let fan_in = c_in * k * k;
    if w_raw.len() != c_out * fan_in {
        return Err(AudioTrainError::InvalidArg(format!(
            "{conv_key}: expected {} elems, got {}",
            c_out * fan_in,
            w_raw.len()
        )));
    }
    for (suffix, vals) in [
        ("weight", &gamma),
        ("bias", &beta),
        ("running_mean", &mean),
        ("running_var", &var),
    ] {
        if vals.len() != c_out {
            return Err(AudioTrainError::InvalidArg(format!(
                "{bn_prefix}.{suffix}: expected {c_out} elems, got {}",
                vals.len()
            )));
        }
    }
    let mut w_folded = vec![0.0_f32; c_out * fan_in];
    let mut b_folded = vec![0.0_f32; c_out];
    for o in 0..c_out {
        if !var[o].is_finite() || var[o] < 0.0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "{bn_prefix}.running_var[{o}] invalid variance {}",
                var[o]
            )));
        }
        let scale = gamma[o] / (var[o] + 1e-5_f32).sqrt();
        b_folded[o] = beta[o] - mean[o] * scale;
        let base = o * fan_in;
        for i in 0..fan_in {
            w_folded[base + i] = w_raw[base + i] * scale;
        }
    }
    Ok(FoldedConv2d {
        audio: Arc::clone(audio),
        weight: Tensor::from_slice_f32(dev, &w_folded, [c_out, fan_in])?,
        bias: Tensor::from_slice_f32(dev, &b_folded, [c_out])?,
        c_out,
        kh: k,
        kw: k,
        stride,
        pad,
    })
}

fn build_kaldi_mel_fb_t() -> Vec<f32> {
    let n_fft = 512usize;
    let n_freq = n_fft / 2 + 1;
    let n_mels = 80usize;
    let hz2mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel2hz = |m: f64| 700.0 * (10.0_f64.powf(m / 2595.0) - 1.0);
    let m_lo = hz2mel(0.0);
    let m_hi = hz2mel(PEER_SR as f64 * 0.5);
    let hz: Vec<f64> = (0..(n_mels + 2))
        .map(|i| mel2hz(m_lo + (m_hi - m_lo) * (i as f64) / ((n_mels + 1) as f64)))
        .collect();
    let mut fb_t = vec![0.0_f32; n_freq * n_mels];
    for k in 0..n_freq {
        let f = (PEER_SR as f64 * 0.5) * (k as f64) / ((n_freq - 1) as f64);
        for m in 0..n_mels {
            let (lo, ce, hi) = (hz[m], hz[m + 1], hz[m + 2]);
            let up = (f - lo) / (ce - lo + 1e-8);
            let dn = (hi - f) / (hi - ce + 1e-8);
            fb_t[k * n_mels + m] = up.min(dn).max(0.0) as f32;
        }
    }
    fb_t
}

/// Differentiable 24 kHz -> 16 kHz linear downsample (`2/3` ratio) via exact 3->2 block
/// interpolation (`out[2k] = 0.75*x[3k] + 0.25*x[3k+1]`, `out[2k+1] = 0.25*x[3k+1] +
/// 0.75*x[3k+2]`).
fn downsample_24k_to_16k<B: PrimBackend>(
    dev: &Device<B>,
    wav_24k: &Variable<B>,
) -> Result<Variable<B>> {
    let dims = wav_24k.dims();
    if dims.len() != 2 || dims[1] < 3 {
        return Err(AudioTrainError::InvalidArg(format!(
            "downsample_24k_to_16k expects [B, L >= 3], got shape {dims:?}"
        )));
    }
    let (bsz, len) = (dims[0], dims[1]);
    let groups = len / 3;
    let trimmed = wav_24k
        .narrow(1, 0, groups * 3)?
        .reshape([bsz, groups, 3])?;
    let kernel = Variable::constant(Tensor::from_slice_f32(
        dev,
        &[0.75_f32, 0.0, 0.25, 0.25, 0.0, 0.75],
        [3, 2],
    )?);
    let y = trimmed.matmul(&kernel)?;
    Ok(y.reshape([bsz, groups * 2])?)
}

impl<B: PrimBackend + TrainBackend> WeSpeakerResNet34<B> {
    /// Loads a `WeSpeakerResNet34` safetensors checkpoint (converted from
    /// `Wespeaker/wespeaker-voxceleb-resnet34-LM`).
    ///
    /// # Errors
    /// Propagates file I/O, safetensors, or GPU allocation errors.
    pub fn load(dev: &Device<B>, path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes)?;
        let audio = Arc::new(dev.backend().load_audio_ops()?);

        let conv1 = fold_conv_bn(dev, &audio, &st, "conv1.weight", "bn1", 1, 32, 3, 1, 1)?;
        let stage_specs = [
            ("layer1", 3usize, 32usize, 32usize, 1usize),
            ("layer2", 4, 32, 64, 2),
            ("layer3", 6, 64, 128, 2),
            ("layer4", 3, 128, 256, 2),
        ];
        let mut layers = Vec::with_capacity(16);
        for (lname, n_blk, mut c_in, c_out, first_s) in stage_specs {
            for bi in 0..n_blk {
                let s = if bi == 0 { first_s } else { 1 };
                let pfx = format!("{lname}.{bi}");
                let c1 = fold_conv_bn(
                    dev,
                    &audio,
                    &st,
                    &format!("{pfx}.conv1.weight"),
                    &format!("{pfx}.bn1"),
                    c_in,
                    c_out,
                    3,
                    s,
                    1,
                )?;
                let c2 = fold_conv_bn(
                    dev,
                    &audio,
                    &st,
                    &format!("{pfx}.conv2.weight"),
                    &format!("{pfx}.bn2"),
                    c_out,
                    c_out,
                    3,
                    1,
                    1,
                )?;
                let shortcut = if s != 1 || c_in != c_out {
                    Some(fold_conv_bn(
                        dev,
                        &audio,
                        &st,
                        &format!("{pfx}.shortcut.0.weight"),
                        &format!("{pfx}.shortcut.1"),
                        c_in,
                        c_out,
                        1,
                        s,
                        0,
                    )?)
                } else {
                    None
                };
                layers.push(ResNetBasicBlock {
                    conv1: c1,
                    conv2: c2,
                    shortcut,
                });
                c_in = c_out;
            }
        }

        let (_, seg_w_v) = read_f32_tensor(&st, "seg_1.weight")?;
        let (_, seg_b_v) = read_f32_tensor(&st, "seg_1.bias")?;
        let embed_dim = seg_b_v.len();
        if embed_dim == 0 || !seg_w_v.len().is_multiple_of(embed_dim) {
            return Err(AudioTrainError::InvalidArg(format!(
                "seg_1 shape mismatch: weight len {} not divisible by bias len {embed_dim}",
                seg_w_v.len()
            )));
        }
        let in_dim = seg_w_v.len() / embed_dim;
        let seg_w = Tensor::from_slice_f32(dev, &seg_w_v, [embed_dim, in_dim])?;
        let seg_b = Tensor::from_slice_f32(dev, &seg_b_v, [embed_dim])?;

        let mut ham = vec![0.0_f32; 512];
        let pad_l = (512 - 400) / 2;
        for i in 0..400 {
            ham[pad_l + i] = (0.54 - 0.46 * (2.0 * PI * i as f64 / 399.0).cos()) as f32;
        }
        let mel_fb_t = Tensor::from_slice_f32(dev, &build_kaldi_mel_fb_t(), [257, 80])?;

        Ok(Self {
            dev: dev.clone(),
            conv1,
            layers,
            seg_w,
            seg_b,
            mel_fb_t,
            hamming: ham,
        })
    }

    fn fbank80(&self, wav: &Variable<B>, sr: usize) -> Result<Variable<B>> {
        let wav16 = match sr {
            SR_24K => downsample_24k_to_16k(&self.dev, wav)?,
            PEER_SR => wav.clone(),
            other => {
                return Err(AudioTrainError::InvalidArg(format!(
                    "WeSpeakerResNet34 supports sr=16000 or sr=24000, got {other}"
                )));
            }
        };
        let spec = stft_diff(&wav16, 512, 160, Some(&self.hamming))?;
        let re = spec.narrow(-1, 0, 1)?.squeeze(Some(-1))?;
        let im = spec.narrow(-1, 1, 1)?.squeeze(Some(-1))?;
        let power = re.square()?.add(&im.square()?)?;
        let mel = power.matmul(&Variable::constant(self.mel_fb_t.clone()))?;
        let log_mel = mel.add_scalar(1e-10)?.log()?;
        let mean = log_mel.mean_dim(1, true)?;
        Ok(log_mel.sub(&mean)?)
    }

    /// Computes `[B, 256]` speaker embedding for `wav: [B, L]` at `sr` Hz (`16_000` or `24_000`).
    ///
    /// # Errors
    /// Propagates invalid-sample-rate or tensor/autograd errors.
    pub fn embed(&self, wav: &Variable<B>, sr: usize) -> Result<Variable<B>> {
        let fb = self.fbank80(wav, sr)?;
        let x = fb.transpose(1, 2)?.contiguous()?.unsqueeze(1)?;
        let mut h = self.conv1.forward(&x)?.relu()?;
        for blk in &self.layers {
            h = blk.forward(&h)?;
        }
        let dims = h.dims();
        let (bsz, c, f, t) = (dims[0], dims[1], dims[2], dims[3]);
        let h_flat = h.reshape([bsz, c * f, t])?;
        let mean = h_flat.mean_dim(2, true)?;
        let var = h_flat.sub(&mean)?.square()?.mean_dim(2, true)?;
        let std = var.add_scalar(1e-7)?.sqrt()?;
        let stats = Variable::cat(&[&mean.squeeze(Some(2))?, &std.squeeze(Some(2))?], 1)?;
        let seg_w = Variable::constant(self.seg_w.clone());
        let seg_b = Variable::constant(self.seg_b.clone());
        Ok(stats.linear(&seg_w, Some(&seg_b))?)
    }

    /// Differentiable speaker-similarity loss `1 - mean(cos(embed(fake), embed(real).detach()))`.
    ///
    /// # Errors
    /// Propagates tensor/autograd errors.
    pub fn wss_loss(&self, fake: &Variable<B>, real: &Tensor<B>, sr: usize) -> Result<Variable<B>> {
        let ef = self.embed(fake, sr)?;
        let er = no_grad(|| {
            Ok::<_, AudioTrainError>(
                self.embed(&Variable::constant(real.clone()), sr)?
                    .data()
                    .clone(),
            )
        })?;
        let er_v = Variable::constant(er);
        let dot = ef.mul(&er_v)?.sum_dim(1, false)?;
        let nf = ef.square()?.sum_dim(1, false)?.add_scalar(1e-8)?.sqrt()?;
        let nr = er_v.square()?.sum_dim(1, false)?.add_scalar(1e-8)?.sqrt()?;
        let cos = dot.div(&nf.mul(&nr)?)?.mean_all()?;
        Ok(cos.neg()?.add_scalar(1.0)?)
    }

    /// Exports key-count summary for diagnostics.
    #[must_use]
    pub fn layer_summary(&self) -> BTreeMap<&'static str, usize> {
        let mut m = BTreeMap::new();
        m.insert("resnet_blocks", self.layers.len());
        m
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;
    use tensa_tensor::Device;

    use super::*;

    #[test]
    fn test_should_build_kaldi_mel_filterbank_and_downsample() {
        let fb = build_kaldi_mel_fb_t();
        assert_eq!(fb.len(), 257 * 80);
        assert!(fb.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        assert!(fb.iter().any(|v| *v > 0.5));

        let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
        let wav = Variable::new(
            Tensor::from_slice_f32(&dev, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], [1, 6]).unwrap(),
            true,
        );
        let ds = downsample_24k_to_16k(&dev, &wav).unwrap();
        assert_eq!(ds.dims(), &[1, 4]);
        let v = ds.data().to_vec_f32().unwrap();
        assert!((v[0] - 1.0).abs() < 1e-6);
        assert!((v[1] - 1.0).abs() < 1e-6);
        assert!((v[2] - 2.0).abs() < 1e-6);
        assert!((v[3] - 2.0).abs() < 1e-6);

        let loss = ds.sum_all().unwrap();
        loss.backward().unwrap();
        let g = wav.grad().expect("wav grad").to_vec_f32().unwrap();
        assert_eq!(g.len(), 6);
        assert!(g.iter().all(|x| x.is_finite() && *x > 0.0));
    }

    #[test]
    fn test_should_reject_short_batchnorm_tensors_during_fold() {
        use safetensors::{Dtype, tensor::TensorView};

        let w_bytes: Vec<u8> = vec![0.0_f32; 32 * 9]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let empty_f32: Vec<u8> = Vec::new();
        let full_bn: Vec<u8> = vec![1.0_f32; 32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tensors = vec![
            (
                "conv1.weight",
                TensorView::new(Dtype::F32, vec![32, 1, 3, 3], &w_bytes).unwrap(),
            ),
            (
                "bn1.weight",
                TensorView::new(Dtype::F32, vec![0], &empty_f32).unwrap(),
            ),
            (
                "bn1.bias",
                TensorView::new(Dtype::F32, vec![32], &full_bn).unwrap(),
            ),
            (
                "bn1.running_mean",
                TensorView::new(Dtype::F32, vec![32], &full_bn).unwrap(),
            ),
            (
                "bn1.running_var",
                TensorView::new(Dtype::F32, vec![32], &full_bn).unwrap(),
            ),
        ];
        let raw = safetensors::serialize(tensors, None).unwrap();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        fs::write(tmp.path(), raw).unwrap();

        #[cfg(target_os = "macos")]
        {
            if let Ok(ctx) = tensa_metal::MetalContext::new() {
                let dev = Device::new(Arc::new(ctx)).unwrap();
                let res = WeSpeakerResNet34::load(&dev, tmp.path());
                assert!(matches!(res, Err(AudioTrainError::InvalidArg(_))));
            }
        }
    }
}

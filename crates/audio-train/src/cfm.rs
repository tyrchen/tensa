//! Pure-Rust GPU Optimal-Transport Conditional Flow Matching (OT-CFM) Mel Decoder (`CfmMelNet`)
//! and dilated 1D ConvNeXt-FiLM building block (`ConvNeXtBlockFilm`) on `tensa` (Metal & CUDA).
//!
//! Takes coarse acoustic Mel (`mel_pred`) + encoder/decoder hidden features (`h_mel`) +
//! speaker conditioning (`spk_cond`) and integrates a 1D ConvNeXt-UNet velocity field with
//! Classifier-Free Guidance (CFG) and F5-TTS sway-scheduled Euler ODE sampling from Gaussian
//! noise onto the sharp, on-manifold Log-Mel distribution.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, f32::consts::PI, sync::Arc};

use rand::{Rng, SeedableRng, rngs::StdRng};
use tensa_autograd::{CustomFunction, FunctionCtx, Variable, apply_custom};
use tensa_core::{CommandList, DType};
use tensa_nn::{LayerNorm, Linear, Module, Parameter, init, join_prefix};
use tensa_ops::{Conv1dDwParams, SharedAudioOps};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{
    error::{AudioTrainError, Result},
    vocos24k::VOCOS_NMELS,
};

/// Log-Mel normalization mean for `Vocos-mel-24khz` (`[-16.1, +5.0]`).
pub const MEL_NORM_MEAN: f32 = -5.0;
/// Log-Mel normalization std for `Vocos-mel-24khz`.
pub const MEL_NORM_STD: f32 = 3.5;
/// OT-CFM minimum noise floor (`Lipman et al. 2023`).
pub const CFM_SIGMA_MIN: f32 = 1e-4;

const TIME_DIM: usize = 64;
const COND_DIM: usize = 256;
const CFM_DIM: usize = 512;
const CFM_MID: usize = 1536;
const CFM_DILATIONS: [usize; 8] = [1, 2, 1, 2, 1, 2, 1, 1];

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

/// Fused channel-last dilated depthwise Conv1d autograd op (`[B, T, C]`, weight `[K, C]`,
/// bias `[C]`) backed by `SharedAudioOps::conv1d_dw_{fwd,bwd_dx,bwd_dw}` on Metal/CUDA with
/// an exact single-op CPU fallback.
#[derive(Debug)]
struct FusedConv1dDwFn<B: PrimBackend> {
    audio: Option<Arc<SharedAudioOps<B>>>,
    pad_left: usize,
    dilation: usize,
}

impl<B: PrimBackend> CustomFunction<B> for FusedConv1dDwFn<B> {
    fn name(&self) -> &'static str {
        "AudioTrainConv1dDw"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        let x = inputs[0].contiguous()?;
        let w_kc = inputs[1].contiguous()?;
        let bias = inputs[2].contiguous()?;
        let x_dims = x.dims();
        let w_dims = w_kc.dims();
        if x_dims.len() != 3 || w_dims.len() != 2 || w_dims[1] != x_dims[2] {
            return Err(tensa_autograd::AutogradError::InvalidGrad(format!(
                "Conv1dDw shape mismatch: x={x_dims:?}, w={w_dims:?}"
            )));
        }
        let (bsz, t_len, ch) = (x_dims[0], x_dims[1], x_dims[2]);
        let k_sz = w_dims[0];
        let dev = x.device();

        if let Some(ref audio) = self.audio {
            let w_ck = w_kc.transpose(0, 1)?.contiguous()?;
            let y = alloc_contig_f32(dev, &[bsz, t_len, ch])?;
            let params = Conv1dDwParams {
                batch: u32::try_from(bsz).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad("batch exceeds u32::MAX".to_owned())
                })?,
                t_len: u32::try_from(t_len).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad("t_len exceeds u32::MAX".to_owned())
                })?,
                channels: u32::try_from(ch).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "channels exceeds u32::MAX".to_owned(),
                    )
                })?,
                kernel_size: u32::try_from(k_sz).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "kernel_size exceeds u32::MAX".to_owned(),
                    )
                })?,
                pad: u32::try_from(self.pad_left).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "pad_left exceeds u32::MAX".to_owned(),
                    )
                })?,
                has_bias: 1,
                beta: 0.0,
                _pad0: u32::try_from(self.dilation).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "dilation exceeds u32::MAX".to_owned(),
                    )
                })?,
            };
            dev.flush()?;
            let mut enc = dev.backend().begin_batch()?;
            audio.conv1d_dw_fwd(
                &mut enc,
                x.storage().view()?,
                w_ck.storage().view()?,
                bias.storage().view()?,
                y.storage().view()?,
                params,
            )?;
            enc.commit_and_wait()?;
            ctx.save_for_backward(vec![x, w_ck]);
            return Ok(y);
        }

        // Exact fused CPU path (when backend does not provide GPU SharedAudioOps).
        let x_s = x.to_vec_f32()?;
        let w_s = w_kc.to_vec_f32()?;
        let b_s = bias.to_vec_f32()?;
        let mut y_s = vec![0.0_f32; bsz * t_len * ch];
        let pad_i = self.pad_left as isize;
        let dil_i = self.dilation as isize;
        let t_i = t_len as isize;
        for b in 0..bsz {
            let base = b * t_len * ch;
            for t in 0..t_len {
                let dst = base + t * ch;
                y_s[dst..dst + ch].copy_from_slice(&b_s);
                for k in 0..k_sz {
                    let ti = (t as isize) + (k as isize) * dil_i - pad_i;
                    if ti >= 0 && ti < t_i {
                        let src = base + (ti as usize) * ch;
                        let w_row = k * ch;
                        for c in 0..ch {
                            y_s[dst + c] = x_s[src + c].mul_add(w_s[w_row + c], y_s[dst + c]);
                        }
                    }
                }
            }
        }
        let out = Tensor::from_slice_f32(dev, &y_s, [bsz, t_len, ch])?;
        ctx.save_for_backward(vec![x, w_kc]);
        Ok(out)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let x = &saved[0];
        let w_saved = &saved[1];
        let dy = grad_output.data().contiguous()?;
        let x_dims = x.dims();
        let (bsz, t_len, ch) = (x_dims[0], x_dims[1], x_dims[2]);
        let dev = x.device();

        if let Some(ref audio) = self.audio {
            let k_sz = w_saved.dims()[1];
            let dx = alloc_contig_f32(dev, &[bsz, t_len, ch])?;
            let dw_ck = alloc_contig_f32(dev, &[ch, k_sz])?;
            let db = alloc_contig_f32(dev, &[ch])?;
            let params = Conv1dDwParams {
                batch: u32::try_from(bsz).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad("batch exceeds u32::MAX".to_owned())
                })?,
                t_len: u32::try_from(t_len).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad("t_len exceeds u32::MAX".to_owned())
                })?,
                channels: u32::try_from(ch).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "channels exceeds u32::MAX".to_owned(),
                    )
                })?,
                kernel_size: u32::try_from(k_sz).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "kernel_size exceeds u32::MAX".to_owned(),
                    )
                })?,
                pad: u32::try_from(self.pad_left).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "pad_left exceeds u32::MAX".to_owned(),
                    )
                })?,
                has_bias: 1,
                beta: 0.0,
                _pad0: u32::try_from(self.dilation).map_err(|_| {
                    tensa_autograd::AutogradError::InvalidGrad(
                        "dilation exceeds u32::MAX".to_owned(),
                    )
                })?,
            };
            dev.flush()?;
            let mut enc = dev.backend().begin_batch()?;
            audio.conv1d_dw_bwd_dx(
                &mut enc,
                dy.storage().view()?,
                w_saved.storage().view()?,
                dx.storage().view()?,
                params,
            )?;
            audio.conv1d_dw_bwd_dw(
                &mut enc,
                x.storage().view()?,
                dy.storage().view()?,
                dw_ck.storage().view()?,
                db.storage().view()?,
                params,
            )?;
            enc.commit_and_wait()?;
            let dw_kc = dw_ck.transpose(0, 1)?.contiguous()?;
            return Ok(vec![
                Some(Variable::constant(dx)),
                Some(Variable::constant(dw_kc)),
                Some(Variable::constant(db)),
            ]);
        }

        // Exact fused CPU backward.
        let k_sz = w_saved.dims()[0];
        let x_s = x.to_vec_f32()?;
        let w_s = w_saved.to_vec_f32()?;
        let dy_s = dy.to_vec_f32()?;
        let mut dx_s = vec![0.0_f32; bsz * t_len * ch];
        let mut dw_s = vec![0.0_f32; k_sz * ch];
        let mut db_s = vec![0.0_f32; ch];
        let pad_i = self.pad_left as isize;
        let dil_i = self.dilation as isize;
        let t_i = t_len as isize;
        for b in 0..bsz {
            let base = b * t_len * ch;
            for t in 0..t_len {
                let row = base + t * ch;
                for c in 0..ch {
                    db_s[c] += dy_s[row + c];
                }
                for k in 0..k_sz {
                    let to = (t as isize) + pad_i - (k as isize) * dil_i;
                    if to >= 0 && to < t_i {
                        let dy_row = base + (to as usize) * ch;
                        let w_row = k * ch;
                        for c in 0..ch {
                            dx_s[row + c] = dy_s[dy_row + c].mul_add(w_s[w_row + c], dx_s[row + c]);
                        }
                    }
                    let ti = (t as isize) + (k as isize) * dil_i - pad_i;
                    if ti >= 0 && ti < t_i {
                        let x_row = base + (ti as usize) * ch;
                        let dw_row = k * ch;
                        for c in 0..ch {
                            dw_s[dw_row + c] =
                                x_s[x_row + c].mul_add(dy_s[row + c], dw_s[dw_row + c]);
                        }
                    }
                }
            }
        }
        Ok(vec![
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &dx_s,
                [bsz, t_len, ch],
            )?)),
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &dw_s,
                [k_sz, ch],
            )?)),
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &db_s,
                [ch],
            )?)),
        ])
    }
}

/// Dilated 1D ConvNeXt block with FiLM conditioning operating natively in channel-last `[B, T, C]`.
/// Supports both causal (`symmetric = false`) and non-causal symmetric (`symmetric = true`)
/// depthwise convolutions via a single fused GPU `audio_conv1d_dw` autograd kernel.
#[derive(Debug, Clone)]
pub struct ConvNeXtBlockFilm<B: PrimBackend> {
    /// Channel dimension.
    pub dim: usize,
    /// Depthwise kernel size (e.g. `7`).
    pub kernel_size: usize,
    /// Dilation factor (`>= 1`).
    pub dilation: usize,
    /// Left padding in frames.
    pub pad_left: usize,
    /// Right padding in frames (`0` when causal, `pad_left` when symmetric).
    pub pad_right: usize,
    /// Depthwise weights `[kernel_size, dim]`.
    pub dw_weight: Parameter<B>,
    /// Depthwise bias `[dim]`.
    pub dw_bias: Parameter<B>,
    /// Channel LayerNorm (`[B, T, C]` over trailing axis `C`).
    pub norm: LayerNorm<B>,
    /// Pointwise FFN expansion (`dim -> mid_dim`).
    pub pw1: Linear<B>,
    /// Pointwise FFN projection (`mid_dim -> dim`).
    pub pw2: Linear<B>,
    audio_ops: Option<Arc<SharedAudioOps<B>>>,
}

impl<B: PrimBackend> ConvNeXtBlockFilm<B> {
    /// Creates a [`ConvNeXtBlockFilm`] on `dev`.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if `kernel_size == 0` or `dilation == 0`,
    /// or propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        dim: usize,
        mid_dim: usize,
        kernel_size: usize,
        dilation: usize,
        symmetric: bool,
    ) -> Result<Self> {
        let audio_ops = dev.backend().load_audio_ops().ok().map(Arc::new);
        Self::new_with_audio_ops(
            dev,
            dim,
            mid_dim,
            kernel_size,
            dilation,
            symmetric,
            audio_ops,
        )
    }

    fn new_with_audio_ops(
        dev: &Device<B>,
        dim: usize,
        mid_dim: usize,
        kernel_size: usize,
        dilation: usize,
        symmetric: bool,
        audio_ops: Option<Arc<SharedAudioOps<B>>>,
    ) -> Result<Self> {
        if kernel_size == 0 || dilation == 0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "ConvNeXtBlockFilm requires kernel_size > 0 and dilation > 0, got k={kernel_size} \
                 d={dilation}"
            )));
        }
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
            audio_ops,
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
        let dw_w = self.dw_weight.var();
        let dw_b = self.dw_bias.var();
        let h = apply_custom(
            FusedConv1dDwFn {
                audio: self.audio_ops.clone(),
                pad_left: self.pad_left,
                dilation: self.dilation,
            },
            &[x, &dw_w, &dw_b],
        )?;
        let h = self
            .norm
            .forward(&h)?
            .mul(&scale.add_scalar(1.0)?)?
            .add(shift)?;
        let h = self.pw2.forward(&self.pw1.forward(&h)?.silu()?)?;
        Ok(x.add(&h)?)
    }
}

impl<B: PrimBackend> Module<B> for ConvNeXtBlockFilm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "dw.weight"), self.dw_weight.clone());
        out.insert(join_prefix(prefix, "dw.bias"), self.dw_bias.clone());
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.pw1.named_parameters(&join_prefix(prefix, "pw1"), out);
        self.pw2.named_parameters(&join_prefix(prefix, "pw2"), out);
    }
}

/// Normalizes raw `Vocos-mel-24khz` Log-Mel into approximately unit Gaussian range.
///
/// # Errors
/// Propagates tensor arithmetic errors.
pub fn normalize_mel<B: PrimBackend>(mel: &Tensor<B>) -> Result<Tensor<B>> {
    Ok(mel
        .add_scalar(-MEL_NORM_MEAN)?
        .mul_scalar(1.0 / MEL_NORM_STD)?)
}

/// Denormalizes unit-range Mel back to raw `Vocos-mel-24khz` Log-Mel.
///
/// # Errors
/// Propagates autograd arithmetic errors.
pub fn denormalize_mel_var<B: PrimBackend>(x: &Variable<B>) -> Result<Variable<B>> {
    Ok(x.mul_scalar(MEL_NORM_STD)?.add_scalar(MEL_NORM_MEAN)?)
}

/// Updates GPU-resident EMA shadow buffers in-place:
/// `ema = decay * ema + (1 - decay) * param.data()` with zero host synchronization.
///
/// # Errors
/// Returns [`AudioTrainError::InvalidArg`] if slice lengths mismatch or `decay` is outside `[0,
/// 1]`.
pub fn ema_update<B: PrimBackend>(
    ema_bufs: &mut [Tensor<B>],
    params: &[Parameter<B>],
    decay: f32,
) -> Result<()> {
    if ema_bufs.len() != params.len() {
        return Err(AudioTrainError::InvalidArg(format!(
            "ema_update length mismatch: {} bufs vs {} params",
            ema_bufs.len(),
            params.len()
        )));
    }
    if !(0.0..=1.0).contains(&decay) || !decay.is_finite() {
        return Err(AudioTrainError::InvalidArg(format!(
            "ema_update decay must be in [0, 1], got {decay}"
        )));
    }
    let one_minus = 1.0 - decay;
    for (ema, p) in ema_bufs.iter_mut().zip(params.iter()) {
        *ema = ema
            .mul_scalar(decay)?
            .add(&p.data().mul_scalar(one_minus)?)?;
    }
    Ok(())
}

fn sinusoidal_time_emb<B: PrimBackend>(dev: &Device<B>, t_vals: &[f32]) -> Result<Variable<B>> {
    let bsz = t_vals.len();
    let half = TIME_DIM / 2;
    let mut out = Vec::with_capacity(bsz * TIME_DIM);
    for &t in t_vals {
        for k in 0..half {
            let freq = (-(k as f32) * (1000.0_f32.ln()) / (half - 1) as f32).exp() * 1000.0;
            let ang = t * freq;
            out.push(ang.sin());
            out.push(ang.cos());
        }
    }
    Ok(Variable::constant(Tensor::from_slice_f32(
        dev,
        &out,
        [bsz, TIME_DIM],
    )?))
}

fn sample_randn_vec(len: usize, std: f32, rng: &mut StdRng) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let u1: f32 = rng.random_range(1e-7_f32..1.0_f32);
        let u2: f32 = rng.random_range(0.0_f32..1.0_f32);
        let r = (-2.0 * u1.ln()).sqrt() * std;
        let theta = 2.0 * PI * u2;
        out.push(r * theta.cos());
        if i + 1 < len {
            out.push(r * theta.sin());
        }
        i += 2;
    }
    out
}

/// 1D ConvNeXt-UNet Velocity Field for Optimal-Transport Conditional Flow Matching (`~15.5M`
/// params).
#[derive(Debug, Clone)]
pub struct CfmMelNet<B: PrimBackend> {
    /// Input projection (`2 * n_mel + h_dim -> 512`).
    pub in_proj: Linear<B>,
    /// Input LayerNorm.
    pub in_norm: LayerNorm<B>,
    /// Timestep embedding MLP layer 0 (`64 -> 256`).
    pub time_mlp_0: Linear<B>,
    /// Timestep embedding MLP layer 2 (`256 -> 256`).
    pub time_mlp_2: Linear<B>,
    /// Speaker conditioning projection (`spk_dim -> 256`).
    pub spk_proj: Linear<B>,
    /// Per-block FiLM conditioning MLP layer 0 (`256 -> 256`).
    pub film_0: Linear<B>,
    /// Per-block FiLM conditioning MLP layer 2 (`256 -> 8 * 2 * 512`).
    pub film_2: Linear<B>,
    /// 8 symmetric ConvNeXt-FiLM blocks with UNet skip connections across `(0..4) <-> (4..8)`.
    pub blocks: Vec<ConvNeXtBlockFilm<B>>,
    /// Output LayerNorm.
    pub out_norm: LayerNorm<B>,
    /// Velocity output head (`512 -> n_mel`).
    pub out_proj: Linear<B>,
    /// Number of Mel/latent channels (default [`VOCOS_NMELS`] = `100`).
    pub n_mel: usize,
    /// Hidden conditioning dimension (e.g. `384`).
    pub h_dim: usize,
    /// Speaker conditioning dimension (e.g. `256`).
    pub spk_dim: usize,
}

impl<B: PrimBackend> CfmMelNet<B> {
    /// Constructs a new [`CfmMelNet`] configured for 100-bin `Vocos-mel-24khz` spectrograms.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, h_dim: usize, spk_dim: usize) -> Result<Self> {
        Self::with_mel_dim(dev, VOCOS_NMELS, h_dim, spk_dim)
    }

    /// Constructs a new [`CfmMelNet`] with an explicit Mel/latent channel count `n_mel`.
    ///
    /// # Errors
    /// Returns [`AudioTrainError::InvalidArg`] if any dimension is zero, or propagates allocation
    /// errors.
    pub fn with_mel_dim(
        dev: &Device<B>,
        n_mel: usize,
        h_dim: usize,
        spk_dim: usize,
    ) -> Result<Self> {
        if n_mel == 0 || h_dim == 0 || spk_dim == 0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "CfmMelNet dimensions must be > 0, got n_mel={n_mel} h_dim={h_dim} \
                 spk_dim={spk_dim}"
            )));
        }
        let audio_ops = dev.backend().load_audio_ops().ok().map(Arc::new);
        let mut blocks = Vec::with_capacity(CFM_DILATIONS.len());
        for &d in &CFM_DILATIONS {
            blocks.push(ConvNeXtBlockFilm::new_with_audio_ops(
                dev,
                CFM_DIM,
                CFM_MID,
                7,
                d,
                true,
                audio_ops.clone(),
            )?);
        }
        Ok(Self {
            in_proj: Linear::new(dev, 2 * n_mel + h_dim, CFM_DIM, true)?,
            in_norm: LayerNorm::new(dev, CFM_DIM, 1e-5)?,
            time_mlp_0: Linear::new(dev, TIME_DIM, COND_DIM, true)?,
            time_mlp_2: Linear::new(dev, COND_DIM, COND_DIM, true)?,
            spk_proj: Linear::new(dev, spk_dim, COND_DIM, true)?,
            film_0: Linear::new(dev, COND_DIM, COND_DIM, true)?,
            film_2: Linear::new(dev, COND_DIM, CFM_DILATIONS.len() * 2 * CFM_DIM, true)?,
            blocks,
            out_norm: LayerNorm::new(dev, CFM_DIM, 1e-5)?,
            out_proj: Linear::new(dev, CFM_DIM, n_mel, true)?,
            n_mel,
            h_dim,
            spk_dim,
        })
    }

    /// Predicts velocity `v_theta(x_t, t, mel_cond, h_mel, spk_cond)` of shape `[B, T, n_mel]`.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x_t: &Variable<B>,
        t_vals: &[f32],
        mel_cond: &Variable<B>,
        h_mel: &Variable<B>,
        spk_cond: &Variable<B>,
        f_mask: Option<&Variable<B>>,
    ) -> Result<Variable<B>> {
        let dev = x_t.device();
        let bsz = x_t.dims()[0];
        let inp = Variable::cat(&[x_t, mel_cond, h_mel], -1)?;
        let mut h = self.in_norm.forward(&self.in_proj.forward(&inp)?)?;
        let mask_3d = match f_mask {
            Some(m) => Some(m.unsqueeze(-1)?),
            None => None,
        };
        if let Some(ref m3) = mask_3d {
            h = h.mul(m3)?;
        }

        let t_emb = sinusoidal_time_emb(dev, t_vals)?;
        let t_h = self
            .time_mlp_2
            .forward(&self.time_mlp_0.forward(&t_emb)?.silu()?)?;
        let cond = t_h.add(&self.spk_proj.forward(spk_cond)?)?;
        let film = self
            .film_2
            .forward(&self.film_0.forward(&cond)?.silu()?)?
            .reshape([bsz, self.blocks.len(), 2, CFM_DIM])?;

        let mut skips: Vec<Variable<B>> = Vec::with_capacity(4);
        for (bi, blk) in self.blocks.iter().enumerate() {
            let sc = film
                .narrow(1, bi, 1)?
                .narrow(2, 0, 1)?
                .reshape([bsz, 1, CFM_DIM])?;
            let sh = film
                .narrow(1, bi, 1)?
                .narrow(2, 1, 1)?
                .reshape([bsz, 1, CFM_DIM])?;
            if bi >= 4 {
                let skip = &skips[7 - bi];
                h = h.add(skip)?.mul_scalar(0.707_106_77)?;
            }
            h = blk.forward(&h, &sc, &sh)?;
            if let Some(ref m3) = mask_3d {
                h = h.mul(m3)?;
            }
            if bi < 4 {
                skips.push(h.clone());
            }
        }

        let out = self.out_proj.forward(&self.out_norm.forward(&h)?)?;
        if let Some(ref m3) = mask_3d {
            Ok(out.mul(m3)?)
        } else {
            Ok(out)
        }
    }

    /// Computes masked OT-CFM velocity MSE loss with Classifier-Free Guidance dropout (`p_uncond`).
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn cfm_loss(
        &self,
        target_mel: &Tensor<B>,
        mel_pred: &Tensor<B>,
        h_mel: &Tensor<B>,
        spk_cond: &Tensor<B>,
        f_mask: &Tensor<B>,
        p_uncond: f32,
        rng: &mut StdRng,
    ) -> Result<Variable<B>> {
        let dev = target_mel.device();
        let dims = target_mel.dims();
        if dims.len() != 3 || dims[2] != self.n_mel {
            return Err(AudioTrainError::InvalidArg(format!(
                "cfm_loss expects target_mel [B, T, {}], got {dims:?}",
                self.n_mel
            )));
        }
        let (bsz, t_len) = (dims[0], dims[1]);

        let x1 = normalize_mel(target_mel)?;
        let mel_c_full = normalize_mel(mel_pred)?;

        let mut t_vals = Vec::with_capacity(bsz);
        for bi in 0..bsz {
            let u: f32 = rng.random_range(0.0_f32..1.0_f32);
            t_vals.push(((bi as f32 + u) / bsz as f32).clamp(1e-4, 1.0 - 1e-4));
        }

        let mut cfg_keep = Vec::with_capacity(bsz);
        for _ in 0..bsz {
            cfg_keep.push(if rng.random_range(0.0_f32..1.0_f32) < p_uncond {
                0.0_f32
            } else {
                1.0_f32
            });
        }
        let keep_3d = Tensor::from_slice_f32(dev, &cfg_keep, [bsz, 1, 1])?;
        let keep_2d = Tensor::from_slice_f32(dev, &cfg_keep, [bsz, 1])?;

        let x0_v = sample_randn_vec(bsz * t_len * self.n_mel, 1.0, rng);
        let x0 = Tensor::from_slice_f32(dev, &x0_v, [bsz, t_len, self.n_mel])?;
        let t_tensor = Tensor::from_slice_f32(dev, &t_vals, [bsz, 1, 1])?;
        let one_minus_s = 1.0 - CFM_SIGMA_MIN;
        let coeff0 = t_tensor.mul_scalar(-one_minus_s)?.add_scalar(1.0)?;
        let x_t = x0.mul(&coeff0)?.add(&x1.mul(&t_tensor)?)?;
        let u_t = x1.sub(&x0.mul_scalar(one_minus_s)?)?;

        let mel_c = Variable::constant(mel_c_full.mul(&keep_3d)?);
        let h_c = Variable::constant(h_mel.mul(&keep_3d)?);
        let spk_c = Variable::constant(spk_cond.mul(&keep_2d)?);
        let fm_v = Variable::constant(f_mask.clone());

        let v_pred = self.forward(
            &Variable::constant(x_t),
            &t_vals,
            &mel_c,
            &h_c,
            &spk_c,
            Some(&fm_v),
        )?;
        let diff_sq = v_pred.sub(&Variable::constant(u_t))?.square()?;
        let m3 = fm_v.clamp(0.0, f32::MAX)?.unsqueeze(-1)?;
        let num = diff_sq.mul(&m3)?.sum_all()?;
        let denom = m3
            .sum_all()?
            .clamp(1.0, f32::MAX)?
            .mul_scalar(self.n_mel as f32)?;
        Ok(num.div(&denom)?)
    }

    /// Generates sharp, on-manifold Log-Mel `[B, T, n_mel]` using `n_steps` sway-scheduled
    /// Euler ODE steps with Classifier-Free Guidance (`cfg_scale`).
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_mel(
        &self,
        mel_pred: &Tensor<B>,
        h_mel: &Tensor<B>,
        spk_cond: &Tensor<B>,
        n_steps: usize,
        cfg_scale: f32,
        temperature: f32,
        seed: u64,
    ) -> Result<Variable<B>> {
        let dev = mel_pred.device();
        let dims = mel_pred.dims();
        if dims.len() != 3 || dims[2] != self.n_mel {
            return Err(AudioTrainError::InvalidArg(format!(
                "sample_mel expects mel_pred [B, T, {}], got {dims:?}",
                self.n_mel
            )));
        }
        let (bsz, t_len) = (dims[0], dims[1]);
        let mut rng = StdRng::seed_from_u64(seed);
        let x0_v = sample_randn_vec(bsz * t_len * self.n_mel, temperature, &mut rng);
        let mut x = Variable::constant(Tensor::from_slice_f32(
            dev,
            &x0_v,
            [bsz, t_len, self.n_mel],
        )?);

        let mel_c = Variable::constant(normalize_mel(mel_pred)?);
        let h_c = Variable::constant(h_mel.clone());
        let spk_c = Variable::constant(spk_cond.clone());
        let z_mel = Variable::constant(mel_pred.zeros_like()?);
        let z_h = Variable::constant(h_mel.zeros_like()?);
        let z_spk = Variable::constant(spk_cond.zeros_like()?);

        // F5-TTS sway schedule (s = -0.5 concentrates steps near t=0 where harmonics form)
        let sway = -0.5_f32;
        let steps = n_steps.max(2);
        let mut ts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let u = i as f32 / steps as f32;
            let tau = (u + sway * ((0.5 * PI * u).cos() - 1.0 + u)).clamp(0.0, 1.0);
            ts.push(tau);
        }

        let use_cfg = (cfg_scale - 1.0).abs() > 1e-3;
        let mel_pair = if use_cfg {
            Some(Variable::cat(&[&mel_c, &z_mel], 0)?)
        } else {
            None
        };
        let h_pair = if use_cfg {
            Some(Variable::cat(&[&h_c, &z_h], 0)?)
        } else {
            None
        };
        let spk_pair = if use_cfg {
            Some(Variable::cat(&[&spk_c, &z_spk], 0)?)
        } else {
            None
        };

        for i in 0..steps {
            let t = ts[i];
            let dt = ts[i + 1] - t;
            if dt <= 1e-6 {
                continue;
            }
            let v = if let (Some(mp), Some(hp), Some(sp)) =
                (mel_pair.as_ref(), h_pair.as_ref(), spk_pair.as_ref())
            {
                let x_pair = Variable::cat(&[&x, &x], 0)?;
                let t_pair = vec![t; 2 * bsz];
                let vp = self.forward(&x_pair, &t_pair, mp, hp, sp, None)?;
                let v_cond = vp.narrow(0, 0, bsz)?;
                let v_uncond = vp.narrow(0, bsz, bsz)?;
                v_uncond.add(&v_cond.sub(&v_uncond)?.mul_scalar(cfg_scale)?)?
            } else {
                let t_vec = vec![t; bsz];
                self.forward(&x, &t_vec, &mel_c, &h_c, &spk_c, None)?
            };
            x = x.add(&v.mul_scalar(dt)?)?;
        }

        denormalize_mel_var(&x)
    }
}

impl<B: PrimBackend> Module<B> for CfmMelNet<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_proj
            .named_parameters(&join_prefix(prefix, "in_proj"), out);
        self.in_norm
            .named_parameters(&join_prefix(prefix, "in_norm"), out);
        self.time_mlp_0
            .named_parameters(&join_prefix(prefix, "time_mlp_0"), out);
        self.time_mlp_2
            .named_parameters(&join_prefix(prefix, "time_mlp_2"), out);
        self.spk_proj
            .named_parameters(&join_prefix(prefix, "spk_proj"), out);
        self.film_0
            .named_parameters(&join_prefix(prefix, "film_0"), out);
        self.film_2
            .named_parameters(&join_prefix(prefix, "film_2"), out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("blocks.{i}")), out);
        }
        self.out_norm
            .named_parameters(&join_prefix(prefix, "out_norm"), out);
        self.out_proj
            .named_parameters(&join_prefix(prefix, "out_proj"), out);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_autograd::no_grad;
    use tensa_core::DType;
    use tensa_cpu::CpuContext;
    use tensa_tensor::Device;

    use super::*;

    #[test]
    fn test_should_compute_cfm_loss_gradients_and_sample() {
        let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
        let net = CfmMelNet::with_mel_dim(&dev, 16, 32, 16).unwrap();
        let target = Tensor::randn_scaled(&dev, [2, 6, 16], -5.0, 1.0).unwrap();
        let pred = Tensor::randn_scaled(&dev, [2, 6, 16], -5.0, 1.0).unwrap();
        let h_mel = Tensor::randn_scaled(&dev, [2, 6, 32], 0.0, 0.5).unwrap();
        let spk = Tensor::randn_scaled(&dev, [2, 16], 0.0, 0.5).unwrap();
        let mask = Tensor::ones(&dev, [2, 6], DType::F32).unwrap();
        let mut rng = StdRng::seed_from_u64(7);

        let loss = net
            .cfm_loss(&target, &pred, &h_mel, &spk, &mask, 0.1, &mut rng)
            .unwrap();
        let loss_val = loss.data().to_vec_f32().unwrap()[0];
        assert!(loss_val.is_finite() && loss_val > 0.0);
        loss.backward().unwrap();

        let params = net.parameters();
        assert_eq!(params.len(), 82);
        let mut with_grad = 0usize;
        for p in &params {
            if let Some(g) = p.var().grad() {
                let gv = g.to_vec_f32().unwrap();
                assert!(gv.iter().all(|v| v.is_finite()));
                with_grad += 1;
            }
        }
        assert_eq!(with_grad, params.len());

        let sampled = no_grad(|| {
            let p1 = pred.narrow(0, 0, 1).unwrap().contiguous().unwrap();
            let h1 = h_mel.narrow(0, 0, 1).unwrap().contiguous().unwrap();
            let s1 = spk.narrow(0, 0, 1).unwrap().contiguous().unwrap();
            net.sample_mel(&p1, &h1, &s1, 4, 1.4, 0.25, 42)
        })
        .unwrap();
        assert_eq!(sampled.dims(), &[1, 6, 16]);
        let sv = sampled.data().to_vec_f32().unwrap();
        assert!(sv.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_should_update_ema_and_validate_args() {
        let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
        let p = Parameter::new(Tensor::from_slice_f32(&dev, &[2.0, 4.0], [2]).unwrap());
        let mut ema = vec![Tensor::from_slice_f32(&dev, &[0.0, 0.0], [2]).unwrap()];
        ema_update(&mut ema, std::slice::from_ref(&p), 0.75).unwrap();
        let v = ema[0].to_vec_f32().unwrap();
        assert!((v[0] - 0.5).abs() < 1e-6);
        assert!((v[1] - 1.0).abs() < 1e-6);

        assert!(matches!(
            ema_update(&mut ema, &[p], 1.5),
            Err(AudioTrainError::InvalidArg(_))
        ));
    }
}

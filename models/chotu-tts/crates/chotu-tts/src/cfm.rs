//! Pure-Rust GPU Optimal-Transport Conditional Flow Matching (OT-CFM) Mel Decoder (`CfmMelNet`)
//! on `tensa` (Metal & CUDA).
//!
//! Takes deterministic coarse Mel (`mel_pred`) + bidirectional Transformer hidden features
//! (`h_mel`) + speaker conditioning (`dec_spk`) and integrates a 1D ConvNeXt-UNet velocity field
//! with Classifier-Free Guidance (CFG) from Gaussian noise onto the crisp, on-manifold 100-bin
//! `Vocos-mel-24khz` Log-Mel distribution.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, f32::consts::PI};

use rand::{Rng, SeedableRng, rngs::StdRng};
use tensa_autograd::Variable;
use tensa_nn::{LayerNorm, Linear, Module, Parameter, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::Result,
    vocoder::CausalConvNeXtBlockFilm,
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

/// 1D ConvNeXt-UNet Velocity Field for Optimal-Transport Conditional Flow Matching (`~15.5M` params).
#[derive(Debug, Clone)]
pub struct CfmMelNet<B: PrimBackend> {
    /// Input projection (`n_mel + n_mel + h_dim -> 512`).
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
    pub blocks: Vec<CausalConvNeXtBlockFilm<B>>,
    /// Output LayerNorm.
    pub out_norm: LayerNorm<B>,
    /// Velocity output head (`512 -> 100`).
    pub out_proj: Linear<B>,
    /// Hidden conditioning dimension (`dec_dim`, e.g. 384).
    pub h_dim: usize,
    /// Speaker conditioning dimension (`dec_spk_dim`, e.g. 256).
    pub spk_dim: usize,
}

impl<B: PrimBackend> CfmMelNet<B> {
    /// Constructs a new [`CfmMelNet`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, h_dim: usize, spk_dim: usize) -> Result<Self> {
        let mut blocks = Vec::with_capacity(CFM_DILATIONS.len());
        for &d in &CFM_DILATIONS {
            blocks.push(CausalConvNeXtBlockFilm::new(
                dev, CFM_DIM, CFM_MID, 7, d, true,
            )?);
        }
        Ok(Self {
            in_proj: Linear::new(dev, 2 * VOCOS_NMELS + h_dim, CFM_DIM, true)?,
            in_norm: LayerNorm::new(dev, CFM_DIM, 1e-5)?,
            time_mlp_0: Linear::new(dev, TIME_DIM, COND_DIM, true)?,
            time_mlp_2: Linear::new(dev, COND_DIM, COND_DIM, true)?,
            spk_proj: Linear::new(dev, spk_dim, COND_DIM, true)?,
            film_0: Linear::new(dev, COND_DIM, COND_DIM, true)?,
            film_2: Linear::new(dev, COND_DIM, CFM_DILATIONS.len() * 2 * CFM_DIM, true)?,
            blocks,
            out_norm: LayerNorm::new(dev, CFM_DIM, 1e-5)?,
            out_proj: Linear::new(dev, CFM_DIM, VOCOS_NMELS, true)?,
            h_dim,
            spk_dim,
        })
    }

    /// Predicts velocity `v_theta(x_t, t, mel_cond, h_mel, dec_spk)` of shape `[B, T, 100]`.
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
        dec_spk: &Variable<B>,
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
        let t_h = self.time_mlp_2.forward(&self.time_mlp_0.forward(&t_emb)?.silu()?)?;
        let cond = t_h.add(&self.spk_proj.forward(dec_spk)?)?;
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

    /// Computes masked OT-CFM velocity MSE loss with 10% Classifier-Free Guidance dropout.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn cfm_loss(
        &self,
        target_mel: &Tensor<B>,
        mel_pred: &Tensor<B>,
        h_mel: &Tensor<B>,
        dec_spk: &Tensor<B>,
        f_mask: &Tensor<B>,
        p_uncond: f32,
        rng: &mut StdRng,
    ) -> Result<Variable<B>> {
        let dev = target_mel.device();
        let dims = target_mel.dims();
        let (bsz, t_len) = (dims[0], dims[1]);

        let x1 = normalize_mel(target_mel)?;
        let mel_c_full = normalize_mel(mel_pred)?;

        // Stratified uniform timesteps t in [0, 1) across batch for low gradient variance
        let mut t_vals = Vec::with_capacity(bsz);
        for bi in 0..bsz {
            let u: f32 = rng.random_range(0.0_f32..1.0_f32);
            t_vals.push(((bi as f32 + u) / bsz as f32).clamp(1e-4, 1.0 - 1e-4));
        }

        // Per-sample CFG dropout mask (1.0 = conditional, 0.0 = unconditional)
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

        let x0_v = sample_randn_vec(bsz * t_len * VOCOS_NMELS, 1.0, rng);
        let x0 = Tensor::from_slice_f32(dev, &x0_v, [bsz, t_len, VOCOS_NMELS])?;
        let t_tensor = Tensor::from_slice_f32(dev, &t_vals, [bsz, 1, 1])?;
        let one_minus_s = 1.0 - CFM_SIGMA_MIN;
        // x_t = (1 - (1 - sigma_min) * t) * x_0 + t * x_1
        let coeff0 = t_tensor.mul_scalar(-one_minus_s)?.add_scalar(1.0)?;
        let x_t = x0.mul(&coeff0)?.add(&x1.mul(&t_tensor)?)?;
        // u_t = x_1 - (1 - sigma_min) * x_0
        let u_t = x1.sub(&x0.mul_scalar(one_minus_s)?)?;

        let mel_c = Variable::constant(mel_c_full.mul(&keep_3d)?);
        let h_c = Variable::constant(h_mel.mul(&keep_3d)?);
        let spk_c = Variable::constant(dec_spk.mul(&keep_2d)?);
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
            .mul_scalar(VOCOS_NMELS as f32)?;
        Ok(num.div(&denom)?)
    }

    /// Generates crisp, on-manifold 100-bin `Vocos-mel-24khz` Log-Mel `[1, T, 100]` using
    /// `n_steps` sway-scheduled Euler ODE steps with Classifier-Free Guidance (`cfg_scale`).
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_mel(
        &self,
        mel_pred: &Tensor<B>,
        h_mel: &Tensor<B>,
        dec_spk: &Tensor<B>,
        n_steps: usize,
        cfg_scale: f32,
        temperature: f32,
        seed: u64,
    ) -> Result<Variable<B>> {
        let dev = mel_pred.device();
        let dims = mel_pred.dims();
        let (bsz, t_len) = (dims[0], dims[1]);
        let mut rng = StdRng::seed_from_u64(seed);
        let x0_v = sample_randn_vec(bsz * t_len * VOCOS_NMELS, temperature, &mut rng);
        let mut x = Variable::constant(Tensor::from_slice_f32(
            dev,
            &x0_v,
            [bsz, t_len, VOCOS_NMELS],
        )?);

        let mel_c = Variable::constant(normalize_mel(mel_pred)?);
        let h_c = Variable::constant(h_mel.clone());
        let spk_c = Variable::constant(dec_spk.clone());
        let z_mel = Variable::constant(mel_pred.zeros_like()?);
        let z_h = Variable::constant(h_mel.zeros_like()?);
        let z_spk = Variable::constant(dec_spk.zeros_like()?);

        // F5-TTS sway time schedule (s = -0.5 concentrates steps near t=0 where harmonics form)
        let sway = -0.5_f32;
        let steps = n_steps.max(2);
        let mut ts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let u = i as f32 / steps as f32;
            let tau = (u + sway * ((0.5 * PI * u).cos() - 1.0 + u)).clamp(0.0, 1.0);
            ts.push(tau);
        }

        // Batch [cond, uncond] into a single GPU forward pass when cfg_scale != 1.0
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

//! End-to-end jointly trainable `KokoroCfmModel` combining a bidirectional `PriorNet`
//! (multi-domain speaker embedding + 4 symmetric `ConvNeXtBlockFilm` blocks) with
//! `tensa-audio-train::CfmMelNet` (OT-CFM velocity field + CFG + sway Euler ODE).
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use std::{collections::BTreeMap, f32::consts::PI};

use rand::{Rng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use tensa_audio_train::{
    AudioTrainError, CFM_SIGMA_MIN, CfmMelNet, ConvNeXtBlockFilm, MEL_NORM_MEAN, MEL_NORM_STD,
    Result, VOCOS_NMELS,
};
use tensa_autograd::Variable;
use tensa_nn::{Embedding, LayerNorm, Linear, Module, Parameter, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::kokoro_frontend::KOKORO_HIDDEN_D;

/// Positional feature count per frame (`frac, frac^2, pos_start, pos_end, log_dur, stream_pos`).
pub const N_POS_FEAT: usize = 6;
/// Explicit prosody feature count per frame (`lf0_n, 4*sin/cos, voi, energy_n, delta_lf0`).
pub const N_PROSODY_FEAT: usize = 12;
/// Total per-frame input conditioning dimension (`d_en(512) + t_en(512) + pos(6) + prosody(12)`).
pub const IN_FEAT_DIM: usize = 2 * KOKORO_HIDDEN_D + N_POS_FEAT + N_PROSODY_FEAT;
/// Prior network hidden dimension fed as `h_mel` into [`CfmMelNet`].
pub const PRIOR_DIM: usize = 384;
/// Multi-domain speaker conditioning dimension.
pub const SPK_DIM: usize = 256;

const PRIOR_MID: usize = 1024;
const PRIOR_DILATIONS: [usize; 4] = [1, 2, 4, 1];

/// Serializable architecture configuration for [`KokoroCfmModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KokoroCfmConfig {
    /// Number of isolated speaker/domain buckets (`0=target studio/clean, 1=distill, 2=aux_en`).
    pub num_domains: usize,
    /// Mel channel count (100 for `Vocos24k`).
    pub n_mel: usize,
    /// Prior hidden dimension.
    pub prior_dim: usize,
    /// Speaker conditioning dimension.
    pub spk_dim: usize,
}

impl Default for KokoroCfmConfig {
    fn default() -> Self {
        Self {
            num_domains: 4,
            n_mel: VOCOS_NMELS,
            prior_dim: PRIOR_DIM,
            spk_dim: SPK_DIM,
        }
    }
}

/// Jointly trainable `PriorNet + CfmMelNet` acoustic synthesizer.
#[derive(Debug, Clone)]
pub struct KokoroCfmModel<B: PrimBackend> {
    /// Model configuration.
    pub cfg: KokoroCfmConfig,
    /// Multi-domain speaker embedding table `[num_domains, spk_dim]`.
    pub spk_emb: Embedding<B>,
    /// Input projection (`IN_FEAT_DIM -> prior_dim`).
    pub in_proj: Linear<B>,
    /// Input LayerNorm.
    pub in_norm: LayerNorm<B>,
    /// Prior FiLM MLP layer 0 (`spk_dim -> spk_dim`).
    pub prior_film_0: Linear<B>,
    /// Prior FiLM MLP layer 2 (`spk_dim -> 4 * 2 * prior_dim`).
    pub prior_film_2: Linear<B>,
    /// 4 bidirectional symmetric ConvNeXt-FiLM blocks.
    pub prior_blocks: Vec<ConvNeXtBlockFilm<B>>,
    /// Prior output LayerNorm.
    pub prior_out_norm: LayerNorm<B>,
    /// Coarse Mel prediction head (`prior_dim -> n_mel`).
    pub mel_head: Linear<B>,
    /// Reusable OT-CFM velocity field from `tensa-audio-train`.
    pub cfm: CfmMelNet<B>,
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

fn masked_l1<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let m = mask.clamp(0.0, f32::MAX)?.unsqueeze(-1)?;
    let num = pred.sub(target)?.abs()?.mul(&m)?.sum_all()?;
    let denom = m
        .sum_all()?
        .clamp(1.0, f32::MAX)?
        .mul_scalar(pred.dims()[2] as f32)?;
    Ok(num.div(&denom)?)
}

fn mel_l1_delta_loss<B: PrimBackend>(
    pred: &Variable<B>,
    target: &Variable<B>,
    mask: &Variable<B>,
) -> Result<Variable<B>> {
    let l1 = masked_l1(pred, target, mask)?;
    let t = pred.dims()[1];
    if t <= 1 {
        return Ok(l1);
    }
    let p_diff = pred.narrow(1, 1, t - 1)?.sub(&pred.narrow(1, 0, t - 1)?)?;
    let g_diff = target
        .narrow(1, 1, t - 1)?
        .sub(&target.narrow(1, 0, t - 1)?)?;
    let dm = mask
        .clamp(0.0, f32::MAX)?
        .narrow(1, 1, t - 1)?
        .mul(&mask.clamp(0.0, f32::MAX)?.narrow(1, 0, t - 1)?)?;
    let l_delta = masked_l1(&p_diff, &g_diff, &dm)?;
    Ok(l1.add(&l_delta.mul_scalar(0.5)?)?)
}

impl<B: PrimBackend> KokoroCfmModel<B> {
    /// Creates a new [`KokoroCfmModel`] on `dev`.
    ///
    /// # Errors
    /// Propagates allocation or validation errors.
    pub fn new(dev: &Device<B>, cfg: KokoroCfmConfig) -> Result<Self> {
        if cfg.num_domains == 0 || cfg.n_mel == 0 || cfg.prior_dim == 0 || cfg.spk_dim == 0 {
            return Err(AudioTrainError::InvalidArg(format!(
                "invalid KokoroCfmConfig: {cfg:?}"
            )));
        }
        let mut prior_blocks = Vec::with_capacity(PRIOR_DILATIONS.len());
        for &d in &PRIOR_DILATIONS {
            prior_blocks.push(ConvNeXtBlockFilm::new(
                dev,
                cfg.prior_dim,
                PRIOR_MID,
                7,
                d,
                true,
            )?);
        }
        let cfm = CfmMelNet::with_mel_dim(dev, cfg.n_mel, cfg.prior_dim, cfg.spk_dim)?;
        Ok(Self {
            spk_emb: Embedding::new(dev, cfg.num_domains, cfg.spk_dim)?,
            in_proj: Linear::new(dev, IN_FEAT_DIM, cfg.prior_dim, true)?,
            in_norm: LayerNorm::new(dev, cfg.prior_dim, 1e-5)?,
            prior_film_0: Linear::new(dev, cfg.spk_dim, cfg.spk_dim, true)?,
            prior_film_2: Linear::new(
                dev,
                cfg.spk_dim,
                PRIOR_DILATIONS.len() * 2 * cfg.prior_dim,
                true,
            )?,
            prior_blocks,
            prior_out_norm: LayerNorm::new(dev, cfg.prior_dim, 1e-5)?,
            mel_head: Linear::new(dev, cfg.prior_dim, cfg.n_mel, true)?,
            cfm,
            cfg,
        })
    }

    /// Runs the bidirectional `PriorNet`, returning `(mel_coarse [B, T, n_mel], h_mel [B, T,
    /// prior_dim], spk_cond [B, spk_dim])`.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn forward_prior(
        &self,
        feat: &Variable<B>,
        domain_ids: &Tensor<B>,
        f_mask: Option<&Variable<B>>,
    ) -> Result<(Variable<B>, Variable<B>, Variable<B>)> {
        let bsz = feat.dims()[0];
        let spk = self.spk_emb.forward(domain_ids)?; // [B, spk_dim]
        let mut h = self.in_norm.forward(&self.in_proj.forward(feat)?)?;
        let mask_3d = match f_mask {
            Some(m) => Some(m.unsqueeze(-1)?),
            None => None,
        };
        if let Some(ref m3) = mask_3d {
            h = h.mul(m3)?;
        }

        let film = self
            .prior_film_2
            .forward(&self.prior_film_0.forward(&spk)?.silu()?)?
            .reshape([bsz, self.prior_blocks.len(), 2, self.cfg.prior_dim])?;

        for (bi, blk) in self.prior_blocks.iter().enumerate() {
            let sc =
                film.narrow(1, bi, 1)?
                    .narrow(2, 0, 1)?
                    .reshape([bsz, 1, self.cfg.prior_dim])?;
            let sh =
                film.narrow(1, bi, 1)?
                    .narrow(2, 1, 1)?
                    .reshape([bsz, 1, self.cfg.prior_dim])?;
            h = blk.forward(&h, &sc, &sh)?;
            if let Some(ref m3) = mask_3d {
                h = h.mul(m3)?;
            }
        }

        let h_mel = self.prior_out_norm.forward(&h)?;
        let mel_coarse = self.mel_head.forward(&h_mel)?;
        let (mel_out, h_out) = if let Some(ref m3) = mask_3d {
            (mel_coarse.mul(m3)?, h_mel.mul(m3)?)
        } else {
            (mel_coarse, h_mel)
        };
        Ok((mel_out, h_out, spk))
    }

    /// Computes end-to-end joint `OT-CFM + 0.5 * Prior Mel L1+delta` loss with gradients flowing
    /// continuously through `CfmMelNet`, `PriorNet`, and `spk_emb`.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn joint_loss(
        &self,
        feat: &Tensor<B>,
        domain_ids: &Tensor<B>,
        target_mel: &Tensor<B>,
        f_mask: &Tensor<B>,
        p_uncond: f32,
        w_prior: f32,
        rng: &mut StdRng,
    ) -> Result<(Variable<B>, f32, f32)> {
        let dev = target_mel.device();
        let dims = target_mel.dims();
        let (bsz, t_len) = (dims[0], dims[1]);

        let feat_v = Variable::constant(feat.clone());
        let fm_v = Variable::constant(f_mask.clone());
        let (mel_coarse, h_mel, spk) = self.forward_prior(&feat_v, domain_ids, Some(&fm_v))?;

        let target_v = Variable::constant(target_mel.clone());
        let l_prior = mel_l1_delta_loss(&mel_coarse, &target_v, &fm_v)?;

        // Normalize target and coarse Mel into unit Gaussian range for OT-CFM
        let x1 = target_mel
            .add_scalar(-MEL_NORM_MEAN)?
            .mul_scalar(1.0 / MEL_NORM_STD)?;
        let mel_c_norm = mel_coarse
            .add_scalar(-MEL_NORM_MEAN)?
            .mul_scalar(1.0 / MEL_NORM_STD)?;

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
        let keep_3d = Variable::constant(Tensor::from_slice_f32(dev, &cfg_keep, [bsz, 1, 1])?);
        let keep_2d = Variable::constant(Tensor::from_slice_f32(dev, &cfg_keep, [bsz, 1])?);

        let x0_v = sample_randn_vec(bsz * t_len * self.cfg.n_mel, 1.0, rng);
        let x0 = Tensor::from_slice_f32(dev, &x0_v, [bsz, t_len, self.cfg.n_mel])?;
        let t_tensor = Tensor::from_slice_f32(dev, &t_vals, [bsz, 1, 1])?;
        let one_minus_s = 1.0 - CFM_SIGMA_MIN;
        let coeff0 = t_tensor.mul_scalar(-one_minus_s)?.add_scalar(1.0)?;
        let x_t = x0.mul(&coeff0)?.add(&x1.mul(&t_tensor)?)?;
        let u_t = x1.sub(&x0.mul_scalar(one_minus_s)?)?;

        let mel_c = mel_c_norm.mul(&keep_3d)?;
        let h_c = h_mel.mul(&keep_3d)?;
        let spk_c = spk.mul(&keep_2d)?;

        let v_pred = self.cfm.forward(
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
            .mul_scalar(self.cfg.n_mel as f32)?;
        let l_cfm = num.div(&denom)?;

        let total = if w_prior > 0.0 {
            l_cfm.add(&l_prior.mul_scalar(w_prior)?)?
        } else {
            l_cfm.clone()
        };
        let cfm_val = l_cfm.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
        let prior_val = l_prior.data().to_vec_f32()?.first().copied().unwrap_or(0.0);
        Ok((total, cfm_val, prior_val))
    }

    /// Runs full inference (`PriorNet` -> `CfmMelNet::sample_mel`) returning `[1, T, n_mel]`.
    ///
    /// # Errors
    /// Propagates tensor/autograd execution errors.
    pub fn sample_mel(
        &self,
        feat: &Tensor<B>,
        domain_id: u32,
        n_steps: usize,
        cfg_scale: f32,
        temperature: f32,
        seed: u64,
    ) -> Result<Variable<B>> {
        let dev = feat.device();
        let dom = Tensor::from_slice_i32(dev, &[domain_id as i32], [1])?;
        let (mel_coarse, h_mel, spk) =
            self.forward_prior(&Variable::constant(feat.clone()), &dom, None)?;
        self.cfm.sample_mel(
            mel_coarse.data(),
            h_mel.data(),
            spk.data(),
            n_steps,
            cfg_scale,
            temperature,
            seed,
        )
    }
}

impl<B: PrimBackend> Module<B> for KokoroCfmModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.spk_emb
            .named_parameters(&join_prefix(prefix, "spk_emb"), out);
        self.in_proj
            .named_parameters(&join_prefix(prefix, "in_proj"), out);
        self.in_norm
            .named_parameters(&join_prefix(prefix, "in_norm"), out);
        self.prior_film_0
            .named_parameters(&join_prefix(prefix, "prior_film_0"), out);
        self.prior_film_2
            .named_parameters(&join_prefix(prefix, "prior_film_2"), out);
        for (i, blk) in self.prior_blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("prior_blocks.{i}")), out);
        }
        self.prior_out_norm
            .named_parameters(&join_prefix(prefix, "prior_out_norm"), out);
        self.mel_head
            .named_parameters(&join_prefix(prefix, "mel_head"), out);
        self.cfm.named_parameters(&join_prefix(prefix, "cfm"), out);
    }
}

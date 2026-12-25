//! Pure-Rust GPU `AcousticCFM` full-context acoustic model with explicit F0/VUV variance adaptor
//! and 6-block `AdaConvNeXt` Conditional Flow Matching (Rectified Flow) decoder (~6.08M params).
//!
//! 100% architecturally and numerically isomorphic to `train_tierc_v2.py::AcousticCFM`:
//! - 4L Pre-RMSNorm + RoPE + SwiGLU BiTransformer encoder + 2L Conv1d(k=3) duration predictor
//! - 2L BiTransformer variance adaptor predicting `(log_f0_norm, vuv_logit, mu_mel)`
//! - 6-block `AdaConvNeXt` CFM velocity network `v_theta(x_t, t, mu_mel, cond)` (6–8 Euler steps)
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::expect_used)]

use std::f32::consts::PI;

use rand::{Rng, SeedableRng, rngs::StdRng};
use safetensors::SafeTensors;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{Conv1dDwParams, Im2Col1dParams, LengthRegParams, SharedAudioOps};

use crate::{
    acoustic::{
        AcousticConfig, AcousticMini, BiTransformerBlock, TfStackPool, build_length_reg_tables,
    },
    error::Result,
    param::{GpuParam, read_f32_tensor},
};

/// Mean of log(F0) normalization (`ln(125.0)`).
pub const F0_LOG_MEAN: f32 = 4.828_314;
/// Std of log(F0) normalization (`0.40`).
pub const F0_LOG_STD: f32 = 0.40;

/// Interpolates raw F0 in Hz continuously across unvoiced frames -> `(log_f0_norm, vuv)`.
#[must_use]
pub fn interpolate_f0_host(f0: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let t = f0.len();
    let vuv: Vec<f32> = f0
        .iter()
        .map(|&v| if v >= 50.0 { 1.0 } else { 0.0 })
        .collect();
    let voiced_idx: Vec<usize> = vuv
        .iter()
        .enumerate()
        .filter_map(|(i, &u)| (u > 0.5).then_some(i))
        .collect();
    if voiced_idx.is_empty() {
        return (vec![0.0; t], vuv);
    }
    let mut log_f0 = vec![0.0f32; t];
    let mut vi = 0usize;
    for (i, out) in log_f0.iter_mut().enumerate() {
        while vi + 1 < voiced_idx.len() && voiced_idx[vi + 1] <= i {
            vi += 1;
        }
        let hz = if i <= voiced_idx[0] {
            f0[voiced_idx[0]]
        } else if vi + 1 >= voiced_idx.len() {
            f0[voiced_idx[vi]]
        } else {
            let i0 = voiced_idx[vi];
            let i1 = voiced_idx[vi + 1];
            let frac = (i - i0) as f32 / (i1 - i0) as f32;
            f0[i0] * (1.0 - frac) + f0[i1] * frac
        };
        *out = (hz.clamp(50.0, 450.0).ln() - F0_LOG_MEAN) / F0_LOG_STD;
    }
    (log_f0, vuv)
}

/// Converts normalized `(log_f0_norm, vuv_prob)` back to Hz (`0.0` when `vuv_prob < thresh`).
#[must_use]
pub fn denorm_f0_host(log_f0: &[f32], vuv_prob: &[f32], thresh: f32) -> Vec<f32> {
    let lo = 50.0f32.ln();
    let hi = 450.0f32.ln();
    log_f0
        .iter()
        .zip(vuv_prob.iter())
        .map(|(&lf, &vp)| {
            if vp >= thresh {
                (lf * F0_LOG_STD + F0_LOG_MEAN).clamp(lo, hi).exp()
            } else {
                0.0
            }
        })
        .collect()
}

/// Configuration for [`AcousticCfm`].
#[derive(Debug, Clone, Copy)]
pub struct AcousticCfmConfig {
    /// Base Transformer config (`vocab=179, d=192, heads=4, ffn=512, n_enc=4, n_dec=2` for var).
    pub base: AcousticConfig,
    /// CFM ConvNeXt hidden width (`256`).
    pub cfm_dim: usize,
    /// Number of `AdaConvNeXt` blocks (`6`).
    pub cfm_blocks: usize,
}

impl Default for AcousticCfmConfig {
    fn default() -> Self {
        Self {
            base: AcousticConfig {
                n_dec: 2,
                ..AcousticConfig::default()
            },
            cfm_dim: 256,
            cfm_blocks: 6,
        }
    }
}

/// One time-conditioned `AdaConvNeXt` block (`dw k=7 -> LayerNorm -> AdaMod -> pw1 GELU -> pw2 ->
/// AdaGateRes`).
#[derive(Debug)]
pub struct AdaConvNeXtBlock<B: Backend> {
    /// Depthwise Conv1d weight `[dim, 7]`.
    pub dw_w: GpuParam<B>,
    /// Depthwise Conv1d bias `[dim]`.
    pub dw_b: GpuParam<B>,
    /// LayerNorm weight `[dim]`.
    pub norm_w: GpuParam<B>,
    /// LayerNorm bias `[dim]`.
    pub norm_b: GpuParam<B>,
    /// AdaLN projection `[3*dim, dim]`.
    pub ada_w: GpuParam<B>,
    /// AdaLN bias `[3*dim]`.
    pub ada_b: GpuParam<B>,
    /// Pointwise expand `[inter, dim]`.
    pub pw1_w: GpuParam<B>,
    /// Pointwise expand bias `[inter]`.
    pub pw1_b: GpuParam<B>,
    /// Pointwise project `[dim, inter]`.
    pub pw2_w: GpuParam<B>,
    /// Pointwise project bias `[dim]`.
    pub pw2_b: GpuParam<B>,
}

/// Per-step loss breakdown returned by [`AcousticCfm::train_step`].
#[derive(Debug, Clone, Copy)]
pub struct AcousticCfmLosses {
    /// Masked coarse Mel prior L1.
    pub mu: f32,
    /// Masked CFM velocity L1.
    pub cfm: f32,
    /// Voiced log-F0 L1.
    pub f0: f32,
    /// Masked V/UV BCE.
    pub vuv: f32,
    /// Smooth-L1 log-duration loss.
    pub dur: f32,
}

fn rand_u(rng: &mut StdRng, len: usize, bound: f32) -> Vec<f32> {
    (0..len).map(|_| rng.random_range(-bound..bound)).collect()
}

fn make_tf_block<B: Backend>(
    dev: &B,
    prefix: &str,
    i: usize,
    d: usize,
    ffn: usize,
    rng: &mut StdRng,
) -> Result<BiTransformerBlock<B>> {
    let k_d = (1.0 / d as f32).sqrt();
    let k_f = (1.0 / ffn as f32).sqrt();
    Ok(BiTransformerBlock {
        norm1_w: GpuParam::new(
            dev,
            format!("{prefix}.{i}.norm1.weight"),
            vec![d],
            &vec![1.0; d],
            false,
        )?,
        qkv_w: GpuParam::new(
            dev,
            format!("{prefix}.{i}.qkv.weight"),
            vec![3 * d, d],
            &rand_u(rng, 3 * d * d, k_d),
            true,
        )?,
        proj_w: GpuParam::new(
            dev,
            format!("{prefix}.{i}.proj.weight"),
            vec![d, d],
            &rand_u(rng, d * d, k_d),
            true,
        )?,
        norm2_w: GpuParam::new(
            dev,
            format!("{prefix}.{i}.norm2.weight"),
            vec![d],
            &vec![1.0; d],
            false,
        )?,
        w_gate: GpuParam::new(
            dev,
            format!("{prefix}.{i}.w_gate.weight"),
            vec![ffn, d],
            &rand_u(rng, ffn * d, k_d),
            true,
        )?,
        w_up: GpuParam::new(
            dev,
            format!("{prefix}.{i}.w_up.weight"),
            vec![ffn, d],
            &rand_u(rng, ffn * d, k_d),
            true,
        )?,
        w_down: GpuParam::new(
            dev,
            format!("{prefix}.{i}.w_down.weight"),
            vec![d, ffn],
            &rand_u(rng, d * ffn, k_f),
            true,
        )?,
    })
}

fn sin_time_embed_host(t_vals: &[f32]) -> Vec<f32> {
    let mut freqs = [0.0f32; 32];
    for (i, f) in freqs.iter_mut().enumerate() {
        *f = ((i as f32) * (-(10000.0f32.ln()) / 31.0)).exp();
    }
    let mut out = Vec::with_capacity(t_vals.len() * 64);
    for &tv in t_vals {
        for &fr in &freqs {
            out.push((tv * fr * 2.0 * PI).sin());
        }
        for &fr in &freqs {
            out.push((tv * fr * 2.0 * PI).cos());
        }
    }
    out
}

/// Full-context `AcousticCFM` model on GPU (~6.08M params).
pub struct AcousticCfm<B: Backend> {
    /// Architecture configuration.
    pub cfg: AcousticCfmConfig,
    /// Phoneme embedding `[vocab, d]`.
    pub emb: GpuParam<B>,
    /// Domain embedding `[2, d]`.
    pub domain_emb: GpuParam<B>,
    /// Encoder Transformer blocks.
    pub enc: Vec<BiTransformerBlock<B>>,
    /// Encoder final RMSNorm.
    pub enc_norm_w: GpuParam<B>,
    /// Duration Conv1d layer 1 weight `[d, d*3]`.
    pub dur_c1_w: GpuParam<B>,
    /// Duration Conv1d layer 1 bias `[d]`.
    pub dur_c1_b: GpuParam<B>,
    /// Duration RMSNorm 1 weight `[d]`.
    pub dur_n1_w: GpuParam<B>,
    /// Duration Conv1d layer 2 weight `[d, d*3]`.
    pub dur_c2_w: GpuParam<B>,
    /// Duration Conv1d layer 2 bias `[d]`.
    pub dur_c2_b: GpuParam<B>,
    /// Duration RMSNorm 2 weight `[d]`.
    pub dur_n2_w: GpuParam<B>,
    /// Duration readout weight `[1, d]`.
    pub dur_out_w: GpuParam<B>,
    /// Duration readout bias `[1]`.
    pub dur_out_b: GpuParam<B>,
    /// Position feature projection `[d, 4]`.
    pub pos_proj_w: GpuParam<B>,
    /// Position feature bias `[d]`.
    pub pos_proj_b: GpuParam<B>,
    /// 2L Variance Adaptor Transformer blocks.
    pub var_blocks: Vec<BiTransformerBlock<B>>,
    /// Variance final RMSNorm.
    pub var_norm_w: GpuParam<B>,
    /// F0 + VUV head `[2, d]`.
    pub f0_head_w: GpuParam<B>,
    /// F0 + VUV head bias `[2]`.
    pub f0_head_b: GpuParam<B>,
    /// Coarse Mel prior head `[80, d]`.
    pub mu_head_w: GpuParam<B>,
    /// Coarse Mel prior bias `[80]`.
    pub mu_head_b: GpuParam<B>,
    /// F0/VUV conditioning embed `[d, 2]`.
    pub f0_embed_w: GpuParam<B>,
    /// F0/VUV conditioning bias `[d]`.
    pub f0_embed_b: GpuParam<B>,
    /// CFM input Conv1d `[cfm_dim, (2*80 + d)*3]`.
    pub cfm_in_w: GpuParam<B>,
    /// CFM input Conv1d bias `[cfm_dim]`.
    pub cfm_in_b: GpuParam<B>,
    /// Time MLP layer 0 weight `[cfm_dim, 64]`.
    pub t_mlp0_w: GpuParam<B>,
    /// Time MLP layer 0 bias `[cfm_dim]`.
    pub t_mlp0_b: GpuParam<B>,
    /// Time MLP layer 2 weight `[cfm_dim, cfm_dim]`.
    pub t_mlp2_w: GpuParam<B>,
    /// Time MLP layer 2 bias `[cfm_dim]`.
    pub t_mlp2_b: GpuParam<B>,
    /// 6x `AdaConvNeXt` blocks.
    pub cfm_blocks: Vec<AdaConvNeXtBlock<B>>,
    /// CFM final LayerNorm weight `[cfm_dim]`.
    pub cfm_norm_w: GpuParam<B>,
    /// CFM final LayerNorm bias `[cfm_dim]`.
    pub cfm_norm_b: GpuParam<B>,
    /// CFM velocity readout weight `[80, cfm_dim]`.
    pub cfm_out_w: GpuParam<B>,
    /// CFM velocity readout bias `[80]`.
    pub cfm_out_b: GpuParam<B>,
    dummy_bias: B::Buffer,
    enc_pool: Option<TfStackPool<B>>,
    var_pool: Option<TfStackPool<B>>,
}

impl<B: Backend> std::fmt::Debug for AcousticCfm<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcousticCfm")
            .field("cfg", &self.cfg)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> AcousticCfm<B> {
    /// Initializes [`AcousticCfm`] with PyTorch-matching Kaiming uniform weights.
    ///
    /// # Errors
    /// Propagates GPU allocation errors.
    pub fn new(dev: &B, cfg: AcousticCfmConfig, seed: u64) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(seed);
        let d = cfg.base.dim;
        let ffn = cfg.base.ffn;
        let n_mel = cfg.base.n_mel;
        let cd = cfg.cfm_dim;
        let ci = cd * 2;
        let cfm_in_ch = n_mel * 2 + d;

        let emb = GpuParam::new(
            dev,
            "emb.weight",
            vec![cfg.base.vocab, d],
            &rand_u(&mut rng, cfg.base.vocab * d, 0.5),
            true,
        )?;
        let domain_emb = GpuParam::new(
            dev,
            "domain_emb.weight",
            vec![2, d],
            &rand_u(&mut rng, 2 * d, 0.5),
            true,
        )?;
        let mut enc = Vec::with_capacity(cfg.base.n_enc);
        for i in 0..cfg.base.n_enc {
            enc.push(make_tf_block(dev, "enc", i, d, ffn, &mut rng)?);
        }
        let enc_norm_w = GpuParam::new(dev, "enc_norm.weight", vec![d], &vec![1.0; d], false)?;
        let k_c = (1.0 / (d * 3) as f32).sqrt();
        let k_d = (1.0 / d as f32).sqrt();
        let dur_c1_w = GpuParam::new(
            dev,
            "dur_c1.weight",
            vec![d, d, 3],
            &rand_u(&mut rng, d * d * 3, k_c),
            true,
        )?;
        let dur_c1_b = GpuParam::new(dev, "dur_c1.bias", vec![d], &vec![0.0; d], false)?;
        let dur_n1_w = GpuParam::new(dev, "dur_n1.weight", vec![d], &vec![1.0; d], false)?;
        let dur_c2_w = GpuParam::new(
            dev,
            "dur_c2.weight",
            vec![d, d, 3],
            &rand_u(&mut rng, d * d * 3, k_c),
            true,
        )?;
        let dur_c2_b = GpuParam::new(dev, "dur_c2.bias", vec![d], &vec![0.0; d], false)?;
        let dur_n2_w = GpuParam::new(dev, "dur_n2.weight", vec![d], &vec![1.0; d], false)?;
        let dur_out_w = GpuParam::new(
            dev,
            "dur_out.weight",
            vec![1, d],
            &rand_u(&mut rng, d, k_d),
            true,
        )?;
        let dur_out_b = GpuParam::new(dev, "dur_out.bias", vec![1], &[0.0], false)?;

        let pos_proj_w = GpuParam::new(
            dev,
            "pos_proj.weight",
            vec![d, 4],
            &rand_u(&mut rng, d * 4, 0.5),
            true,
        )?;
        let pos_proj_b = GpuParam::new(dev, "pos_proj.bias", vec![d], &vec![0.0; d], false)?;
        let mut var_blocks = Vec::with_capacity(cfg.base.n_dec);
        for i in 0..cfg.base.n_dec {
            var_blocks.push(make_tf_block(dev, "var_blocks", i, d, ffn, &mut rng)?);
        }
        let var_norm_w = GpuParam::new(dev, "var_norm.weight", vec![d], &vec![1.0; d], false)?;
        let f0_head_w = GpuParam::new(
            dev,
            "f0_head.weight",
            vec![2, d],
            &rand_u(&mut rng, 2 * d, k_d),
            true,
        )?;
        let f0_head_b = GpuParam::new(dev, "f0_head.bias", vec![2], &[0.0; 2], false)?;
        let mu_head_w = GpuParam::new(
            dev,
            "mu_head.weight",
            vec![n_mel, d],
            &rand_u(&mut rng, n_mel * d, k_d),
            true,
        )?;
        let mu_head_b = GpuParam::new(dev, "mu_head.bias", vec![n_mel], &vec![0.0; n_mel], false)?;
        let f0_embed_w = GpuParam::new(
            dev,
            "f0_embed.weight",
            vec![d, 2],
            &rand_u(&mut rng, d * 2, 0.5),
            true,
        )?;
        let f0_embed_b = GpuParam::new(dev, "f0_embed.bias", vec![d], &vec![0.0; d], false)?;

        let k_cin = (1.0 / (cfm_in_ch * 3) as f32).sqrt();
        let k_cd = (1.0 / cd as f32).sqrt();
        let k_ci = (1.0 / ci as f32).sqrt();
        let cfm_in_w = GpuParam::new(
            dev,
            "cfm_in.weight",
            vec![cd, cfm_in_ch, 3],
            &rand_u(&mut rng, cd * cfm_in_ch * 3, k_cin),
            true,
        )?;
        let cfm_in_b = GpuParam::new(dev, "cfm_in.bias", vec![cd], &vec![0.0; cd], false)?;
        let t_mlp0_w = GpuParam::new(
            dev,
            "t_mlp.0.weight",
            vec![cd, 64],
            &rand_u(&mut rng, cd * 64, 0.125),
            true,
        )?;
        let t_mlp0_b = GpuParam::new(dev, "t_mlp.0.bias", vec![cd], &vec![0.0; cd], false)?;
        let t_mlp2_w = GpuParam::new(
            dev,
            "t_mlp.2.weight",
            vec![cd, cd],
            &rand_u(&mut rng, cd * cd, k_cd),
            true,
        )?;
        let t_mlp2_b = GpuParam::new(dev, "t_mlp.2.bias", vec![cd], &vec![0.0; cd], false)?;

        let mut cfm_blocks = Vec::with_capacity(cfg.cfm_blocks);
        for i in 0..cfg.cfm_blocks {
            cfm_blocks.push(AdaConvNeXtBlock {
                dw_w: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.dw.weight"),
                    vec![cd, 1, 7],
                    &rand_u(&mut rng, cd * 7, (1.0 / 7.0f32).sqrt()),
                    true,
                )?,
                dw_b: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.dw.bias"),
                    vec![cd],
                    &vec![0.0; cd],
                    false,
                )?,
                norm_w: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.norm.weight"),
                    vec![cd],
                    &vec![1.0; cd],
                    false,
                )?,
                norm_b: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.norm.bias"),
                    vec![cd],
                    &vec![0.0; cd],
                    false,
                )?,
                ada_w: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.ada.weight"),
                    vec![3 * cd, cd],
                    &rand_u(&mut rng, 3 * cd * cd, k_cd),
                    true,
                )?,
                ada_b: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.ada.bias"),
                    vec![3 * cd],
                    &vec![0.0; 3 * cd],
                    false,
                )?,
                pw1_w: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.pw1.weight"),
                    vec![ci, cd],
                    &rand_u(&mut rng, ci * cd, k_cd),
                    true,
                )?,
                pw1_b: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.pw1.bias"),
                    vec![ci],
                    &vec![0.0; ci],
                    false,
                )?,
                pw2_w: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.pw2.weight"),
                    vec![cd, ci],
                    &rand_u(&mut rng, cd * ci, k_ci),
                    true,
                )?,
                pw2_b: GpuParam::new(
                    dev,
                    format!("cfm_blocks.{i}.pw2.bias"),
                    vec![cd],
                    &vec![0.0; cd],
                    false,
                )?,
            });
        }
        let cfm_norm_w = GpuParam::new(dev, "cfm_norm.weight", vec![cd], &vec![1.0; cd], false)?;
        let cfm_norm_b = GpuParam::new(dev, "cfm_norm.bias", vec![cd], &vec![0.0; cd], false)?;
        let cfm_out_w = GpuParam::new(
            dev,
            "cfm_out.weight",
            vec![n_mel, cd],
            &rand_u(&mut rng, n_mel * cd, k_cd),
            true,
        )?;
        let cfm_out_b = GpuParam::new(dev, "cfm_out.bias", vec![n_mel], &vec![0.0; n_mel], false)?;
        let dummy_bias = dev.buffer_from_slice(&vec![0.0f32; (3 * d).max(ffn).max(3 * cd)])?;

        Ok(Self {
            cfg,
            emb,
            domain_emb,
            enc,
            enc_norm_w,
            dur_c1_w,
            dur_c1_b,
            dur_n1_w,
            dur_c2_w,
            dur_c2_b,
            dur_n2_w,
            dur_out_w,
            dur_out_b,
            pos_proj_w,
            pos_proj_b,
            var_blocks,
            var_norm_w,
            f0_head_w,
            f0_head_b,
            mu_head_w,
            mu_head_b,
            f0_embed_w,
            f0_embed_b,
            cfm_in_w,
            cfm_in_b,
            t_mlp0_w,
            t_mlp0_b,
            t_mlp2_w,
            t_mlp2_b,
            cfm_blocks,
            cfm_norm_w,
            cfm_norm_b,
            cfm_out_w,
            cfm_out_b,
            dummy_bias,
            enc_pool: None,
            var_pool: None,
        })
    }

    /// Loads all weights from a SafeTensors bundle with optional key prefix.
    ///
    /// # Errors
    /// Propagates tensor lookup or GPU copy errors.
    pub fn load_safetensors(&mut self, st: &SafeTensors<'_>, prefix: &str) -> Result<()> {
        for p in self.params_mut() {
            let (_, data) = read_f32_tensor(st, &format!("{prefix}{}", p.name))?;
            p.w.write_slice(&data)?;
        }
        Ok(())
    }

    /// Returns all trainable parameter references.
    pub fn params(&self) -> Vec<&GpuParam<B>> {
        let mut v = vec![&self.emb, &self.domain_emb];
        for b in &self.enc {
            v.extend([
                &b.norm1_w, &b.qkv_w, &b.proj_w, &b.norm2_w, &b.w_gate, &b.w_up, &b.w_down,
            ]);
        }
        v.extend([
            &self.enc_norm_w,
            &self.dur_c1_w,
            &self.dur_c1_b,
            &self.dur_n1_w,
            &self.dur_c2_w,
            &self.dur_c2_b,
            &self.dur_n2_w,
            &self.dur_out_w,
            &self.dur_out_b,
            &self.pos_proj_w,
            &self.pos_proj_b,
        ]);
        for b in &self.var_blocks {
            v.extend([
                &b.norm1_w, &b.qkv_w, &b.proj_w, &b.norm2_w, &b.w_gate, &b.w_up, &b.w_down,
            ]);
        }
        v.extend([
            &self.var_norm_w,
            &self.f0_head_w,
            &self.f0_head_b,
            &self.mu_head_w,
            &self.mu_head_b,
            &self.f0_embed_w,
            &self.f0_embed_b,
            &self.cfm_in_w,
            &self.cfm_in_b,
            &self.t_mlp0_w,
            &self.t_mlp0_b,
            &self.t_mlp2_w,
            &self.t_mlp2_b,
        ]);
        for b in &self.cfm_blocks {
            v.extend([
                &b.dw_w, &b.dw_b, &b.norm_w, &b.norm_b, &b.ada_w, &b.ada_b, &b.pw1_w, &b.pw1_b,
                &b.pw2_w, &b.pw2_b,
            ]);
        }
        v.extend([
            &self.cfm_norm_w,
            &self.cfm_norm_b,
            &self.cfm_out_w,
            &self.cfm_out_b,
        ]);
        v
    }

    /// Mutable parameter list for optimizer stepping.
    pub fn params_mut(&mut self) -> Vec<&mut GpuParam<B>> {
        let mut v = vec![&mut self.emb, &mut self.domain_emb];
        for b in &mut self.enc {
            v.extend([
                &mut b.norm1_w,
                &mut b.qkv_w,
                &mut b.proj_w,
                &mut b.norm2_w,
                &mut b.w_gate,
                &mut b.w_up,
                &mut b.w_down,
            ]);
        }
        v.extend([
            &mut self.enc_norm_w,
            &mut self.dur_c1_w,
            &mut self.dur_c1_b,
            &mut self.dur_n1_w,
            &mut self.dur_c2_w,
            &mut self.dur_c2_b,
            &mut self.dur_n2_w,
            &mut self.dur_out_w,
            &mut self.dur_out_b,
            &mut self.pos_proj_w,
            &mut self.pos_proj_b,
        ]);
        for b in &mut self.var_blocks {
            v.extend([
                &mut b.norm1_w,
                &mut b.qkv_w,
                &mut b.proj_w,
                &mut b.norm2_w,
                &mut b.w_gate,
                &mut b.w_up,
                &mut b.w_down,
            ]);
        }
        v.extend([
            &mut self.var_norm_w,
            &mut self.f0_head_w,
            &mut self.f0_head_b,
            &mut self.mu_head_w,
            &mut self.mu_head_b,
            &mut self.f0_embed_w,
            &mut self.f0_embed_b,
            &mut self.cfm_in_w,
            &mut self.cfm_in_b,
            &mut self.t_mlp0_w,
            &mut self.t_mlp0_b,
            &mut self.t_mlp2_w,
            &mut self.t_mlp2_b,
        ]);
        for b in &mut self.cfm_blocks {
            v.extend([
                &mut b.dw_w,
                &mut b.dw_b,
                &mut b.norm_w,
                &mut b.norm_b,
                &mut b.ada_w,
                &mut b.ada_b,
                &mut b.pw1_w,
                &mut b.pw1_b,
                &mut b.pw2_w,
                &mut b.pw2_b,
            ]);
        }
        v.extend([
            &mut self.cfm_norm_w,
            &mut self.cfm_norm_b,
            &mut self.cfm_out_w,
            &mut self.cfm_out_b,
        ]);
        v
    }

    /// Total parameter count.
    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.len).sum()
    }

    /// Runs one complete forward + loss + backward step of `AcousticCFM`, zeroing and populating
    /// every parameter gradient on GPU.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step(
        &mut self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        ids: &[u32],
        dur: &[u32],
        domains: &[u32],
        mel_gt: &[f32],
        log_f0_gt: &[f32],
        vuv_gt: &[f32],
        pmask: &[f32],
        fmask: &[f32],
        tail_m: &[f32],
        batch: usize,
        p_len: usize,
        t_cfm: &[f32],
        eps: &[f32],
        use_pred_f0: bool,
        drop_cond: bool,
    ) -> Result<AcousticCfmLosses> {
        let d = self.cfg.base.dim;
        let n_mel = self.cfg.base.n_mel;
        let cd = self.cfg.cfm_dim;
        let ci = cd * 2;
        let cfm_in_ch = n_mel * 2 + d;
        let (t_len, idx_h, starts_h, pos_h) = build_length_reg_tables(dur, batch, p_len);
        let rows_p = batch * p_len;
        let rows_t = batch * t_len;
        let dev_f32 =
            |n: usize| dev.alloc_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Device);

        for p in self.params_mut() {
            p.zero_grad(dev)?;
        }

        AcousticMini::ensure_tf_pool(
            dev,
            self.cfg.base,
            self.cfg.base.n_enc,
            &mut self.enc_pool,
            batch,
            p_len,
        )?;
        AcousticMini::ensure_tf_pool(
            dev,
            self.cfg.base,
            self.cfg.base.n_dec,
            &mut self.var_pool,
            batch,
            t_len,
        )?;

        // Host-visible inputs
        let b_ids = dev.buffer_from_slice(ids)?;
        let b_dom = dev.buffer_from_slice(domains)?;
        let b_pmask = dev.buffer_from_slice(pmask)?;
        let b_fmask = dev.buffer_from_slice(fmask)?;
        let b_idx = dev.buffer_from_slice(&idx_h)?;
        let b_starts = dev.buffer_from_slice(&starts_h)?;
        let b_dur = dev.buffer_from_slice(dur)?;
        let b_pos = dev.buffer_from_slice(&pos_h)?;

        // CB 1: Encoder + Duration + LengthReg + 2L VarBlocks + F0/VUV/mu_mel heads
        let b_enc_rstd = dev_f32(rows_p)?;
        let b_h = dev_f32(rows_p * d)?;
        let b_dc1_col = dev_f32(rows_p * d * 3)?;
        let b_dc1 = dev_f32(rows_p * d)?;
        let b_dn1_rstd = dev_f32(rows_p)?;
        let b_dn1 = dev_f32(rows_p * d)?;
        let b_ds1 = dev_f32(rows_p * d)?;
        let b_dc2_col = dev_f32(rows_p * d * 3)?;
        let b_dc2 = dev_f32(rows_p * d)?;
        let b_dn2_rstd = dev_f32(rows_p)?;
        let b_dn2 = dev_f32(rows_p * d)?;
        let b_ds2 = dev_f32(rows_p * d)?;
        let b_log_dur = dev.buffer_from_slice(&vec![0.0f32; rows_p])?;

        let b_hexp = dev_f32(rows_t * d)?;
        let b_pos_out = dev_f32(rows_t * d)?;
        let b_var_rstd = dev_f32(rows_t)?;
        let b_hvar = dev.buffer_from_slice(&vec![0.0f32; rows_t * d])?;
        let b_f0vuv = dev.buffer_from_slice(&vec![0.0f32; rows_t * 2])?;
        let b_mu = dev.buffer_from_slice(&vec![0.0f32; rows_t * n_mel])?;

        let enc_pool = self.enc_pool.as_ref().expect("enc_pool");
        let var_pool = self.var_pool.as_ref().expect("var_pool");
        {
            let mut enc = dev.begin_batch()?;
            audio.embed_dom_fwd(
                &mut enc,
                self.emb.w.view(),
                self.domain_emb.w.view(),
                b_ids.view(),
                b_dom.view(),
                enc_pool.x_bufs[0].view(),
                batch,
                p_len,
                d,
            )?;
            AcousticMini::encode_tf_stack_fwd(
                &mut enc,
                audio,
                self.cfg.base,
                &self.dummy_bias,
                &self.enc,
                enc_pool,
                b_pmask.view(),
                batch,
                p_len,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                enc_pool.x_bufs[self.cfg.base.n_enc].view(),
                self.enc_norm_w.w.view(),
                b_h.view(),
                b_enc_rstd.view(),
                rows_p,
                d,
                1e-5,
            )?;

            let p_d = Im2Col1dParams {
                batch: batch as u32,
                t_in: p_len as u32,
                c_in: d as u32,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                dilation: 1,
                t_out: p_len as u32,
            };
            audio.im2col_1d(&mut enc, b_h.view(), b_dc1_col.view(), p_d)?;
            audio.gemm_nt(
                &mut enc,
                b_dc1_col.view(),
                self.dur_c1_w.w.view(),
                self.dur_c1_b.w.view(),
                b_dc1.view(),
                rows_p,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dc1.view(),
                self.dur_n1_w.w.view(),
                b_dn1.view(),
                b_dn1_rstd.view(),
                rows_p,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_dn1.view(), b_ds1.view(), rows_p * d)?;
            audio.im2col_1d(&mut enc, b_ds1.view(), b_dc2_col.view(), p_d)?;
            audio.gemm_nt(
                &mut enc,
                b_dc2_col.view(),
                self.dur_c2_w.w.view(),
                self.dur_c2_b.w.view(),
                b_dc2.view(),
                rows_p,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dc2.view(),
                self.dur_n2_w.w.view(),
                b_dn2.view(),
                b_dn2_rstd.view(),
                rows_p,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_dn2.view(), b_ds2.view(), rows_p * d)?;
            audio.gemm_nt(
                &mut enc,
                b_ds2.view(),
                self.dur_out_w.w.view(),
                self.dur_out_b.w.view(),
                b_log_dur.view(),
                rows_p,
                d,
                1,
                true,
                1.0,
                0.0,
            )?;

            let lp = LengthRegParams {
                batch: batch as u32,
                p_len: p_len as u32,
                t_len: t_len as u32,
                dim: d as u32,
            };
            audio.len_reg_fwd(&mut enc, b_h.view(), b_idx.view(), b_hexp.view(), lp)?;
            audio.gemm_nt(
                &mut enc,
                b_pos.view(),
                self.pos_proj_w.w.view(),
                self.pos_proj_b.w.view(),
                b_pos_out.view(),
                rows_t,
                4,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.axpby(
                &mut enc,
                b_hexp.view(),
                b_pos_out.view(),
                var_pool.x_bufs[0].view(),
                rows_t * d,
                1.0,
                1.0,
            )?;
            audio.add_dom(
                &mut enc,
                self.domain_emb.w.view(),
                b_dom.view(),
                var_pool.x_bufs[0].view(),
                batch,
                t_len,
                d,
            )?;
            AcousticMini::encode_tf_stack_fwd(
                &mut enc,
                audio,
                self.cfg.base,
                &self.dummy_bias,
                &self.var_blocks,
                var_pool,
                b_fmask.view(),
                batch,
                t_len,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                var_pool.x_bufs[self.cfg.base.n_dec].view(),
                self.var_norm_w.w.view(),
                b_hvar.view(),
                b_var_rstd.view(),
                rows_t,
                d,
                1e-5,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_hvar.view(),
                self.f0_head_w.w.view(),
                self.f0_head_b.w.view(),
                b_f0vuv.view(),
                rows_t,
                d,
                2,
                true,
                1.0,
                0.0,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_hvar.view(),
                self.mu_head_w.w.view(),
                self.mu_head_b.w.view(),
                b_mu.view(),
                rows_t,
                d,
                n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }

        // Read compact variance outputs on host for exact masked losses + CFM x_t / u_tgt
        // construction
        let log_dur_h: Vec<f32> = b_log_dur.to_vec()?;
        let f0vuv_h: Vec<f32> = b_f0vuv.to_vec()?;
        let mu_h: Vec<f32> = b_mu.to_vec()?;
        let hvar_h: Vec<f32> = b_hvar.to_vec()?;

        // Compute Variance losses & grads on host
        let fm_sum = fmask.iter().copied().sum::<f32>().max(1.0);
        let tm_sum = tail_m.iter().copied().sum::<f32>().max(1.0);
        let pm_sum = pmask.iter().copied().sum::<f32>().max(1.0);

        let mut d_mu = vec![0.0f32; rows_t * n_mel];
        let mut l_mu = 0.0f64;
        for row in 0..rows_t {
            let fm = fmask[row];
            let tm = tail_m[row];
            if fm == 0.0 && tm == 0.0 {
                continue;
            }
            let w = fm / (fm_sum * n_mel as f32) + 0.5 * tm / (tm_sum * n_mel as f32);
            for m in 0..n_mel {
                let idx = row * n_mel + m;
                let diff = mu_h[idx] - mel_gt[idx];
                l_mu += f64::from(diff.abs() * fm);
                d_mu[idx] = if diff > 0.0 {
                    w
                } else if diff < 0.0 {
                    -w
                } else {
                    0.0
                };
            }
        }
        let loss_mu = (l_mu / f64::from(fm_sum * n_mel as f32)) as f32;

        // Duration loss (SmoothL1 beta=0.2 + 0.3 * total dur L1)
        let mut d_ldur = vec![0.0f32; rows_p];
        let mut l_dur = 0.0f64;
        let beta_h = 0.2f32;
        for b in 0..batch {
            let mut pred_sum = 0.0f32;
            let mut gt_sum = 0.0f32;
            for p in 0..p_len {
                let idx = b * p_len + p;
                let pm = pmask[idx];
                if pm == 0.0 {
                    continue;
                }
                let tgt = (dur[idx].max(1) as f32).ln();
                let diff = log_dur_h[idx] - tgt;
                let ad = diff.abs();
                if ad < beta_h {
                    l_dur += f64::from(0.5 * diff * diff / beta_h);
                    d_ldur[idx] += (diff / beta_h) / pm_sum;
                } else {
                    l_dur += f64::from(ad - 0.5 * beta_h);
                    d_ldur[idx] += (if diff > 0.0 { 1.0 } else { -1.0 }) / pm_sum;
                }
                pred_sum += log_dur_h[idx].clamp(0.0, 4.5).exp();
                gt_sum += dur[idx] as f32;
            }
            let gt_s = gt_sum.max(1.0);
            let sgn = if pred_sum > gt_s {
                1.0
            } else if pred_sum < gt_s {
                -1.0
            } else {
                0.0
            };
            let tot_scale = 0.3 * sgn / (batch as f32 * gt_s);
            for p in 0..p_len {
                let idx = b * p_len + p;
                if pmask[idx] > 0.0 && log_dur_h[idx] > 0.0 && log_dur_h[idx] < 4.5 {
                    d_ldur[idx] += tot_scale * log_dur_h[idx].exp();
                }
            }
        }
        let loss_dur = (l_dur / f64::from(pm_sum)) as f32;

        // F0 + delta-F0 + VUV BCE
        let mut vm_sum = 0.0f32;
        let mut dvm_sum = 0.0f32;
        for b in 0..batch {
            for t in 0..t_len {
                let i = b * t_len + t;
                let v = fmask[i] * vuv_gt[i];
                vm_sum += v;
                if t > 0 {
                    dvm_sum += v * fmask[i - 1] * vuv_gt[i - 1];
                }
            }
        }
        vm_sum = vm_sum.max(1.0);
        dvm_sum = dvm_sum.max(1.0);
        let mut d_f0vuv = vec![0.0f32; rows_t * 2];
        let mut l_f0 = 0.0f64;
        let mut l_vuv = 0.0f64;
        let mut f0_in = vec![0.0f32; rows_t * 2];
        for b in 0..batch {
            for t in 0..t_len {
                let i = b * t_len + t;
                let fm = fmask[i];
                let pf0 = f0vuv_h[i * 2];
                let pvuv = f0vuv_h[i * 2 + 1];
                let sig = if pvuv >= 0.0 {
                    1.0 / (1.0 + (-pvuv).exp())
                } else {
                    let e = pvuv.exp();
                    e / (1.0 + e)
                };
                if use_pred_f0 {
                    f0_in[i * 2] = pf0;
                    f0_in[i * 2 + 1] = sig;
                } else {
                    f0_in[i * 2] = log_f0_gt[i];
                    f0_in[i * 2 + 1] = vuv_gt[i];
                }
                if fm > 0.0 {
                    let y = vuv_gt[i];
                    let bce = pvuv.max(0.0) - pvuv * y + (1.0 + (-pvuv.abs()).exp()).ln();
                    l_vuv += f64::from(bce);
                    d_f0vuv[i * 2 + 1] = 0.5 * (sig - y) / fm_sum;
                    let vm = fm * y;
                    if vm > 0.0 {
                        let df = pf0 - log_f0_gt[i];
                        l_f0 += f64::from(df.abs());
                        d_f0vuv[i * 2] +=
                            1.5 * (if df > 0.0 {
                                1.0
                            } else if df < 0.0 {
                                -1.0
                            } else {
                                0.0
                            }) / vm_sum;
                    }
                    if t > 0 {
                        let dvm = vm * fmask[i - 1] * vuv_gt[i - 1];
                        if dvm > 0.0 {
                            let dd =
                                (pf0 - f0vuv_h[(i - 1) * 2]) - (log_f0_gt[i] - log_f0_gt[i - 1]);
                            let g =
                                1.0 * (if dd > 0.0 {
                                    1.0
                                } else if dd < 0.0 {
                                    -1.0
                                } else {
                                    0.0
                                }) / dvm_sum;
                            d_f0vuv[i * 2] += g;
                            d_f0vuv[(i - 1) * 2] -= g;
                        }
                    }
                }
            }
        }
        let loss_f0 = (l_f0 / f64::from(vm_sum)) as f32;
        let loss_vuv = (l_vuv / f64::from(fm_sum)) as f32;

        // Build x_t, u_tgt, sin_t_emb; run f0_embed on GPU and build cfm_in [B, T, 352]
        let b_f0_in = dev.buffer_from_slice(&f0_in)?;
        let b_f0_emb = dev.buffer_from_slice(&vec![0.0f32; rows_t * d])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.gemm_nt(
                &mut enc,
                b_f0_in.view(),
                self.f0_embed_w.w.view(),
                self.f0_embed_b.w.view(),
                b_f0_emb.view(),
                rows_t,
                2,
                d,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let f0_emb_h: Vec<f32> = b_f0_emb.to_vec()?;
        let mut cfm_in_h = vec![0.0f32; rows_t * cfm_in_ch];
        let mut u_tgt = vec![0.0f32; rows_t * n_mel];
        for (b, &tv) in t_cfm.iter().enumerate().take(batch) {
            for t in 0..t_len {
                let r = b * t_len + t;
                let dst = &mut cfm_in_h[r * cfm_in_ch..(r + 1) * cfm_in_ch];
                for m in 0..n_mel {
                    let i = r * n_mel + m;
                    let x0 = mu_h[i] + 0.5 * eps[i];
                    let xt = (1.0 - tv) * x0 + tv * mel_gt[i];
                    u_tgt[i] = mel_gt[i] - x0;
                    dst[m] = xt;
                    dst[n_mel + m] = mu_h[i];
                }
                if !drop_cond {
                    for c in 0..d {
                        dst[n_mel * 2 + c] = hvar_h[r * d + c] + f0_emb_h[r * d + c];
                    }
                }
            }
        }

        // CB 2: Full CFM Forward (t_mlp + cfm_in Conv1d + 6x AdaConvNeXt + cfm_norm + cfm_out)
        let b_cfm_in = dev.buffer_from_slice(&cfm_in_h)?;
        let b_tsin = dev.buffer_from_slice(&sin_time_embed_host(t_cfm))?;
        let b_t0 = dev_f32(batch * cd)?;
        let b_ts = dev_f32(batch * cd)?;
        let b_temb = dev_f32(batch * cd)?;
        let b_tsilu = dev_f32(batch * cd)?;
        let b_cin_col = dev_f32(rows_t * cfm_in_ch * 3)?;
        let mut cfm_xs = Vec::with_capacity(self.cfg.cfm_blocks + 1);
        for _ in 0..=self.cfg.cfm_blocks {
            cfm_xs.push(dev_f32(rows_t * cd)?);
        }
        let mut cfm_ada = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_dw = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_lnm = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_lnr = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_ln = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_mod = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_pw1 = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_gelu = Vec::with_capacity(self.cfg.cfm_blocks);
        let mut cfm_pw2 = Vec::with_capacity(self.cfg.cfm_blocks);
        for _ in 0..self.cfg.cfm_blocks {
            cfm_ada.push(dev_f32(batch * 3 * cd)?);
            cfm_dw.push(dev_f32(rows_t * cd)?);
            cfm_lnm.push(dev_f32(rows_t)?);
            cfm_lnr.push(dev_f32(rows_t)?);
            cfm_ln.push(dev_f32(rows_t * cd)?);
            cfm_mod.push(dev_f32(rows_t * cd)?);
            cfm_pw1.push(dev_f32(rows_t * ci)?);
            cfm_gelu.push(dev_f32(rows_t * ci)?);
            cfm_pw2.push(dev_f32(rows_t * cd)?);
        }
        let b_cn_m = dev_f32(rows_t)?;
        let b_cn_r = dev_f32(rows_t)?;
        let b_cn_out = dev_f32(rows_t * cd)?;
        let b_vel = dev.buffer_from_slice(&vec![0.0f32; rows_t * n_mel])?;

        let p_cin = Im2Col1dParams {
            batch: batch as u32,
            t_in: t_len as u32,
            c_in: cfm_in_ch as u32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
            t_out: t_len as u32,
        };
        let p_dw = Conv1dDwParams {
            batch: batch as u32,
            t_len: t_len as u32,
            channels: cd as u32,
            kernel_size: 7,
            pad: 3,
            has_bias: 1,
            beta: 0.0,
            _pad0: 0,
        };
        {
            let mut enc = dev.begin_batch()?;
            audio.gemm_nt(
                &mut enc,
                b_tsin.view(),
                self.t_mlp0_w.w.view(),
                self.t_mlp0_b.w.view(),
                b_t0.view(),
                batch,
                64,
                cd,
                true,
                1.0,
                0.0,
            )?;
            audio.silu_fwd(&mut enc, b_t0.view(), b_ts.view(), batch * cd)?;
            audio.gemm_nt(
                &mut enc,
                b_ts.view(),
                self.t_mlp2_w.w.view(),
                self.t_mlp2_b.w.view(),
                b_temb.view(),
                batch,
                cd,
                cd,
                true,
                1.0,
                0.0,
            )?;
            audio.silu_fwd(&mut enc, b_temb.view(), b_tsilu.view(), batch * cd)?;

            audio.im2col_1d(&mut enc, b_cfm_in.view(), b_cin_col.view(), p_cin)?;
            audio.gemm_nt(
                &mut enc,
                b_cin_col.view(),
                self.cfm_in_w.w.view(),
                self.cfm_in_b.w.view(),
                cfm_xs[0].view(),
                rows_t,
                cfm_in_ch * 3,
                cd,
                true,
                1.0,
                0.0,
            )?;

            for (i, blk) in self.cfm_blocks.iter().enumerate() {
                audio.gemm_nt(
                    &mut enc,
                    b_tsilu.view(),
                    blk.ada_w.w.view(),
                    blk.ada_b.w.view(),
                    cfm_ada[i].view(),
                    batch,
                    cd,
                    3 * cd,
                    true,
                    1.0,
                    0.0,
                )?;
                audio.conv1d_dw_fwd(
                    &mut enc,
                    cfm_xs[i].view(),
                    blk.dw_w.w.view(),
                    blk.dw_b.w.view(),
                    cfm_dw[i].view(),
                    p_dw,
                )?;
                audio.layernorm_fwd(
                    &mut enc,
                    cfm_dw[i].view(),
                    blk.norm_w.w.view(),
                    blk.norm_b.w.view(),
                    cfm_ln[i].view(),
                    cfm_lnm[i].view(),
                    cfm_lnr[i].view(),
                    rows_t,
                    cd,
                    1e-6,
                )?;
                audio.ada_mod_fwd(
                    &mut enc,
                    cfm_ln[i].view(),
                    cfm_ada[i].view(),
                    cfm_mod[i].view(),
                    batch,
                    t_len,
                    cd,
                )?;
                audio.gemm_nt_gelu(
                    &mut enc,
                    cfm_mod[i].view(),
                    blk.pw1_w.w.view(),
                    blk.pw1_b.w.view(),
                    cfm_pw1[i].view(),
                    cfm_gelu[i].view(),
                    rows_t,
                    cd,
                    ci,
                )?;
                audio.gemm_nt(
                    &mut enc,
                    cfm_gelu[i].view(),
                    blk.pw2_w.w.view(),
                    blk.pw2_b.w.view(),
                    cfm_pw2[i].view(),
                    rows_t,
                    ci,
                    cd,
                    true,
                    1.0,
                    0.0,
                )?;
                audio.ada_gate_res_fwd(
                    &mut enc,
                    cfm_xs[i].view(),
                    cfm_pw2[i].view(),
                    cfm_ada[i].view(),
                    cfm_xs[i + 1].view(),
                    batch,
                    t_len,
                    cd,
                )?;
            }
            audio.layernorm_fwd(
                &mut enc,
                cfm_xs[self.cfg.cfm_blocks].view(),
                self.cfm_norm_w.w.view(),
                self.cfm_norm_b.w.view(),
                b_cn_out.view(),
                b_cn_m.view(),
                b_cn_r.view(),
                rows_t,
                cd,
                1e-6,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_cn_out.view(),
                self.cfm_out_w.w.view(),
                self.cfm_out_b.w.view(),
                b_vel.view(),
                rows_t,
                cd,
                n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }

        // Compute CFM velocity loss & gradient on host
        let vel_h: Vec<f32> = b_vel.to_vec()?;
        let wf_sum: f32 = fmask
            .iter()
            .zip(tail_m.iter())
            .map(|(&f, &t)| f + 0.5 * t)
            .sum::<f32>()
            .max(1.0);
        let mut d_vel = vec![0.0f32; rows_t * n_mel];
        let mut l_cfm = 0.0f64;
        for row in 0..rows_t {
            let fm = fmask[row];
            let wf = fm + 0.5 * tail_m[row];
            if wf == 0.0 {
                continue;
            }
            let s_l1 = 2.0 * wf / (wf_sum * n_mel as f32);
            let s_l2 = 0.5 * 2.0 * fm / (fm_sum * n_mel as f32);
            for m in 0..n_mel {
                let idx = row * n_mel + m;
                let diff = vel_h[idx] - u_tgt[idx];
                l_cfm += f64::from(diff.abs() * wf);
                d_vel[idx] = (if diff > 0.0 {
                    s_l1
                } else if diff < 0.0 {
                    -s_l1
                } else {
                    0.0
                }) + s_l2 * diff;
            }
        }
        let loss_cfm = (l_cfm / f64::from(wf_sum * n_mel as f32)) as f32;

        // CB 3: CFM Backward -> d_cfm_in -> extract d_cond -> Variance + Duration + Encoder
        // Backward
        let b_dvel = dev.buffer_from_slice(&d_vel)?;
        let b_dcn_out = dev_f32(rows_t * cd)?;
        let b_dcur = dev_f32(rows_t * cd)?;
        let b_dpw2 = dev_f32(rows_t * cd)?;
        let b_dgelu = dev_f32(rows_t * ci)?;
        let b_dpw1 = dev_f32(rows_t * ci)?;
        let b_dmod = dev_f32(rows_t * cd)?;
        let b_dln = dev_f32(rows_t * cd)?;
        let b_ddw = dev_f32(rows_t * cd)?;
        let b_dada = dev_f32(batch * 3 * cd)?;
        let b_dtsilu = dev_f32(batch * cd)?;
        let b_dtemb = dev_f32(batch * cd)?;
        let b_dts = dev_f32(batch * cd)?;
        let b_dt0 = dev_f32(batch * cd)?;
        let b_dcin_col = dev_f32(rows_t * cfm_in_ch * 3)?;
        let b_dcfm_in = dev.buffer_from_slice(&vec![0.0f32; rows_t * cfm_in_ch])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.fill(&mut enc, b_dtsilu.view(), batch * cd, 0.0)?;
            audio.gemm_tn(
                &mut enc,
                b_dvel.view(),
                b_cn_out.view(),
                self.cfm_out_w.g.view(),
                n_mel,
                rows_t,
                cd,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dvel.view(),
                self.cfm_out_b.g.view(),
                rows_t,
                n_mel,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_dvel.view(),
                self.cfm_out_w.w.view(),
                b_dcn_out.view(),
                rows_t,
                n_mel,
                cd,
                1.0,
                0.0,
            )?;
            audio.layernorm_bwd(
                &mut enc,
                cfm_xs[self.cfg.cfm_blocks].view(),
                self.cfm_norm_w.w.view(),
                b_cn_m.view(),
                b_cn_r.view(),
                b_dcn_out.view(),
                b_dcur.view(),
                self.cfm_norm_w.g.view(),
                self.cfm_norm_b.g.view(),
                rows_t,
                cd,
                0.0,
                1.0,
            )?;

            let mut p_dw_b = p_dw;
            p_dw_b.beta = 1.0;
            for (i, blk) in self.cfm_blocks.iter().enumerate().rev() {
                audio.ada_gate_res_bwd(
                    &mut enc,
                    cfm_pw2[i].view(),
                    cfm_ada[i].view(),
                    b_dcur.view(),
                    b_dpw2.view(),
                    b_dada.view(),
                    batch,
                    t_len,
                    cd,
                )?;
                audio.gemm_tn(
                    &mut enc,
                    b_dpw2.view(),
                    cfm_gelu[i].view(),
                    blk.pw2_w.g.view(),
                    cd,
                    rows_t,
                    ci,
                    1.0,
                    1.0,
                )?;
                audio.bias_bwd(&mut enc, b_dpw2.view(), blk.pw2_b.g.view(), rows_t, cd, 1.0)?;
                audio.gemm_nn(
                    &mut enc,
                    b_dpw2.view(),
                    blk.pw2_w.w.view(),
                    b_dgelu.view(),
                    rows_t,
                    cd,
                    ci,
                    1.0,
                    0.0,
                )?;
                audio.gelu_bwd(
                    &mut enc,
                    cfm_pw1[i].view(),
                    b_dgelu.view(),
                    b_dpw1.view(),
                    rows_t * ci,
                )?;
                audio.gemm_tn(
                    &mut enc,
                    b_dpw1.view(),
                    cfm_mod[i].view(),
                    blk.pw1_w.g.view(),
                    ci,
                    rows_t,
                    cd,
                    1.0,
                    1.0,
                )?;
                audio.bias_bwd(&mut enc, b_dpw1.view(), blk.pw1_b.g.view(), rows_t, ci, 1.0)?;
                audio.gemm_nn(
                    &mut enc,
                    b_dpw1.view(),
                    blk.pw1_w.w.view(),
                    b_dmod.view(),
                    rows_t,
                    ci,
                    cd,
                    1.0,
                    0.0,
                )?;
                audio.ada_mod_bwd(
                    &mut enc,
                    cfm_ln[i].view(),
                    cfm_ada[i].view(),
                    b_dmod.view(),
                    b_dln.view(),
                    b_dada.view(),
                    batch,
                    t_len,
                    cd,
                )?;
                // Accumulate ada Linear grads into b_dtsilu
                audio.gemm_tn(
                    &mut enc,
                    b_dada.view(),
                    b_tsilu.view(),
                    blk.ada_w.g.view(),
                    3 * cd,
                    batch,
                    cd,
                    1.0,
                    1.0,
                )?;
                audio.bias_bwd(
                    &mut enc,
                    b_dada.view(),
                    blk.ada_b.g.view(),
                    batch,
                    3 * cd,
                    1.0,
                )?;
                audio.gemm_nn(
                    &mut enc,
                    b_dada.view(),
                    blk.ada_w.w.view(),
                    b_dtsilu.view(),
                    batch,
                    3 * cd,
                    cd,
                    1.0,
                    1.0,
                )?;

                audio.layernorm_bwd(
                    &mut enc,
                    cfm_dw[i].view(),
                    blk.norm_w.w.view(),
                    cfm_lnm[i].view(),
                    cfm_lnr[i].view(),
                    b_dln.view(),
                    b_ddw.view(),
                    blk.norm_w.g.view(),
                    blk.norm_b.g.view(),
                    rows_t,
                    cd,
                    0.0,
                    1.0,
                )?;
                audio.conv1d_dw_bwd_dw(
                    &mut enc,
                    cfm_xs[i].view(),
                    b_ddw.view(),
                    blk.dw_w.g.view(),
                    blk.dw_b.g.view(),
                    p_dw_b,
                )?;
                // Residual dx: accumulate conv1d_dw_bwd_dx onto b_dcur (beta = 1.0)!
                audio.conv1d_dw_bwd_dx(
                    &mut enc,
                    b_ddw.view(),
                    blk.dw_w.w.view(),
                    b_dcur.view(),
                    p_dw_b,
                )?;
            }
            // t_mlp backward
            audio.silu_bwd(
                &mut enc,
                b_temb.view(),
                b_dtsilu.view(),
                b_dtemb.view(),
                batch * cd,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_dtemb.view(),
                b_ts.view(),
                self.t_mlp2_w.g.view(),
                cd,
                batch,
                cd,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dtemb.view(),
                self.t_mlp2_b.g.view(),
                batch,
                cd,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_dtemb.view(),
                self.t_mlp2_w.w.view(),
                b_dts.view(),
                batch,
                cd,
                cd,
                1.0,
                0.0,
            )?;
            audio.silu_bwd(
                &mut enc,
                b_t0.view(),
                b_dts.view(),
                b_dt0.view(),
                batch * cd,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_dt0.view(),
                b_tsin.view(),
                self.t_mlp0_w.g.view(),
                cd,
                batch,
                64,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dt0.view(),
                self.t_mlp0_b.g.view(),
                batch,
                cd,
                1.0,
            )?;

            // cfm_in Conv1d backward
            audio.gemm_tn(
                &mut enc,
                b_dcur.view(),
                b_cin_col.view(),
                self.cfm_in_w.g.view(),
                cd,
                rows_t,
                cfm_in_ch * 3,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dcur.view(),
                self.cfm_in_b.g.view(),
                rows_t,
                cd,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_dcur.view(),
                self.cfm_in_w.w.view(),
                b_dcin_col.view(),
                rows_t,
                cd,
                cfm_in_ch * 3,
                1.0,
                0.0,
            )?;
            audio.col2im_1d(&mut enc, b_dcin_col.view(), b_dcfm_in.view(), p_cin)?;
            enc.commit_and_wait()?;
        }

        // Extract d_cond slice from b_dcfm_in (channels [2*80..2*80+d])
        let dcfm_in_h: Vec<f32> = b_dcfm_in.to_vec()?;
        let mut d_cond = vec![0.0f32; rows_t * d];
        if !drop_cond {
            for r in 0..rows_t {
                d_cond[r * d..(r + 1) * d]
                    .copy_from_slice(&dcfm_in_h[r * cfm_in_ch + n_mel * 2..(r + 1) * cfm_in_ch]);
            }
        }

        // CB 4: Backprop through Variance Adaptor + Duration + Encoder
        let b_dcond = dev.buffer_from_slice(&d_cond)?;
        let b_dmu = dev.buffer_from_slice(&d_mu)?;
        let b_df0vuv = dev.buffer_from_slice(&d_f0vuv)?;
        let b_dldur = dev.buffer_from_slice(&d_ldur)?;
        let b_dhvar = dev_f32(rows_t * d)?;
        let b_dvar_pre = dev_f32(rows_t * d)?;
        let b_dh_from_var = dev_f32(rows_p * d)?;
        let b_dh_total = dev_f32(rows_p * d)?;
        let b_denc_pre = dev_f32(rows_p * d)?;
        let b_dds2 = dev_f32(rows_p * d)?;
        let b_ddn2 = dev_f32(rows_p * d)?;
        let b_ddc2 = dev_f32(rows_p * d)?;
        let b_ddc2_col = dev_f32(rows_p * d * 3)?;
        let b_dds1 = dev_f32(rows_p * d)?;
        let b_ddn1 = dev_f32(rows_p * d)?;
        let b_ddc1 = dev_f32(rows_p * d)?;
        let b_ddc1_col = dev_f32(rows_p * d * 3)?;

        let enc_pool = self.enc_pool.as_ref().expect("enc_pool");
        let var_pool = self.var_pool.as_ref().expect("var_pool");
        let p_d = Im2Col1dParams {
            batch: batch as u32,
            t_in: p_len as u32,
            c_in: d as u32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
            t_out: p_len as u32,
        };
        let lp = LengthRegParams {
            batch: batch as u32,
            p_len: p_len as u32,
            t_len: t_len as u32,
            dim: d as u32,
        };
        {
            let mut enc = dev.begin_batch()?;
            // f0_embed grads from d_cond
            if !drop_cond {
                audio.gemm_tn(
                    &mut enc,
                    b_dcond.view(),
                    b_f0_in.view(),
                    self.f0_embed_w.g.view(),
                    d,
                    rows_t,
                    2,
                    1.0,
                    1.0,
                )?;
                audio.bias_bwd(
                    &mut enc,
                    b_dcond.view(),
                    self.f0_embed_b.g.view(),
                    rows_t,
                    d,
                    1.0,
                )?;
            }
            // mu_head + f0_head + d_cond -> b_dhvar
            audio.gemm_tn(
                &mut enc,
                b_dmu.view(),
                b_hvar.view(),
                self.mu_head_w.g.view(),
                n_mel,
                rows_t,
                d,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dmu.view(),
                self.mu_head_b.g.view(),
                rows_t,
                n_mel,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_dmu.view(),
                self.mu_head_w.w.view(),
                b_dhvar.view(),
                rows_t,
                n_mel,
                d,
                1.0,
                0.0,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_df0vuv.view(),
                b_hvar.view(),
                self.f0_head_w.g.view(),
                2,
                rows_t,
                d,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_df0vuv.view(),
                self.f0_head_b.g.view(),
                rows_t,
                2,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_df0vuv.view(),
                self.f0_head_w.w.view(),
                b_dhvar.view(),
                rows_t,
                2,
                d,
                1.0,
                1.0,
            )?;
            if !drop_cond {
                audio.axpby(
                    &mut enc,
                    b_dhvar.view(),
                    b_dcond.view(),
                    b_dhvar.view(),
                    rows_t * d,
                    1.0,
                    1.0,
                )?;
            }

            audio.rmsnorm_bwd(
                &mut enc,
                var_pool.x_bufs[self.cfg.base.n_dec].view(),
                self.var_norm_w.w.view(),
                b_var_rstd.view(),
                b_dhvar.view(),
                b_dvar_pre.view(),
                self.var_norm_w.g.view(),
                rows_t,
                d,
                0.0,
                1.0,
            )?;
            AcousticMini::encode_tf_stack_bwd(
                &mut enc,
                audio,
                self.cfg.base,
                &self.var_blocks,
                var_pool,
                b_dvar_pre.view(),
                b_fmask.view(),
                batch,
                t_len,
            )?;
            // pos_proj grads & LengthReg bwd
            audio.gemm_tn(
                &mut enc,
                var_pool.b_dcur.view(),
                b_pos.view(),
                self.pos_proj_w.g.view(),
                d,
                rows_t,
                4,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                var_pool.b_dcur.view(),
                self.pos_proj_b.g.view(),
                rows_t,
                d,
                1.0,
            )?;
            audio.len_reg_bwd(
                &mut enc,
                var_pool.b_dcur.view(),
                b_starts.view(),
                b_dur.view(),
                b_dh_from_var.view(),
                lp,
            )?;

            // Duration backward -> b_dh_total
            audio.gemm_tn(
                &mut enc,
                b_dldur.view(),
                b_ds2.view(),
                self.dur_out_w.g.view(),
                1,
                rows_p,
                d,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_dldur.view(),
                self.dur_out_b.g.view(),
                rows_p,
                1,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_dldur.view(),
                self.dur_out_w.w.view(),
                b_dds2.view(),
                rows_p,
                1,
                d,
                1.0,
                0.0,
            )?;
            audio.silu_bwd(
                &mut enc,
                b_dn2.view(),
                b_dds2.view(),
                b_ddn2.view(),
                rows_p * d,
            )?;
            audio.rmsnorm_bwd(
                &mut enc,
                b_dc2.view(),
                self.dur_n2_w.w.view(),
                b_dn2_rstd.view(),
                b_ddn2.view(),
                b_ddc2.view(),
                self.dur_n2_w.g.view(),
                rows_p,
                d,
                0.0,
                1.0,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_ddc2.view(),
                b_dc2_col.view(),
                self.dur_c2_w.g.view(),
                d,
                rows_p,
                d * 3,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_ddc2.view(),
                self.dur_c2_b.g.view(),
                rows_p,
                d,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_ddc2.view(),
                self.dur_c2_w.w.view(),
                b_ddc2_col.view(),
                rows_p,
                d,
                d * 3,
                1.0,
                0.0,
            )?;
            audio.col2im_1d(&mut enc, b_ddc2_col.view(), b_dds1.view(), p_d)?;
            audio.silu_bwd(
                &mut enc,
                b_dn1.view(),
                b_dds1.view(),
                b_ddn1.view(),
                rows_p * d,
            )?;
            audio.rmsnorm_bwd(
                &mut enc,
                b_dc1.view(),
                self.dur_n1_w.w.view(),
                b_dn1_rstd.view(),
                b_ddn1.view(),
                b_ddc1.view(),
                self.dur_n1_w.g.view(),
                rows_p,
                d,
                0.0,
                1.0,
            )?;
            audio.gemm_tn(
                &mut enc,
                b_ddc1.view(),
                b_dc1_col.view(),
                self.dur_c1_w.g.view(),
                d,
                rows_p,
                d * 3,
                1.0,
                1.0,
            )?;
            audio.bias_bwd(
                &mut enc,
                b_ddc1.view(),
                self.dur_c1_b.g.view(),
                rows_p,
                d,
                1.0,
            )?;
            audio.gemm_nn(
                &mut enc,
                b_ddc1.view(),
                self.dur_c1_w.w.view(),
                b_ddc1_col.view(),
                rows_p,
                d,
                d * 3,
                1.0,
                0.0,
            )?;
            audio.col2im_1d(&mut enc, b_ddc1_col.view(), b_dh_total.view(), p_d)?;
            audio.axpby(
                &mut enc,
                b_dh_total.view(),
                b_dh_from_var.view(),
                b_dh_total.view(),
                rows_p * d,
                1.0,
                1.0,
            )?;

            // Encoder backward
            audio.rmsnorm_bwd(
                &mut enc,
                enc_pool.x_bufs[self.cfg.base.n_enc].view(),
                self.enc_norm_w.w.view(),
                b_enc_rstd.view(),
                b_dh_total.view(),
                b_denc_pre.view(),
                self.enc_norm_w.g.view(),
                rows_p,
                d,
                0.0,
                1.0,
            )?;
            AcousticMini::encode_tf_stack_bwd(
                &mut enc,
                audio,
                self.cfg.base,
                &self.enc,
                enc_pool,
                b_denc_pre.view(),
                b_pmask.view(),
                batch,
                p_len,
            )?;
            enc.commit_and_wait()?;
        }

        // Scatter embedding & domain_emb grads on host (tiny: 179*192 + 2*192 floats)
        let d_enc_in: Vec<f32> = self.enc_pool.as_ref().expect("enc_pool").b_dcur.to_vec()?;
        let d_var_in: Vec<f32> = self.var_pool.as_ref().expect("var_pool").b_dcur.to_vec()?;
        let mut g_emb = vec![0.0f32; self.cfg.base.vocab * d];
        let mut g_dom = vec![0.0f32; 2 * d];
        for b in 0..batch {
            let dm = (domains[b] as usize).min(1);
            for p in 0..p_len {
                let tok = (ids[b * p_len + p] as usize).min(self.cfg.base.vocab - 1);
                let src = &d_enc_in[(b * p_len + p) * d..(b * p_len + p + 1) * d];
                for c in 0..d {
                    g_emb[tok * d + c] += src[c];
                    g_dom[dm * d + c] += src[c];
                }
            }
            for t in 0..t_len {
                let src = &d_var_in[(b * t_len + t) * d..(b * t_len + t + 1) * d];
                for c in 0..d {
                    g_dom[dm * d + c] += src[c];
                }
            }
        }
        self.emb.g.write_slice(&g_emb)?;
        self.domain_emb.g.write_slice(&g_dom)?;

        Ok(AcousticCfmLosses {
            mu: loss_mu,
            cfm: loss_cfm,
            f0: loss_f0,
            vuv: loss_vuv,
            dur: loss_dur,
        })
    }

    /// Runs 8-step Euler Conditional Flow Matching synthesis on GPU for one utterance.
    /// If `dur_override` is `Some`, uses those frame durations (for validation/oracle);
    /// otherwise uses predicted durations. Returns `(mel_cl [T*80], f0_hz [T], dur_used)`.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_single(
        &mut self,
        dev: &B,
        audio: &SharedAudioOps<B>,
        ids: &[u32],
        domain: u32,
        dur_override: Option<&[u32]>,
        n_steps: usize,
        sigma: f32,
        temp: f32,
        cfg_scale: f32,
        seed: u64,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>)> {
        let d = self.cfg.base.dim;
        let n_mel = self.cfg.base.n_mel;
        let cd = self.cfg.cfm_dim;
        let ci = cd * 2;
        let cfm_in_ch = n_mel * 2 + d;
        let p_len = ids.len();
        let dev_f32 =
            |n: usize| dev.alloc_buffer(n.max(1) * std::mem::size_of::<f32>(), Placement::Device);

        AcousticMini::ensure_tf_pool(
            dev,
            self.cfg.base,
            self.cfg.base.n_enc,
            &mut self.enc_pool,
            1,
            p_len,
        )?;
        let b_ids = dev.buffer_from_slice(ids)?;
        let b_dom = dev.buffer_from_slice(&[domain])?;
        let b_pmask = dev.buffer_from_slice(&vec![1.0f32; p_len])?;
        let b_enc_rstd = dev_f32(p_len)?;
        let b_h = dev_f32(p_len * d)?;
        let b_dc1_col = dev_f32(p_len * d * 3)?;
        let b_dc1 = dev_f32(p_len * d)?;
        let b_dn1_rstd = dev_f32(p_len)?;
        let b_dn1 = dev_f32(p_len * d)?;
        let b_ds1 = dev_f32(p_len * d)?;
        let b_dc2_col = dev_f32(p_len * d * 3)?;
        let b_dc2 = dev_f32(p_len * d)?;
        let b_dn2_rstd = dev_f32(p_len)?;
        let b_dn2 = dev_f32(p_len * d)?;
        let b_ds2 = dev_f32(p_len * d)?;
        let b_log_dur = dev.buffer_from_slice(&vec![0.0f32; p_len])?;

        {
            let enc_pool = self.enc_pool.as_ref().expect("enc_pool");
            let mut enc = dev.begin_batch()?;
            audio.embed_dom_fwd(
                &mut enc,
                self.emb.w.view(),
                self.domain_emb.w.view(),
                b_ids.view(),
                b_dom.view(),
                enc_pool.x_bufs[0].view(),
                1,
                p_len,
                d,
            )?;
            AcousticMini::encode_tf_stack_fwd(
                &mut enc,
                audio,
                self.cfg.base,
                &self.dummy_bias,
                &self.enc,
                enc_pool,
                b_pmask.view(),
                1,
                p_len,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                enc_pool.x_bufs[self.cfg.base.n_enc].view(),
                self.enc_norm_w.w.view(),
                b_h.view(),
                b_enc_rstd.view(),
                p_len,
                d,
                1e-5,
            )?;
            let p_d = Im2Col1dParams {
                batch: 1,
                t_in: p_len as u32,
                c_in: d as u32,
                kernel_size: 3,
                stride: 1,
                pad: 1,
                dilation: 1,
                t_out: p_len as u32,
            };
            audio.im2col_1d(&mut enc, b_h.view(), b_dc1_col.view(), p_d)?;
            audio.gemm_nt(
                &mut enc,
                b_dc1_col.view(),
                self.dur_c1_w.w.view(),
                self.dur_c1_b.w.view(),
                b_dc1.view(),
                p_len,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dc1.view(),
                self.dur_n1_w.w.view(),
                b_dn1.view(),
                b_dn1_rstd.view(),
                p_len,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_dn1.view(), b_ds1.view(), p_len * d)?;
            audio.im2col_1d(&mut enc, b_ds1.view(), b_dc2_col.view(), p_d)?;
            audio.gemm_nt(
                &mut enc,
                b_dc2_col.view(),
                self.dur_c2_w.w.view(),
                self.dur_c2_b.w.view(),
                b_dc2.view(),
                p_len,
                d * 3,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                b_dc2.view(),
                self.dur_n2_w.w.view(),
                b_dn2.view(),
                b_dn2_rstd.view(),
                p_len,
                d,
                1e-5,
            )?;
            audio.silu_fwd(&mut enc, b_dn2.view(), b_ds2.view(), p_len * d)?;
            audio.gemm_nt(
                &mut enc,
                b_ds2.view(),
                self.dur_out_w.w.view(),
                self.dur_out_b.w.view(),
                b_log_dur.view(),
                p_len,
                d,
                1,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let dur_used: Vec<u32> = if let Some(ov) = dur_override {
            ov.to_vec()
        } else {
            let ld: Vec<f32> = b_log_dur.to_vec()?;
            ld.iter()
                .map(|&v| v.clamp(0.0, 4.5).exp().round().max(1.0) as u32)
                .collect()
        };

        let (t_len, idx_h, _starts_h, pos_h) = build_length_reg_tables(&dur_used, 1, p_len);
        AcousticMini::ensure_tf_pool(
            dev,
            self.cfg.base,
            self.cfg.base.n_dec,
            &mut self.var_pool,
            1,
            t_len,
        )?;
        let b_idx = dev.buffer_from_slice(&idx_h)?;
        let b_pos = dev.buffer_from_slice(&pos_h)?;
        let b_fmask = dev.buffer_from_slice(&vec![1.0f32; t_len])?;
        let b_hexp = dev_f32(t_len * d)?;
        let b_pos_out = dev_f32(t_len * d)?;
        let b_var_rstd = dev_f32(t_len)?;
        let b_hvar = dev.buffer_from_slice(&vec![0.0f32; t_len * d])?;
        let b_f0vuv = dev.buffer_from_slice(&vec![0.0f32; t_len * 2])?;
        let b_mu = dev.buffer_from_slice(&vec![0.0f32; t_len * n_mel])?;
        {
            let var_pool = self.var_pool.as_ref().expect("var_pool");
            let mut enc = dev.begin_batch()?;
            let lp = LengthRegParams {
                batch: 1,
                p_len: p_len as u32,
                t_len: t_len as u32,
                dim: d as u32,
            };
            audio.len_reg_fwd(&mut enc, b_h.view(), b_idx.view(), b_hexp.view(), lp)?;
            audio.gemm_nt(
                &mut enc,
                b_pos.view(),
                self.pos_proj_w.w.view(),
                self.pos_proj_b.w.view(),
                b_pos_out.view(),
                t_len,
                4,
                d,
                true,
                1.0,
                0.0,
            )?;
            audio.axpby(
                &mut enc,
                b_hexp.view(),
                b_pos_out.view(),
                var_pool.x_bufs[0].view(),
                t_len * d,
                1.0,
                1.0,
            )?;
            audio.add_dom(
                &mut enc,
                self.domain_emb.w.view(),
                b_dom.view(),
                var_pool.x_bufs[0].view(),
                1,
                t_len,
                d,
            )?;
            AcousticMini::encode_tf_stack_fwd(
                &mut enc,
                audio,
                self.cfg.base,
                &self.dummy_bias,
                &self.var_blocks,
                var_pool,
                b_fmask.view(),
                1,
                t_len,
            )?;
            audio.rmsnorm_fwd(
                &mut enc,
                var_pool.x_bufs[self.cfg.base.n_dec].view(),
                self.var_norm_w.w.view(),
                b_hvar.view(),
                b_var_rstd.view(),
                t_len,
                d,
                1e-5,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_hvar.view(),
                self.f0_head_w.w.view(),
                self.f0_head_b.w.view(),
                b_f0vuv.view(),
                t_len,
                d,
                2,
                true,
                1.0,
                0.0,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_hvar.view(),
                self.mu_head_w.w.view(),
                self.mu_head_b.w.view(),
                b_mu.view(),
                t_len,
                d,
                n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }

        let f0vuv_h: Vec<f32> = b_f0vuv.to_vec()?;
        let mu_h: Vec<f32> = b_mu.to_vec()?;
        let hvar_h: Vec<f32> = b_hvar.to_vec()?;
        let mut f0_in = vec![0.0f32; t_len * 2];
        let mut lf0 = vec![0.0f32; t_len];
        let mut vuv_p = vec![0.0f32; t_len];
        for i in 0..t_len {
            lf0[i] = f0vuv_h[i * 2];
            let z = f0vuv_h[i * 2 + 1];
            vuv_p[i] = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            };
            f0_in[i * 2] = lf0[i];
            f0_in[i * 2 + 1] = vuv_p[i];
        }
        let f0_hz = denorm_f0_host(&lf0, &vuv_p, 0.45);
        let b_f0_in = dev.buffer_from_slice(&f0_in)?;
        let b_f0_emb = dev.buffer_from_slice(&vec![0.0f32; t_len * d])?;
        {
            let mut enc = dev.begin_batch()?;
            audio.gemm_nt(
                &mut enc,
                b_f0_in.view(),
                self.f0_embed_w.w.view(),
                self.f0_embed_b.w.view(),
                b_f0_emb.view(),
                t_len,
                2,
                d,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;
        }
        let f0_emb_h: Vec<f32> = b_f0_emb.to_vec()?;
        let cond_h: Vec<f32> = hvar_h
            .iter()
            .zip(f0_emb_h.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        // Euler CFM sampling (batch = 2 when cfg_scale > 1.0 so cond & uncond run in ONE GPU pass!)
        let use_cfg = cfg_scale > 1.0;
        let b_s = if use_cfg { 2 } else { 1 };
        let rows_s = b_s * t_len;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut x_mel = vec![0.0f32; t_len * n_mel];
        for i in 0..x_mel.len() {
            let u1: f32 = rng.random_range(1e-6f32..1.0f32);
            let u2: f32 = rng.random_range(0.0f32..1.0f32);
            let n = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            x_mel[i] = mu_h[i] + sigma * temp * n;
        }

        let mut b_cin = dev.buffer_from_slice(&vec![0.0f32; rows_s * cfm_in_ch])?;
        let mut b_tsin = dev.buffer_from_slice(&vec![0.0f32; b_s * 64])?;
        let b_t0 = dev_f32(b_s * cd)?;
        let b_ts = dev_f32(b_s * cd)?;
        let b_temb = dev_f32(b_s * cd)?;
        let b_tsilu = dev_f32(b_s * cd)?;
        let b_cin_col = dev_f32(rows_s * cfm_in_ch * 3)?;
        let b_xa = dev_f32(rows_s * cd)?;
        let b_xb = dev_f32(rows_s * cd)?;
        let b_ada = dev_f32(b_s * 3 * cd)?;
        let b_dw = dev_f32(rows_s * cd)?;
        let b_lnm = dev_f32(rows_s)?;
        let b_lnr = dev_f32(rows_s)?;
        let b_ln = dev_f32(rows_s * cd)?;
        let b_mod = dev_f32(rows_s * cd)?;
        let b_pw1 = dev_f32(rows_s * ci)?;
        let b_gelu = dev_f32(rows_s * ci)?;
        let b_pw2 = dev_f32(rows_s * cd)?;
        let b_cn_out = dev_f32(rows_s * cd)?;
        let b_vel = dev.buffer_from_slice(&vec![0.0f32; rows_s * n_mel])?;

        let p_cin = Im2Col1dParams {
            batch: b_s as u32,
            t_in: t_len as u32,
            c_in: cfm_in_ch as u32,
            kernel_size: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
            t_out: t_len as u32,
        };
        let p_dw = Conv1dDwParams {
            batch: b_s as u32,
            t_len: t_len as u32,
            channels: cd as u32,
            kernel_size: 7,
            pad: 3,
            has_bias: 1,
            beta: 0.0,
            _pad0: 0,
        };
        let dt = 1.0 / n_steps.max(1) as f32;
        let mut cin_buf = vec![0.0f32; rows_s * cfm_in_ch];

        for step in 0..n_steps {
            let tv = (step as f32 + 0.5) * dt;
            let t_arr = vec![tv; b_s];
            b_tsin.write_slice(&sin_time_embed_host(&t_arr))?;
            for bi in 0..b_s {
                for t in 0..t_len {
                    let r = bi * t_len + t;
                    let dst = &mut cin_buf[r * cfm_in_ch..(r + 1) * cfm_in_ch];
                    dst[..n_mel].copy_from_slice(&x_mel[t * n_mel..(t + 1) * n_mel]);
                    dst[n_mel..n_mel * 2].copy_from_slice(&mu_h[t * n_mel..(t + 1) * n_mel]);
                    if bi == 0 {
                        dst[n_mel * 2..].copy_from_slice(&cond_h[t * d..(t + 1) * d]);
                    } else {
                        dst[n_mel * 2..].fill(0.0);
                    }
                }
            }
            b_cin.write_slice(&cin_buf)?;

            let mut enc = dev.begin_batch()?;
            audio.gemm_nt(
                &mut enc,
                b_tsin.view(),
                self.t_mlp0_w.w.view(),
                self.t_mlp0_b.w.view(),
                b_t0.view(),
                b_s,
                64,
                cd,
                true,
                1.0,
                0.0,
            )?;
            audio.silu_fwd(&mut enc, b_t0.view(), b_ts.view(), b_s * cd)?;
            audio.gemm_nt(
                &mut enc,
                b_ts.view(),
                self.t_mlp2_w.w.view(),
                self.t_mlp2_b.w.view(),
                b_temb.view(),
                b_s,
                cd,
                cd,
                true,
                1.0,
                0.0,
            )?;
            audio.silu_fwd(&mut enc, b_temb.view(), b_tsilu.view(), b_s * cd)?;
            audio.im2col_1d(&mut enc, b_cin.view(), b_cin_col.view(), p_cin)?;
            audio.gemm_nt(
                &mut enc,
                b_cin_col.view(),
                self.cfm_in_w.w.view(),
                self.cfm_in_b.w.view(),
                b_xa.view(),
                rows_s,
                cfm_in_ch * 3,
                cd,
                true,
                1.0,
                0.0,
            )?;

            for (i, blk) in self.cfm_blocks.iter().enumerate() {
                let (x_in, x_out) = if i % 2 == 0 {
                    (b_xa.view(), b_xb.view())
                } else {
                    (b_xb.view(), b_xa.view())
                };
                audio.gemm_nt(
                    &mut enc,
                    b_tsilu.view(),
                    blk.ada_w.w.view(),
                    blk.ada_b.w.view(),
                    b_ada.view(),
                    b_s,
                    cd,
                    3 * cd,
                    true,
                    1.0,
                    0.0,
                )?;
                audio.conv1d_dw_fwd(
                    &mut enc,
                    x_in,
                    blk.dw_w.w.view(),
                    blk.dw_b.w.view(),
                    b_dw.view(),
                    p_dw,
                )?;
                audio.layernorm_fwd(
                    &mut enc,
                    b_dw.view(),
                    blk.norm_w.w.view(),
                    blk.norm_b.w.view(),
                    b_ln.view(),
                    b_lnm.view(),
                    b_lnr.view(),
                    rows_s,
                    cd,
                    1e-6,
                )?;
                audio.ada_mod_fwd(
                    &mut enc,
                    b_ln.view(),
                    b_ada.view(),
                    b_mod.view(),
                    b_s,
                    t_len,
                    cd,
                )?;
                audio.gemm_nt_gelu(
                    &mut enc,
                    b_mod.view(),
                    blk.pw1_w.w.view(),
                    blk.pw1_b.w.view(),
                    b_pw1.view(),
                    b_gelu.view(),
                    rows_s,
                    cd,
                    ci,
                )?;
                audio.gemm_nt(
                    &mut enc,
                    b_gelu.view(),
                    blk.pw2_w.w.view(),
                    blk.pw2_b.w.view(),
                    b_pw2.view(),
                    rows_s,
                    ci,
                    cd,
                    true,
                    1.0,
                    0.0,
                )?;
                audio.ada_gate_res_fwd(
                    &mut enc,
                    x_in,
                    b_pw2.view(),
                    b_ada.view(),
                    x_out,
                    b_s,
                    t_len,
                    cd,
                )?;
            }
            let last_x = if self.cfg.cfm_blocks.is_multiple_of(2) {
                b_xa.view()
            } else {
                b_xb.view()
            };
            audio.layernorm_fwd(
                &mut enc,
                last_x,
                self.cfm_norm_w.w.view(),
                self.cfm_norm_b.w.view(),
                b_cn_out.view(),
                b_lnm.view(),
                b_lnr.view(),
                rows_s,
                cd,
                1e-6,
            )?;
            audio.gemm_nt(
                &mut enc,
                b_cn_out.view(),
                self.cfm_out_w.w.view(),
                self.cfm_out_b.w.view(),
                b_vel.view(),
                rows_s,
                cd,
                n_mel,
                true,
                1.0,
                0.0,
            )?;
            enc.commit_and_wait()?;

            let vel: Vec<f32> = b_vel.to_vec()?;
            let stride_b = t_len * n_mel;
            for i in 0..stride_b {
                let v = if use_cfg {
                    vel[stride_b + i] + cfg_scale * (vel[i] - vel[stride_b + i])
                } else {
                    vel[i]
                };
                x_mel[i] += dt * v;
            }
        }
        Ok((x_mel, f0_hz, dur_used))
    }
}

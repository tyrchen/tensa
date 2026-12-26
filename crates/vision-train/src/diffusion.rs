//! 2D Diffusion (`DiT` / `UNet`, Rectified Flow Matching & DDPM), Conv VAE + PatchGAN
//! alternating G/D training, ResNet classification, and CLIP contrastive learning
//! (`clade:DES-497`, M4-PR2).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensa_autograd::{Conv2dConfig, Variable, adaptive_avg_pool2d};
use tensa_nn::{
    Conv2d, ConvTranspose2d, DiTBlock, Embedding, LayerNorm, Linear, Module, Parameter,
    ResNetBlock, UNetBlock, join_prefix,
};
use tensa_optim::{
    Optimizer, gan_hinge_d_loss, gan_hinge_g_loss, info_nce_loss, l1_loss, mse_loss,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::error::{Result, VisionTrainError};

/// Computes sinusoidal diffusion timestep embeddings `[B, dim]` for timesteps `t` in `[0, 1]`
/// (scaled by `1000.0`).
///
/// # Errors
/// Propagates device transfer errors.
pub fn sinusoidal_timestep_embedding<B: PrimBackend>(
    dev: &Device<B>,
    t: &[f32],
    dim: usize,
) -> Result<Tensor<B>> {
    let half = dim / 2;
    let mut out = vec![0.0_f32; t.len() * dim];
    for (bi, &tv) in t.iter().enumerate() {
        let ts = tv * 1000.0;
        for i in 0..half {
            let freq = (-((i as f32) / (half.max(1) as f32)) * (10_000.0_f32).ln()).exp();
            let angle = ts * freq;
            out[bi * dim + i] = angle.sin();
            out[bi * dim + half + i] = angle.cos();
        }
    }
    Ok(Tensor::from_slice_f32(dev, &out, [t.len(), dim])?)
}

/// Rectified Flow Matching training objective (`x_t = (1 - t) * x_clean + t * noise`, target
/// velocity `v* = noise - x_clean`).
///
/// # Errors
/// Propagates shape/execution errors.
pub fn flow_matching_loss<B: PrimBackend>(
    x_clean: &Tensor<B>,
    noise: &Tensor<B>,
    t_broadcast: &Tensor<B>,
    predict_velocity: impl FnOnce(&Variable<B>) -> Result<Variable<B>>,
) -> Result<Variable<B>> {
    let one_minus_t = t_broadcast.affine(-1.0, 1.0)?;
    let x_t = x_clean.mul(&one_minus_t)?.add(&noise.mul(t_broadcast)?)?;
    let target_v = noise.sub(x_clean)?;
    let pred_v = predict_velocity(&Variable::constant(x_t))?;
    Ok(mse_loss(&pred_v, &Variable::constant(target_v))?)
}

/// DDPM epsilon-prediction objective (`x_t = sqrt(alpha_bar) * x_clean + sqrt(1 - alpha_bar) *
/// noise`).
///
/// # Errors
/// Propagates shape/execution errors.
pub fn ddpm_epsilon_loss<B: PrimBackend>(
    x_clean: &Tensor<B>,
    noise: &Tensor<B>,
    alpha_bar_broadcast: &Tensor<B>,
    predict_eps: impl FnOnce(&Variable<B>) -> Result<Variable<B>>,
) -> Result<Variable<B>> {
    let sqrt_ab = alpha_bar_broadcast.sqrt()?;
    let sqrt_one_minus_ab = alpha_bar_broadcast
        .affine(-1.0, 1.0)?
        .clamp(1e-6, 1.0)?
        .sqrt()?;
    let x_t = x_clean
        .mul(&sqrt_ab)?
        .add(&noise.mul(&sqrt_one_minus_ab)?)?;
    let pred_eps = predict_eps(&Variable::constant(x_t))?;
    Ok(mse_loss(&pred_eps, &Variable::constant(noise.clone()))?)
}

// ================================================================================================
// 1. 2D Diffusion Transformer (DiT)
// ================================================================================================

/// Configuration for [`DiTModel`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiTConfig {
    /// Input image channels.
    pub in_channels: usize,
    /// Input spatial height/width (square image `image_size x image_size`).
    pub image_size: usize,
    /// Patch size dividing `image_size`.
    pub patch_size: usize,
    /// Hidden transformer dimension.
    pub hidden_size: usize,
    /// Number of [`DiTBlock`] layers.
    pub depth: usize,
    /// Number of self-attention heads.
    pub num_heads: usize,
    /// MLP hidden dimension.
    pub mlp_dim: usize,
}

/// Full 2D Diffusion Transformer (`PatchEmbed -> PosEmb -> N x DiTBlock(adaLN-Zero) -> Unpatchify`)
/// supporting both Rectified Flow Matching and DDPM training + EMA shadow weights.
#[derive(Debug, Clone)]
pub struct DiTModel<B: PrimBackend> {
    /// Configuration.
    pub cfg: DiTConfig,
    /// Strided Conv2d patchifier `[hidden_size, in_channels, patch, patch]`.
    pub patch_embed: Conv2d<B>,
    /// Learnable 2D patch positional embedding `[1, num_patches, hidden_size]`.
    pub pos_embed: Parameter<B>,
    /// Timestep conditioning MLP (`t_emb -> SiLU -> hidden_size`).
    pub time_fc1: Linear<B>,
    /// Second timestep MLP layer.
    pub time_fc2: Linear<B>,
    /// Stack of adaLN-Zero DiT blocks.
    pub blocks: Vec<DiTBlock<B>>,
    /// Final LayerNorm before unpatchification.
    pub final_norm: LayerNorm<B>,
    /// Linear unpatchify projection `[in_channels * patch * patch, hidden_size]`.
    pub unpatch_head: Linear<B>,
}

impl<B: PrimBackend> DiTModel<B> {
    /// Initializes a [`DiTModel`] on `dev`.
    ///
    /// # Errors
    /// Returns [`VisionTrainError::InvalidConfig`] if `image_size` is not divisible by
    /// `patch_size`.
    pub fn new(dev: &Device<B>, cfg: DiTConfig) -> Result<Self> {
        if cfg.in_channels == 0
            || cfg.image_size == 0
            || cfg.patch_size == 0
            || !cfg.image_size.is_multiple_of(cfg.patch_size)
        {
            return Err(VisionTrainError::InvalidConfig(format!(
                "in_channels={} and image_size={} must be non-zero with image_size divisible by \
                 patch_size={}",
                cfg.in_channels, cfg.image_size, cfg.patch_size
            )));
        }
        let grid = cfg.image_size / cfg.patch_size;
        let num_patches = grid * grid;
        let patch_cfg = Conv2dConfig {
            stride: (cfg.patch_size, cfg.patch_size),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
        };
        let patch_embed = Conv2d::new(
            dev,
            cfg.in_channels,
            cfg.hidden_size,
            (cfg.patch_size, cfg.patch_size),
            patch_cfg,
            true,
        )?;
        let pos_embed = Parameter::new(Tensor::randn_scaled(
            dev,
            [1, num_patches, cfg.hidden_size],
            0.0,
            0.02,
        )?);
        let time_fc1 = Linear::new(dev, cfg.hidden_size, cfg.hidden_size, true)?;
        let time_fc2 = Linear::new(dev, cfg.hidden_size, cfg.hidden_size, true)?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for _ in 0..cfg.depth {
            blocks.push(DiTBlock::new(
                dev,
                cfg.hidden_size,
                cfg.num_heads,
                cfg.mlp_dim,
            )?);
        }
        let final_norm = LayerNorm::new(dev, cfg.hidden_size, 1e-6)?;
        let unpatch_head = Linear::new(
            dev,
            cfg.hidden_size,
            cfg.in_channels * cfg.patch_size * cfg.patch_size,
            true,
        )?;
        Ok(Self {
            cfg,
            patch_embed,
            pos_embed,
            time_fc1,
            time_fc2,
            blocks,
            final_norm,
            unpatch_head,
        })
    }

    /// Forward pass (`x: [B, C, H, W]`, `t_emb: [B, hidden_size]`) -> predicted velocity/noise
    /// `[B, C, H, W]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>, t_emb: &Variable<B>) -> Result<Variable<B>> {
        if x.dims().len() != 4 {
            return Err(VisionTrainError::InvalidConfig(format!(
                "DiTModel::forward expects 4D input [B, C, H, W], got {:?}",
                x.dims()
            )));
        }
        let (b, c, _h, _w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
        let g = self.cfg.image_size / self.cfg.patch_size;
        let p = self.cfg.patch_size;
        let d = self.cfg.hidden_size;

        // Direct zero-roundtrip PatchEmbed: `[B, C, H, W]` -> `[B, G*G, C*P*P] @ W^T + b` ->
        // `[B, G*G, D]` (100% mathematically equivalent to stride-P Conv2d without `[B, D, G, G]`
        // <-> `[B, G*G, D]` transpose copies).
        let patches = x
            .reshape([b, c, g, p, g, p])?
            .permute(&[0, 2, 4, 1, 3, 5])?
            .reshape([b, g * g, c * p * p])?;
        let w2d = self.patch_embed.weight.var().reshape([d, c * p * p])?;
        let bias_var = self.patch_embed.bias.as_ref().map(Parameter::var);
        let mut tok = patches
            .linear(&w2d, bias_var.as_ref())?
            .add(&self.pos_embed.var())?;

        let cond = self
            .time_fc2
            .forward(&self.time_fc1.forward(t_emb)?.silu()?)?;
        for blk in &self.blocks {
            tok = blk.forward(&tok, &cond)?;
        }
        let out_patches = self.unpatch_head.forward(&self.final_norm.forward(&tok)?)?;
        // [B, G, G, C, P, P] -> permute(0, 3, 1, 4, 2, 5) -> [B, C, G*P, G*P]
        let reshaped = out_patches
            .reshape([b, g, g, c, p, p])?
            .permute(&[0, 3, 1, 4, 2, 5])?
            .reshape([b, c, g * p, g * p])?;
        Ok(reshaped)
    }
}

impl<B: PrimBackend> Module<B> for DiTModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.patch_embed
            .named_parameters(&join_prefix(prefix, "patch_embed"), out);
        out.insert(join_prefix(prefix, "pos_embed"), self.pos_embed.clone());
        self.time_fc1
            .named_parameters(&join_prefix(prefix, "time_fc1"), out);
        self.time_fc2
            .named_parameters(&join_prefix(prefix, "time_fc2"), out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("blocks.{i}")), out);
        }
        self.final_norm
            .named_parameters(&join_prefix(prefix, "final_norm"), out);
        self.unpatch_head
            .named_parameters(&join_prefix(prefix, "unpatch_head"), out);
    }
}

// ================================================================================================
// 2. 2D Diffusion UNet (Down -> Bottleneck -> Up + Skip Concat)
// ================================================================================================

/// Time-conditioned 2D Diffusion UNet with strided downsampling, bottleneck residual block,
/// transposed-convolution upsampling, and skip-connection concatenation.
#[derive(Debug, Clone)]
pub struct DiffusionUNet<B: PrimBackend> {
    /// Input stem Conv2d.
    pub in_conv: Conv2d<B>,
    /// Encoder residual block.
    pub down_block: UNetBlock<B>,
    /// 2x spatial downsampling Conv2d.
    pub downsample: Conv2d<B>,
    /// Bottleneck residual block.
    pub mid_block: UNetBlock<B>,
    /// 2x spatial upsampling ConvTranspose2d.
    pub upsample: ConvTranspose2d<B>,
    /// Decoder residual block accepting concatenated `[up, skip]`.
    pub up_block: UNetBlock<B>,
    /// Output projection Conv2d.
    pub out_conv: Conv2d<B>,
}

impl<B: PrimBackend> DiffusionUNet<B> {
    /// Creates a 2-level 2D [`DiffusionUNet`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        in_channels: usize,
        base_channels: usize,
        t_dim: usize,
    ) -> Result<Self> {
        let cfg3 = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let cfg_down = Conv2dConfig {
            stride: (2, 2),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let cfg_up = Conv2dConfig {
            stride: (2, 2),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
        };
        let c2 = base_channels * 2;
        Ok(Self {
            in_conv: Conv2d::new(dev, in_channels, base_channels, (3, 3), cfg3, true)?,
            down_block: UNetBlock::new(dev, base_channels, base_channels, t_dim, 4)?,
            downsample: Conv2d::new(dev, base_channels, c2, (3, 3), cfg_down, true)?,
            mid_block: UNetBlock::new(dev, c2, c2, t_dim, 4)?,
            upsample: ConvTranspose2d::new(dev, c2, base_channels, (2, 2), cfg_up, (0, 0), true)?,
            up_block: UNetBlock::new(dev, base_channels * 2, base_channels, t_dim, 4)?,
            out_conv: Conv2d::new(dev, base_channels, in_channels, (3, 3), cfg3, true)?,
        })
    }

    /// Forward pass (`x: [B, C, H, W]` with even `H, W`, `t_emb: [B, t_dim]`).
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>, t_emb: &Variable<B>) -> Result<Variable<B>> {
        let h0 = self.in_conv.forward(x)?;
        let skip = self.down_block.forward(&h0, t_emb)?;
        let d1 = self.downsample.forward(&skip)?;
        let mid = self.mid_block.forward(&d1, t_emb)?;
        let up = self.upsample.forward(&mid)?;
        let cat = Variable::cat(&[&up, &skip], 1)?;
        let dec = self.up_block.forward(&cat, t_emb)?;
        Ok(self.out_conv.forward(&dec)?)
    }
}

impl<B: PrimBackend> Module<B> for DiffusionUNet<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.in_conv
            .named_parameters(&join_prefix(prefix, "in_conv"), out);
        self.down_block
            .named_parameters(&join_prefix(prefix, "down_block"), out);
        self.downsample
            .named_parameters(&join_prefix(prefix, "downsample"), out);
        self.mid_block
            .named_parameters(&join_prefix(prefix, "mid_block"), out);
        self.upsample
            .named_parameters(&join_prefix(prefix, "upsample"), out);
        self.up_block
            .named_parameters(&join_prefix(prefix, "up_block"), out);
        self.out_conv
            .named_parameters(&join_prefix(prefix, "out_conv"), out);
    }
}

// ================================================================================================
// 3. 2D Convolutional VAE + PatchGAN Discriminator (Alternating G/D Training)
// ================================================================================================

/// 2D Convolutional Variational Autoencoder with diagonal Gaussian latent bottleneck.
#[derive(Debug, Clone)]
pub struct ConvVae<B: PrimBackend> {
    /// Encoder strided downsampling conv.
    pub enc_conv: Conv2d<B>,
    /// Encoder residual refinement.
    pub enc_res: ResNetBlock<B>,
    /// Latent mean projection.
    pub to_mu: Conv2d<B>,
    /// Latent log-variance projection.
    pub to_logvar: Conv2d<B>,
    /// Latent-to-decoder channel projection.
    pub from_z: Conv2d<B>,
    /// Decoder upsampling transposed conv.
    pub dec_up: ConvTranspose2d<B>,
    /// Final RGB/channel output conv.
    pub dec_out: Conv2d<B>,
}

impl<B: PrimBackend> ConvVae<B> {
    /// Creates a 2x-downsampling 2D [`ConvVae`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        in_channels: usize,
        hidden_channels: usize,
        latent_channels: usize,
    ) -> Result<Self> {
        let cfg_down = Conv2dConfig {
            stride: (2, 2),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let cfg_up = Conv2dConfig {
            stride: (2, 2),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
        };
        let cfg3 = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        Ok(Self {
            enc_conv: Conv2d::new(dev, in_channels, hidden_channels, (3, 3), cfg_down, true)?,
            enc_res: ResNetBlock::new(dev, hidden_channels, hidden_channels, 4)?,
            to_mu: Conv2d::new(
                dev,
                hidden_channels,
                latent_channels,
                (1, 1),
                Conv2dConfig::default(),
                true,
            )?,
            to_logvar: Conv2d::new(
                dev,
                hidden_channels,
                latent_channels,
                (1, 1),
                Conv2dConfig::default(),
                true,
            )?,
            from_z: Conv2d::new(
                dev,
                latent_channels,
                hidden_channels,
                (1, 1),
                Conv2dConfig::default(),
                true,
            )?,
            dec_up: ConvTranspose2d::new(
                dev,
                hidden_channels,
                hidden_channels,
                (2, 2),
                cfg_up,
                (0, 0),
                true,
            )?,
            dec_out: Conv2d::new(dev, hidden_channels, in_channels, (3, 3), cfg3, true)?,
        })
    }

    /// Forward pass returning `(recon, mu, logvar)`.
    ///
    /// # Errors
    /// Propagates shape/RNG/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<(Variable<B>, Variable<B>, Variable<B>)> {
        let h = self.enc_res.forward(&self.enc_conv.forward(x)?.silu()?)?;
        let mu = self.to_mu.forward(&h)?;
        let logvar = self.to_logvar.forward(&h)?.clamp(-6.0, 6.0)?;
        let eps = Variable::constant(Tensor::randn(x.device(), mu.shape().clone())?);
        let std = logvar.mul_scalar(0.5)?.exp()?;
        let z = mu.add(&std.mul(&eps)?)?;
        let dec = self
            .dec_up
            .forward(&self.from_z.forward(&z)?.silu()?)?
            .silu()?;
        let recon = self.dec_out.forward(&dec)?;
        Ok((recon, mu, logvar))
    }
}

impl<B: PrimBackend> Module<B> for ConvVae<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.enc_conv
            .named_parameters(&join_prefix(prefix, "enc_conv"), out);
        self.enc_res
            .named_parameters(&join_prefix(prefix, "enc_res"), out);
        self.to_mu
            .named_parameters(&join_prefix(prefix, "to_mu"), out);
        self.to_logvar
            .named_parameters(&join_prefix(prefix, "to_logvar"), out);
        self.from_z
            .named_parameters(&join_prefix(prefix, "from_z"), out);
        self.dec_up
            .named_parameters(&join_prefix(prefix, "dec_up"), out);
        self.dec_out
            .named_parameters(&join_prefix(prefix, "dec_out"), out);
    }
}

/// PatchGAN 2D Discriminator outputting per-patch real/fake logits `[B, 1, H', W']`.
#[derive(Debug, Clone)]
pub struct PatchGanDiscriminator<B: PrimBackend> {
    /// First downsampling conv.
    pub conv1: Conv2d<B>,
    /// Second downsampling conv.
    pub conv2: Conv2d<B>,
    /// Patch score head.
    pub head: Conv2d<B>,
}

impl<B: PrimBackend> PatchGanDiscriminator<B> {
    /// Creates a 2D [`PatchGanDiscriminator`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, in_channels: usize, hidden_channels: usize) -> Result<Self> {
        let cfg_down = Conv2dConfig {
            stride: (2, 2),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        Ok(Self {
            conv1: Conv2d::new(dev, in_channels, hidden_channels, (3, 3), cfg_down, true)?,
            conv2: Conv2d::new(
                dev,
                hidden_channels,
                hidden_channels * 2,
                (3, 3),
                cfg_down,
                true,
            )?,
            head: Conv2d::new(
                dev,
                hidden_channels * 2,
                1,
                (1, 1),
                Conv2dConfig::default(),
                true,
            )?,
        })
    }

    /// Forward pass producing `[B, 1, H', W']` patch logits.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h1 = self.conv1.forward(x)?.leaky_relu(0.2)?;
        let h2 = self.conv2.forward(&h1)?.leaky_relu(0.2)?;
        Ok(self.head.forward(&h2)?)
    }
}

impl<B: PrimBackend> Module<B> for PatchGanDiscriminator<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.conv1
            .named_parameters(&join_prefix(prefix, "conv1"), out);
        self.conv2
            .named_parameters(&join_prefix(prefix, "conv2"), out);
        self.head
            .named_parameters(&join_prefix(prefix, "head"), out);
    }
}

/// Computes VAE L1 reconstruction loss + `kl_weight * KL(q(z|x) || N(0, I))`.
///
/// # Errors
/// Propagates execution errors.
pub fn vae_reconstruction_kl_loss<B: PrimBackend>(
    recon: &Variable<B>,
    target: &Variable<B>,
    mu: &Variable<B>,
    logvar: &Variable<B>,
    kl_weight: f32,
) -> Result<Variable<B>> {
    let rec = l1_loss(recon, target)?;
    // KL = -0.5 * mean(1 + logvar - mu^2 - exp(logvar))
    let kl = logvar
        .add_scalar(1.0)?
        .sub(&mu.square()?)?
        .sub(&logvar.exp()?)?
        .mean_all()?
        .mul_scalar(-0.5 * kl_weight)?;
    Ok(rec.add(&kl)?)
}

/// Metrics returned by one alternating VAE-GAN step.
#[derive(Debug, Clone, Copy)]
pub struct VaeGanStepStats {
    /// Discriminator Hinge loss.
    pub d_loss: f32,
    /// Combined VAE reconstruction + KL + GAN Generator loss.
    pub g_loss: f32,
    /// Pure reconstruction L1 loss.
    pub recon_l1: f32,
}

/// Executes one alternating **PatchGAN Discriminator -> VAE Generator** update step.
///
/// # Errors
/// Propagates forward/backward/optimizer errors.
pub fn vae_gan_alternating_step<B, OG, OD>(
    vae: &ConvVae<B>,
    disc: &PatchGanDiscriminator<B>,
    opt_g: &mut OG,
    opt_d: &mut OD,
    real_images: &Tensor<B>,
    kl_weight: f32,
    adv_weight: f32,
) -> Result<VaeGanStepStats>
where
    B: PrimBackend,
    OG: Optimizer<B>,
    OD: Optimizer<B>,
{
    let x_real = Variable::constant(real_images.clone());

    // Phase 1: Discriminator update on detached fake reconstructions
    opt_d.zero_grad();
    let (recon_for_d, _, _) = vae.forward(&x_real)?;
    let d_real = disc.forward(&x_real)?;
    let d_fake = disc.forward(&recon_for_d.detach())?;
    let d_loss = gan_hinge_d_loss(&d_real, &d_fake)?;
    let d_val = d_loss.data().item_f32()?;
    d_loss.backward()?;
    opt_d.step()?;

    // Phase 2: VAE Generator update (L1 + KL + adversarial Hinge G loss)
    opt_g.zero_grad();
    let (recon, mu, logvar) = vae.forward(&x_real)?;
    let rec_l1_var = l1_loss(&recon, &x_real)?;
    let recon_l1 = rec_l1_var.data().item_f32()?;
    let rec_kl = vae_reconstruction_kl_loss(&recon, &x_real, &mu, &logvar, kl_weight)?;
    let g_adv = gan_hinge_g_loss(&disc.forward(&recon)?)?.mul_scalar(adv_weight)?;
    let g_loss = rec_kl.add(&g_adv)?;
    let g_val = g_loss.data().item_f32()?;
    g_loss.backward()?;
    opt_g.step()?;
    opt_d.zero_grad();

    Ok(VaeGanStepStats {
        d_loss: d_val,
        g_loss: g_val,
        recon_l1,
    })
}

// ================================================================================================
// 4. ResNet Image Classifier & CLIP Contrastive Dual-Encoder
// ================================================================================================

/// 2D ResNet classifier (`Conv2d stem -> ResNetBlock stack -> AdaptiveAvgPool2d(1,1) -> Linear`).
#[derive(Debug, Clone)]
pub struct ResNetClassifier<B: PrimBackend> {
    /// Input stem conv.
    pub stem: Conv2d<B>,
    /// Residual backbone blocks.
    pub blocks: Vec<ResNetBlock<B>>,
    /// Classification head.
    pub head: Linear<B>,
}

impl<B: PrimBackend> ResNetClassifier<B> {
    /// Creates a [`ResNetClassifier`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        in_channels: usize,
        width: usize,
        num_blocks: usize,
        num_classes: usize,
    ) -> Result<Self> {
        let cfg3 = Conv2dConfig {
            stride: (1, 1),
            padding: (1, 1),
            dilation: (1, 1),
            groups: 1,
        };
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            blocks.push(ResNetBlock::new(dev, width, width, 4)?);
        }
        Ok(Self {
            stem: Conv2d::new(dev, in_channels, width, (3, 3), cfg3, true)?,
            blocks,
            head: Linear::new(dev, width, num_classes, true)?,
        })
    }

    /// Forward pass (`images: [B, C, H, W] -> [B, num_classes]`).
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward(&self, images: &Variable<B>) -> Result<Variable<B>> {
        let mut h = self.stem.forward(images)?.silu()?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        let pooled = adaptive_avg_pool2d(&h, (1, 1))?.flatten(1, -1)?;
        Ok(self.head.forward(&pooled)?)
    }
}

impl<B: PrimBackend> Module<B> for ResNetClassifier<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.stem
            .named_parameters(&join_prefix(prefix, "stem"), out);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.named_parameters(&join_prefix(prefix, &format!("blocks.{i}")), out);
        }
        self.head
            .named_parameters(&join_prefix(prefix, "head"), out);
    }
}

/// Dual-encoder CLIP image-text contrastive model trained with symmetric [`info_nce_loss`].
#[derive(Debug, Clone)]
pub struct ClipContrastiveModel<B: PrimBackend> {
    /// Vision encoder stem + projection.
    pub vision_encoder: ResNetClassifier<B>,
    /// Text token embedding table.
    pub text_embed: Embedding<B>,
    /// Text projection head.
    pub text_proj: Linear<B>,
}

impl<B: PrimBackend> ClipContrastiveModel<B> {
    /// Creates a [`ClipContrastiveModel`] projecting both images and text into `embed_dim`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(
        dev: &Device<B>,
        in_channels: usize,
        vision_width: usize,
        vocab_size: usize,
        text_width: usize,
        embed_dim: usize,
    ) -> Result<Self> {
        Ok(Self {
            vision_encoder: ResNetClassifier::new(dev, in_channels, vision_width, 1, embed_dim)?,
            text_embed: Embedding::new(dev, vocab_size, text_width)?,
            text_proj: Linear::new(dev, text_width, embed_dim, false)?,
        })
    }

    /// Computes symmetric CLIP InfoNCE contrastive loss for paired `(images, token_ids)`.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn contrastive_loss(
        &self,
        images: &Variable<B>,
        token_ids: &Tensor<B>,
        temperature: f32,
    ) -> Result<Variable<B>> {
        let img_emb = self.vision_encoder.forward(images)?;
        let txt_tok = self.text_embed.forward(token_ids)?;
        let txt_pooled = txt_tok.mean_dim(1, false)?;
        let txt_emb = self.text_proj.forward(&txt_pooled)?;
        Ok(info_nce_loss(&img_emb, &txt_emb, temperature)?)
    }
}

impl<B: PrimBackend> Module<B> for ClipContrastiveModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.vision_encoder
            .named_parameters(&join_prefix(prefix, "vision_encoder"), out);
        self.text_embed
            .named_parameters(&join_prefix(prefix, "text_embed"), out);
        self.text_proj
            .named_parameters(&join_prefix(prefix, "text_proj"), out);
    }
}

//! Multimodal Vision-Language Model (VLM) joint training (`Vision Tower -> MLP Projector ->
//! Causal LLM`) (`clade:DES-497`, M4-PR2).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tensa_autograd::{Conv2dConfig, Variable};
use tensa_nn::{
    Conv2d, Embedding, LayerNorm, Linear, Module, Parameter, RmsNorm, TransformerBlock, join_prefix,
};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::error::{Result, VisionTrainError};

/// Configuration for [`VlmJointModel`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VlmConfig {
    /// Input image channels.
    pub image_channels: usize,
    /// Square image size.
    pub image_size: usize,
    /// Vision patch size dividing `image_size`.
    pub patch_size: usize,
    /// Vision encoder hidden dimension.
    pub vision_dim: usize,
    /// Vision encoder attention heads.
    pub vision_heads: usize,
    /// Language model vocabulary size.
    pub vocab_size: usize,
    /// Language model hidden dimension.
    pub llm_dim: usize,
    /// Language model query heads.
    pub llm_heads: usize,
    /// Language model decoder depth.
    pub llm_layers: usize,
}

/// Joint Vision-Language Model combining a ViT Vision Tower, a 2-layer GELU Multimodal Projector,
/// and a Causal Transformer Decoder LM for end-to-end multimodal SFT.
#[derive(Debug, Clone)]
pub struct VlmJointModel<B: PrimBackend> {
    /// Configuration.
    pub cfg: VlmConfig,
    /// Vision patch embedding Conv2d.
    pub vision_patch: Conv2d<B>,
    /// Vision positional embedding `[1, num_patches, vision_dim]`.
    pub vision_pos: Parameter<B>,
    /// Vision Transformer encoder block (bidirectional).
    pub vision_block: TransformerBlock<B>,
    /// Post-vision LayerNorm.
    pub vision_norm: LayerNorm<B>,
    /// Multimodal projector first linear layer.
    pub proj_fc1: Linear<B>,
    /// Multimodal projector second linear layer.
    pub proj_fc2: Linear<B>,
    /// Language token embedding table.
    pub text_embed: Embedding<B>,
    /// Causal LLM decoder layers.
    pub llm_layers: Vec<TransformerBlock<B>>,
    /// Final LLM RMSNorm.
    pub llm_norm: RmsNorm<B>,
    /// Vocabulary output head.
    pub lm_head: Linear<B>,
}

impl<B: PrimBackend> VlmJointModel<B> {
    /// Constructs a [`VlmJointModel`] on `dev`.
    ///
    /// # Errors
    /// Returns [`VisionTrainError::InvalidConfig`] if `image_size` is not divisible by
    /// `patch_size`.
    pub fn new(dev: &Device<B>, cfg: VlmConfig) -> Result<Self> {
        if cfg.patch_size == 0 || !cfg.image_size.is_multiple_of(cfg.patch_size) {
            return Err(VisionTrainError::InvalidConfig(format!(
                "VLM image_size={} must be divisible by patch_size={}",
                cfg.image_size, cfg.patch_size
            )));
        }
        let g = cfg.image_size / cfg.patch_size;
        let patch_cfg = Conv2dConfig {
            stride: (cfg.patch_size, cfg.patch_size),
            padding: (0, 0),
            dilation: (1, 1),
            groups: 1,
        };
        let mut llm_layers = Vec::with_capacity(cfg.llm_layers);
        for _ in 0..cfg.llm_layers {
            llm_layers.push(TransformerBlock::new(
                dev,
                cfg.llm_dim,
                cfg.llm_heads,
                cfg.llm_heads,
                cfg.llm_dim * 2,
                1e-5,
            )?);
        }
        Ok(Self {
            cfg,
            vision_patch: Conv2d::new(
                dev,
                cfg.image_channels,
                cfg.vision_dim,
                (cfg.patch_size, cfg.patch_size),
                patch_cfg,
                true,
            )?,
            vision_pos: Parameter::new(Tensor::randn_scaled(
                dev,
                [1, g * g, cfg.vision_dim],
                0.0,
                0.02,
            )?),
            vision_block: TransformerBlock::new(
                dev,
                cfg.vision_dim,
                cfg.vision_heads,
                cfg.vision_heads,
                cfg.vision_dim * 2,
                1e-5,
            )?,
            vision_norm: LayerNorm::new(dev, cfg.vision_dim, 1e-5)?,
            proj_fc1: Linear::new(dev, cfg.vision_dim, cfg.llm_dim, true)?,
            proj_fc2: Linear::new(dev, cfg.llm_dim, cfg.llm_dim, true)?,
            text_embed: Embedding::new(dev, cfg.vocab_size, cfg.llm_dim)?,
            llm_layers,
            llm_norm: RmsNorm::new(dev, cfg.llm_dim, 1e-5)?,
            lm_head: Linear::new(dev, cfg.llm_dim, cfg.vocab_size, false)?,
        })
    }

    /// Computes joint multimodal causal next-token cross-entropy loss on the text suffix while
    /// propagating gradients all the way through the LLM, MLP Projector, and Vision Tower.
    ///
    /// - `images`: `[B, C, H, W]`
    /// - `text_input_ids`: `[B, S]` (`I32`)
    /// - `text_target_ids`: `[B, S]` (`I32`)
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn sft_loss(
        &self,
        images: &Variable<B>,
        text_input_ids: &Tensor<B>,
        text_target_ids: &Tensor<B>,
    ) -> Result<Variable<B>> {
        let b = images.dims()[0];
        let g = self.cfg.image_size / self.cfg.patch_size;
        let num_vis = g * g;
        let text_len = text_input_ids.dims()[1];

        let vis_tok = self
            .vision_patch
            .forward(images)?
            .reshape([b, self.cfg.vision_dim, num_vis])?
            .transpose(1, 2)?
            .add(&self.vision_pos.var())?;
        let vis_enc = self
            .vision_norm
            .forward(&self.vision_block.forward(&vis_tok, false)?)?;
        let vis_proj = self
            .proj_fc2
            .forward(&self.proj_fc1.forward(&vis_enc)?.gelu()?)?;

        let txt_emb = self.text_embed.forward(text_input_ids)?;
        let mut seq = Variable::cat(&[&vis_proj, &txt_emb], 1)?;
        for layer in &self.llm_layers {
            seq = layer.forward(&seq, true)?;
        }
        let h_text = self.llm_norm.forward(&seq)?.narrow(1, num_vis, text_len)?;
        let logits = self
            .lm_head
            .forward(&h_text)?
            .reshape([b * text_len, self.cfg.vocab_size])?;
        let flat_targets = text_target_ids.reshape([b * text_len])?;
        Ok(logits.cross_entropy_logits(&flat_targets)?)
    }
}

impl<B: PrimBackend> Module<B> for VlmJointModel<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.vision_patch
            .named_parameters(&join_prefix(prefix, "vision_patch"), out);
        out.insert(join_prefix(prefix, "vision_pos"), self.vision_pos.clone());
        self.vision_block
            .named_parameters(&join_prefix(prefix, "vision_block"), out);
        self.vision_norm
            .named_parameters(&join_prefix(prefix, "vision_norm"), out);
        self.proj_fc1
            .named_parameters(&join_prefix(prefix, "proj_fc1"), out);
        self.proj_fc2
            .named_parameters(&join_prefix(prefix, "proj_fc2"), out);
        self.text_embed
            .named_parameters(&join_prefix(prefix, "text_embed"), out);
        for (i, layer) in self.llm_layers.iter().enumerate() {
            layer.named_parameters(&join_prefix(prefix, &format!("llm_layers.{i}")), out);
        }
        self.llm_norm
            .named_parameters(&join_prefix(prefix, "llm_norm"), out);
        self.lm_head
            .named_parameters(&join_prefix(prefix, "lm_head"), out);
    }
}

//! Cross-modal single-device training recipes (`clade:DES-497`, M4-PR2):
//! - **2D Diffusion & Vision** ([`diffusion`]): DiT & UNet Flow Matching / DDPM + EMA, Conv VAE +
//!   PatchGAN alternating G/D training, ResNet classification, and CLIP InfoNCE contrastive
//!   learning.
//! - **Multimodal VLM** ([`vlm`]): Joint Vision Tower + MLP Projector + Causal LLM training.
//! - **Audio & Speech** ([`audio`]): Conv1d + Transformer CTC ASR and ConvTranspose1d +
//!   Multi-Resolution STFT Vocoder GAN.
//! - **Higher-Order Scientific & Meta-Learning** ([`higher_order`]): WGAN-GP, 2nd-order PDE PINN,
//!   and MAML inner/outer meta-learning.
#![forbid(unsafe_code)]

pub mod audio;
pub mod diffusion;
pub mod error;
pub mod higher_order;
pub mod vlm;

pub use audio::{
    CtcAsrModel, VocoderGanStepStats, VocoderGenerator, WaveDiscriminator,
    multi_resolution_stft_loss, vocoder_gan_alternating_step,
};
pub use diffusion::{
    ClipContrastiveModel, ConvVae, DiTConfig, DiTModel, DiffusionUNet, PatchGanDiscriminator,
    ResNetClassifier, VaeGanStepStats, ddpm_epsilon_loss, flow_matching_loss,
    sinusoidal_timestep_embedding, vae_gan_alternating_step, vae_reconstruction_kl_loss,
};
pub use error::{Result, VisionTrainError};
pub use higher_order::{
    MamlSineRegressor, MamlTask, PinnMlp, WganGpCritic, WganGpMlpGenerator, maml_inner_adapt,
    maml_meta_loss, pinn_helmholtz_1d_loss, wgan_gp_critic_loss, wgan_gp_generator_loss,
};
pub use vlm::{VlmConfig, VlmJointModel};

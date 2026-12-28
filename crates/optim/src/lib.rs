//! Complete PyTorch-compatible Optimizers, Learning Rate Schedulers, and Cross-Modal Loss
//! Functions (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

pub mod error;
pub mod losses;
pub mod optimizers;
pub mod schedulers;

pub use error::{OptimError, Result};
pub use losses::{
    bce_with_logits, cosine_embedding_loss, cross_entropy, ctc_loss, focal_loss, gan_hinge_d_loss,
    gan_hinge_g_loss, gan_nonsaturating_d_loss, gan_nonsaturating_g_loss, info_nce_loss,
    kl_div_loss, l1_loss, mse_loss, smooth_l1_loss, triplet_margin_loss, wgan_gp_penalty,
};
pub use optimizers::{
    Adafactor, AdamW, Ema, HybridOptimizer, Lbfgs, Lion, Muon, Optimizer, ParamGroup, RmsProp, Sgd,
    clip_grad_norm, clip_grad_norm_device, compute_grad_clip_guard,
};
pub use schedulers::{
    ConstantLr, CosineAnnealingLr, LinearLr, LrScheduler, OneCycleLr, ReduceLROnPlateau,
    SequentialLr, WsdLr,
};

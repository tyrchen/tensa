//! 2B Flow-Matching `DiT` on native Apple Metal 3/4, Threefry2x32-20 PRNG, variable-step AB3
//! solver, and streaming continuation overlap conditioning (`clade:DES-438`).

pub mod error;
pub mod model;
pub mod noise;
pub mod solver;
pub mod text_encoder;

pub use error::{DitError, DitResult};
pub use model::{
    AudioRefinerWeights, DitFullAttnLayer, DitGdnLayer, DitLayer, DitModel, DitProjections,
    DitTowerConfig, format_dit_lyrics_text, format_dit_prompt_text, sinusoid_timestep_f32,
};
pub use noise::{DIT_LATENT_CHANNELS, erfinv_f64, seeded_noise};
pub use solver::{DEFAULT_AB3_STEPS, OverlapContinuation, integrate_ab3, shifted_time_grid};
pub use text_encoder::{
    DitConditionProjector, TEXT_ENCODER_CACHE_CAPACITY, TextAttnWeights, TextEncoder,
    TextEncoderConfig, TextEncoderLayer, TextGdnWeights, TextLayerMixer,
};

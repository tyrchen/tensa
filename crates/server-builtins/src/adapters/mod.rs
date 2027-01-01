//! Family adapters. Only caller-supplied paths enter this module.

#[cfg(any(
    feature = "qwen4",
    feature = "asr",
    feature = "decide",
    feature = "train"
))]
use std::path::PathBuf;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "train"
))]
use std::sync::Arc;

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "image",
    feature = "svg",
    feature = "video",
    feature = "realtime",
    feature = "llada3-live",
    feature = "decide",
    feature = "embed"
))]
use tensa_server::checkpoint;
#[cfg(feature = "qwen4")]
use tensa_server::host::RegistrationMode;
#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "image",
    feature = "svg",
    feature = "video",
    feature = "realtime",
    feature = "llada3-live",
    feature = "decide",
    feature = "embed",
    feature = "train"
))]
use tensa_server::host::{AdapterRegistration, HostError, HostRegistrationContext};
#[cfg(any(feature = "realtime", feature = "train"))]
use tensa_server::host::{CapabilityGroup, ModelAdapter};
#[cfg(any(feature = "decide", feature = "embed", feature = "train"))]
use tensa_server::kit::Checkpoint;
#[cfg(any(feature = "decide", feature = "embed"))]
pub(crate) use tensa_server::kit::insert_model;
#[cfg(any(
    feature = "asr",
    feature = "tts",
    feature = "music",
    feature = "image",
    feature = "svg",
    feature = "video",
    feature = "train"
))]
use tensa_server::kit::managed;
#[cfg(any(feature = "gemma4", feature = "train"))]
mod quant;
#[cfg(feature = "gemma4")]
pub use quant::GemmaQuant;
#[cfg(feature = "train")]
pub use quant::LmQuant;

#[cfg(feature = "gemma4")]
mod gemma4;
#[cfg(feature = "gemma4")]
pub use gemma4::Gemma4;
#[cfg(feature = "inkling2")]
mod inkling2;
#[cfg(feature = "inkling2")]
pub use inkling2::{Inkling2, Inkling2KvBits, Inkling2RequantMode};
#[cfg(feature = "nemotron")]
mod nemotron;
#[cfg(feature = "nemotron")]
pub use nemotron::{Nemotron, NemotronKvBits};
#[cfg(feature = "blueprint")]
mod blueprint_lm;
#[cfg(feature = "blueprint")]
pub use blueprint_lm::{BLUEPRINT_LM_CAPABILITY_GROUP, BlueprintLm};
#[cfg(feature = "mla")]
mod mla_lm;
#[cfg(feature = "mla")]
pub use mla_lm::{MLA_LM_CAPABILITY_GROUP, MlaLm};
#[cfg(feature = "qwen4")]
mod qwen4;
#[cfg(feature = "qwen4")]
pub use qwen4::{DenseBits, PagedKv, Qwen4};
#[cfg(any(feature = "asr", feature = "tts"))]
mod audio;
#[cfg(feature = "cosyvoice3")]
pub use audio::CosyVoice3;
#[cfg(feature = "f5tts")]
pub use audio::F5Tts;
#[cfg(feature = "indextts")]
pub use audio::IndexTts;
#[cfg(feature = "tts")]
pub use audio::VoxCpm;
#[cfg(feature = "asr")]
pub use audio::{AsrPrecision, CohereAsr};
#[cfg(any(feature = "music", feature = "image", feature = "svg"))]
mod media;
#[cfg(feature = "music")]
pub use media::{AceMusic, GroovaMusic, GroovaPrecision, MusicPrecision};
#[cfg(feature = "image")]
pub use media::{FluxSchnell, ZImage};
#[cfg(feature = "svg")]
pub use media::{SvgPrecision, UnlimitedSvg};
#[cfg(feature = "video")]
mod video;
#[cfg(feature = "video")]
pub use video::{Ltx, LtxResidency, MovieRoll, Wan, WanVariant};
#[cfg(feature = "realtime")]
mod realtime;
#[cfg(feature = "realtime")]
pub use realtime::{FishAtd, FishThinker, Realtime};
#[cfg(feature = "llada3-live")]
mod llada3_live;
#[cfg(feature = "llada3-live")]
pub use llada3_live::Llada3Live;
#[cfg(any(feature = "decide", feature = "embed"))]
mod extensions;
#[cfg(feature = "embed")]
pub use extensions::EmbeddingGemma2;
#[cfg(feature = "decide")]
pub use extensions::StrandsDecider;
#[cfg(any(feature = "embed", feature = "rerank"))]
mod encoder;
#[cfg(feature = "embed")]
pub use encoder::BiEncoderEmbed;
#[cfg(feature = "rerank")]
pub use encoder::CrossEncoderRerank;
#[cfg(feature = "train")]
mod train;
#[cfg(feature = "train")]
pub use train::{CausalLm, Training};

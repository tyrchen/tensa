//! Family adapters. Only caller-supplied paths enter this module.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) use tensa_server::kit::insert_model;
use tensa_server::{
    checkpoint,
    host::{
        AdapterRegistration, CapabilityGroup, Conversations, HostError, HostRegistrationContext,
        KeepAlive, ModelAdapter, RegistrationMode,
    },
    kit::{Checkpoint, managed},
};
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
#[cfg(feature = "image")]
pub use media::FluxSchnell;
#[cfg(feature = "music")]
pub use media::{AceMusic, MusicPrecision};
#[cfg(feature = "svg")]
pub use media::{SvgPrecision, UnlimitedSvg};
#[cfg(feature = "video")]
mod video;
#[cfg(feature = "video")]
pub use video::{Ltx, LtxResidency, Wan, WanVariant};
#[cfg(feature = "realtime")]
mod realtime;
#[cfg(feature = "realtime")]
pub use realtime::{FishAtd, FishThinker, Realtime};
#[cfg(any(feature = "decide", feature = "embed"))]
mod extensions;
#[cfg(feature = "embed")]
pub use extensions::EmbeddingGemma2;
#[cfg(feature = "decide")]
pub use extensions::StrandsDecider;
#[cfg(feature = "train")]
mod train;
#[cfg(feature = "train")]
pub use train::{CausalLm, Training};

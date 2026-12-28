//! Family adapters. Only caller-supplied paths enter this module.

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
};

use tensa_server::{
    TensaServerState,
    host::{
        AdapterRegistration, CapabilityGroup, Conversations, HostError, HostRegistrationContext,
        KeepAlive, ModelAdapter, RegistrationMode,
    },
};

#[derive(Debug, Clone)]
struct Checkpoint {
    id: String,
    dir: PathBuf,
    aliases: Vec<String>,
    keep_alive: KeepAlive,
}

impl Checkpoint {
    fn invalid(&self, reason: impl ToString) -> HostError {
        HostError::InvalidCheckpoint {
            model: self.id.clone(),
            path: self.dir.clone(),
            reason: reason.to_string(),
        }
    }

    #[cfg(any(
        feature = "gemma4",
        feature = "inkling2",
        feature = "nemotron",
        feature = "qwen4",
        feature = "asr",
        feature = "tts",
        feature = "train"
    ))]
    fn validate_weights(&self, required: &[&str]) -> Result<(), HostError> {
        self.validate(required)?;
        if !self.dir.join("model.safetensors").is_file()
            && !self.dir.join("model.safetensors.index.json").is_file()
        {
            return Err(self.invalid("missing model weights or shard index"));
        }
        Ok(())
    }

    fn validate(&self, required: &[&str]) -> Result<(), HostError> {
        if let KeepAlive::Idle(duration) = self.keep_alive
            && duration
                .as_secs()
                .saturating_add(u64::from(duration.subsec_nanos() != 0))
                == u64::MAX
        {
            return Err(HostError::InvalidConfiguration(
                "idle TTL collides with the never-expire sentinel".into(),
            ));
        }
        let mut names = HashSet::new();
        for name in std::iter::once(&self.id).chain(&self.aliases) {
            if name.is_empty()
                || name.len() > 256
                || name.trim() != name
                || name.contains(char::is_control)
            {
                return Err(HostError::InvalidConfiguration(format!(
                    "invalid model name {name:?}"
                )));
            }
            if !names.insert(name) {
                return Err(HostError::AliasConflict(name.clone()));
            }
        }
        if !self.dir.is_dir() {
            return Err(self.invalid("expected a local directory"));
        }
        for file in required {
            if !self.dir.join(file).is_file() {
                return Err(self.invalid(format!("missing {file}")));
            }
        }
        Ok(())
    }
}

#[cfg(any(
    feature = "qwen4",
    feature = "gemma4",
    feature = "inkling2",
    feature = "nemotron",
    feature = "tts",
    feature = "asr",
    feature = "image",
    feature = "music",
    feature = "svg",
    feature = "video",
    feature = "decide",
    feature = "embed"
))]
#[macro_use]
mod managed;
#[cfg(any(feature = "decide", feature = "embed"))]
pub(crate) use managed::insert_model;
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

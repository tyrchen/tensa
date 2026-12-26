//! End-to-end streaming & whole-song music generation pipeline, timeline crossfade scheduler, and
//! [`MusicActor`] coordinator (`clade:DES-438`).

pub mod actor;
pub mod engine;
pub mod error;
pub mod timeline;

pub use actor::{
    DEFAULT_MAX_RETAINED_SESSIONS, MusicActor, MusicActorHandle, SessionSnapshot, SessionStatus,
};
pub use engine::{
    GenerationBackend, GenerationOutput, MetalMusicEngine, SessionEvent, SyntheticMusicBackend,
    master_and_encode_wav, resolve_vocab_layout,
};
pub use error::{PipelineError, PipelineResult};
pub use timeline::{CODEC_TAIL_SAMPLES, Timeline, Window};

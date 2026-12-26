//! Fish Audio Realtime1-Mini Thinker (`35B-A3B` speech-in reasoning + tool-calling) engine on
//! `tensa` Metal/CUDA (`clade:RFC-134`).
pub mod config;
pub mod error;
pub mod model;
pub mod parser;
pub mod prompt;

pub use config::{FishThinkerConfig, FishThinkerTextConfig, ThinkerRopeParams};
pub use error::{FishThinkerError, Result};
pub use model::{DEFAULT_PREFILL_CHUNK, FishThinkerModel, GenerateOptions, ThinkerCache};
pub use parser::{ParsedToolCall, ThinkerStreamEvent, ThinkerStreamParser};
pub use prompt::{
    AUDIO_END_TOKEN_ID, AUDIO_START_TOKEN_ID, RenderedThinkerPrompt, ThinkerMessage,
    render_thinker_prompt,
};

//! Core domain types, validation contracts, YAML configuration, and model manifest loader for
//! `ace-music-rs` (`clade:DES-438`).

pub mod config;
pub mod error;
pub mod library;
pub mod manifest;
pub mod presets;
pub mod types;

pub use config::{
    ATTRIBUTION_TEXT, ATTRIBUTION_URL, CONTEXT_FRAMES, DEFAULT_MODEL_REPO, DEFAULT_PORT,
    DEFAULT_REDO_FRAMES, HOP_FRAMES, LM_CONTEXT_LIMIT, MAX_CAPTION_BYTES, MAX_DURATION_SECS,
    MAX_LYRICS_BYTES, MAX_MUSIC_TOKENS, MUSIC_TOKEN_RATE_HZ, MUSIC_TOKEN_VOCAB, RuntimeConfig,
    SAMPLE_RATE, SAMPLES_PER_FRAME, SharedConfig, WINDOW_FRAMES, default_models_dir,
};
pub use error::{CoreError, CoreResult};
pub use library::{SaveSongInput, SavedSongMeta, SongLibrary, acemusic_home, validate_song_id};
pub use manifest::{DecoderConfig, DitConfig, LoopBoundaryConfig, ModelManifest};
pub use presets::{BUILTIN_PRESETS, MusicPreset, PresetItem, find_preset};
pub use types::{
    Bpm, Caption, DurationSecs, ExecutionMode, GenerationRequest, LoopDepth, Lyrics, MusicToken,
    SamplingParams, Seed, Stage, WeightPrecision,
};

/// Crate version, taken from `Cargo.toml` at compile time.
///
/// # Examples
///
/// ```
/// assert!(!tensa_ace_music::core::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn test_should_expose_package_version() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }
}

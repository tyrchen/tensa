//! Real-checkpoint end-to-end integration test (`#[ignore]` unless `ACEMUSIC_MODELS_DIR` is set).
//!
//! Run against downloaded `HuggingFace` `ACE-Music/ACE-Music-V1-Flash` weights:
//! ```bash
//! ACEMUSIC_MODELS_DIR=~/.local/share/acemusic/ACE-Music-V1-Flash \
//!   cargo test --release -p ace-music-pipeline --test real_checkpoint -- --ignored --nocapture
//! ```

use std::{
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool},
};

use tensa_ace_music::{
    core::{
        Caption, DurationSecs, ExecutionMode, GenerationRequest, LoopDepth, Lyrics, ModelManifest,
        Seed, WeightPrecision,
    },
    metal_runtime::MetalContext,
    pipeline::{GenerationBackend, MetalMusicEngine, PipelineResult},
};

#[test]
#[ignore = "requires local ACE-Music-V1-Flash weights via ACEMUSIC_MODELS_DIR"]
fn test_should_generate_30s_song_from_real_checkpoint_on_metal() -> PipelineResult<()> {
    let dir = std::env::var_os("ACEMUSIC_MODELS_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| {
            tensa_ace_music::pipeline::PipelineError::Timeline(
                "ACEMUSIC_MODELS_DIR environment variable must be set".to_owned(),
            )
        })?;

    let ctx = Arc::new(MetalContext::new()?);
    let manifest = ModelManifest::load(&dir, WeightPrecision::Int4, LoopDepth::Two)?;
    let engine = MetalMusicEngine::load(ctx, manifest, false)?;

    let req = GenerationRequest::builder()
        .caption(Caption::new(
            "Warm analog synthpop track with crisp drums and bright arpeggios",
        )?)
        .lyrics(Lyrics::new("[Instrumental]")?)
        .duration(Some(DurationSecs::new(30)?))
        .mode(ExecutionMode::Streamed)
        .seed(Some(Seed(42)))
        .build();

    let cancel = AtomicBool::new(false);
    let mut events = 0usize;
    let out = engine.generate("real-e2e-0001", &req, &cancel, &mut |_| {
        events += 1;
    })?;

    assert!(events >= 3);
    assert_eq!(out.wav_bytes.get(..4), Some(b"RIFF".as_slice()));
    assert_eq!(out.wav_bytes.get(8..12), Some(b"WAVE".as_slice()));
    assert!(out.mastered_pcm.left.len() >= 48_000 * 20);
    Ok(())
}

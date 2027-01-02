//! End-to-end synthetic-checkpoint Metal GPU test for `fish-atd` (`clade:RFC-134`).
//!
//! Exercises the full pipeline on real Apple Metal hardware without needing a 10 GB download:
//! `StreamingLogMel -> FishAudioEncoder (3x Conv2d + RoPE Sliding-Window Transformer) ->
//!  Hybrid GDN + GQA Dense Backbone -> 8-row fast turn head -> TwoChunkAggregator ->
//!  TurnStateMachine -> SessionResetPolicy -> reset_context()`.
#![cfg(target_os = "macos")]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod common;

use tensa_fish_realtime::{
    atd::{AtdSessionOptions, AtdStreamingSession, TurnToken},
    audio_encoder::{CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES},
};

#[test]
fn test_should_run_full_atd_streaming_pipeline_on_metal_gpu() {
    let (_dir, model) = common::metal::load_synthetic_atd_model(false)
        .unwrap_or_else(|e| panic!("FishAtdModel::load: {e}"));
    assert!(model.memory_bytes() > 0);

    let mut session = AtdStreamingSession::new(model, AtdSessionOptions::default())
        .unwrap_or_else(|e| panic!("session init: {e}"));

    // Chunk 0 takes 5120 + 240 = 5360 samples (runs 4-chunk preroll automatically!).
    let chunk0_pcm: Vec<f32> = (0..CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES)
        .map(|i| ((i as f32) * 0.02).sin() * 0.1)
        .collect();
    let r0 = session
        .step(&chunk0_pcm, false)
        .unwrap_or_else(|e| panic!("chunk 0 failed: {e}"));
    assert_eq!(r0.chunk, 0);
    assert_eq!(r0.engine_chunk, 4);
    assert_eq!(r0.ctx_chunk, 5);
    assert!((r0.t_end_s - 0.32).abs() < 1e-6);
    let prob_sum: f32 = r0.probs.iter().sum();
    assert!((prob_sum - 1.0).abs() < 1e-4, "prob_sum={prob_sum}");

    // Chunks 1..2 take 5120 samples each (with playing=true on chunk 2).
    let chunk_pcm = vec![0.0_f32; CHUNK_SAMPLES];
    let r1 = session
        .step(&chunk_pcm, false)
        .unwrap_or_else(|e| panic!("chunk 1 failed: {e}"));
    assert_eq!(r1.chunk, 1);
    assert_eq!(r1.engine_chunk, 5);
    assert!((r1.t_end_s - 0.64).abs() < 1e-6);

    let r2 = session
        .step(&chunk_pcm, true)
        .unwrap_or_else(|e| panic!("chunk 2 failed: {e}"));
    assert_eq!(r2.chunk, 2);
    assert_eq!(r2.engine_chunk, 6);

    // Context reset keeps audio clock continuous while resetting ctx_chunk to 0.
    session
        .reset_context(TurnToken::BgSilent)
        .unwrap_or_else(|e| panic!("reset_context failed: {e}"));
    let r3 = session
        .step(&chunk_pcm, false)
        .unwrap_or_else(|e| panic!("chunk 3 after reset failed: {e}"));
    assert_eq!(r3.chunk, 3);
    assert_eq!(r3.engine_chunk, 7);
    assert_eq!(r3.ctx_chunk, 1);
    assert!((r3.t_end_s - 1.28).abs() < 1e-6);
}

//! End-to-end synthetic-checkpoint Metal GPU test for `fish-thinker` (`clade:RFC-134`).
//!
//! Verifies multimodal audio encoding + GPU `audio_pad` embedding splice + hybrid GDN/GQA +
//! 4-bit MLX `switch_mlp` MoE + autoregressive decoding + instant cancellation on real Apple Metal.
#![cfg(target_os = "macos")]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

mod common;

use std::sync::atomic::AtomicBool;

use tensa_fish_realtime::{
    audio_encoder::{feat_extract_output_len, frames_available},
    thinker::GenerateOptions,
};

#[test]
fn test_should_run_multimodal_thinker_prefill_and_decode_on_metal_gpu() {
    let (_dir, model) = common::metal::load_synthetic_thinker_model(false)
        .unwrap_or_else(|e| panic!("FishThinkerModel::load: {e}"));
    let mut cache = model.new_cache(256).unwrap_or_else(|e| panic!("{e}"));

    // 0.5 s of 16 kHz audio -> exact mel frames -> exact audio_pad count!
    let pcm_16k: Vec<f32> = (0..8000).map(|i| ((i as f32) * 0.03).sin() * 0.2).collect();
    let n_audio_tokens = feat_extract_output_len(frames_available(pcm_16k.len()));
    let mut prompt = vec![1_u32, 2, 3];
    prompt.extend(std::iter::repeat_n(
        model.config().audio_pad_token_id,
        n_audio_tokens,
    ));
    prompt.push(4);

    let cancel = AtomicBool::new(false);
    let opts = GenerateOptions {
        max_new_tokens: 4,
        ..GenerateOptions::default()
    };
    let generated = model
        .generate_stream(&mut cache, &prompt, &[&pcm_16k], &opts, &cancel, |_| {})
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(!generated.is_empty());
    assert!(generated.len() <= 4);
    assert_eq!(cache.seq_len(), prompt.len() + generated.len() - 1);

    // Pre-cancelled generation aborts immediately with 0 tokens.
    cache
        .reset(model.device().as_ref())
        .unwrap_or_else(|e| panic!("{e}"));
    let cancelled = AtomicBool::new(true);
    let empty = model
        .generate_stream(&mut cache, &prompt, &[&pcm_16k], &opts, &cancelled, |_| {})
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(empty.is_empty());
}

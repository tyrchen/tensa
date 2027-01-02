//! Real-GPU CUDA Graph E2E parity & cache-reset verification for `tensa-cohere-asr`
//! (`CohereAsrModel::encode_decoder_step_batched` `seq_len == 1` zero-update graph capture).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod common;

use std::sync::Arc;

use common::ckpt::{NUM_MELS, SyntheticCkptSpec, build_synthetic_asr_checkpoint};
use tensa_cohere_asr::{
    core::MelSpectrogram,
    engine::{ModelConfig, Precision, model::CohereAsrModel},
};

fn try_cuda_ctx() -> Option<Arc<tensa_cuda::CudaContext>> {
    match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Some(Arc::new(c)),
        Err(tensa_core::BackendError::NoDevice) => None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    }
}

fn synthetic_mel(frames: usize, seed: f32) -> MelSpectrogram {
    let data: Vec<f32> = (0..frames * NUM_MELS)
        .map(|i| ((i as f32) * 0.017 + seed).sin() * 0.5)
        .collect();
    MelSpectrogram {
        total_frames: frames,
        valid_frames: frames - 1,
        num_mel_bins: NUM_MELS,
        data,
    }
}

#[test]
fn cohere_asr_cuda_graph_seq1_decode_parity_and_cache_reset() {
    let Some(cuda) = try_cuda_ctx() else {
        return;
    };
    let dir = build_synthetic_asr_checkpoint(SyntheticCkptSpec::cuda_graph());
    let cfg = ModelConfig::load_from_dir(dir.path()).expect("ModelConfig");
    let mut model =
        CohereAsrModel::load_on(cuda, dir.path(), cfg, Precision::Bf16).expect("load_on");

    // 1. Encode chunk A (64 mel frames) and compare eager vs graphed greedy decode over 8 steps.
    let mel_a = synthetic_mel(64, 0.3);
    let _ = model.encode_chunk(&mel_a, false).expect("encode_chunk A");

    let prompt = [5u32, 6, 11, 7];
    model.set_decode_graph_enabled(false);
    let eager_a = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("eager decode A");
    assert_eq!(eager_a.token_ids.len(), 8);
    assert_eq!(model.decode_graph_stats().captures, 0);

    model.set_decode_graph_enabled(true);
    let graphed_a = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("graphed decode A");
    assert_eq!(
        graphed_a.token_ids, eager_a.token_ids,
        "graphed seq_len==1 decode diverged from eager on chunk A"
    );

    let stats_a = model.decode_graph_stats();
    assert!(
        stats_a.captures >= 1 && stats_a.replays >= 1 && stats_a.capture_fallbacks == 0,
        "expected CUDA Graph capture+replay on cohere-asr: {stats_a:?}"
    );

    // 2. Encode chunk B (different encoder length -> valid_enc key change) and verify cache reset +
    //    re-capture parity with zero ghost state.
    let mel_b = synthetic_mel(96, 1.9);
    let _ = model.encode_chunk(&mel_b, false).expect("encode_chunk B");

    model.set_decode_graph_enabled(false);
    let eager_b = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("eager decode B");
    assert_eq!(eager_b.token_ids.len(), 8);

    model.set_decode_graph_enabled(true);
    let graphed_b = model
        .decode_cached(&prompt, 8, 0.0, None)
        .expect("graphed decode B");
    assert_eq!(
        graphed_b.token_ids, eager_b.token_ids,
        "graphed seq_len==1 decode diverged from eager after cache reset on chunk B"
    );

    let stats_b = model.decode_graph_stats();
    assert!(
        stats_b.captures > stats_a.captures && stats_b.replays > stats_a.replays,
        "expected clean re-capture on new valid_enc: a={stats_a:?} b={stats_b:?}"
    );
}

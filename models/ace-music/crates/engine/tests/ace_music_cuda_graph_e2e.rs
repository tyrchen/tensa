//! Real-GPU CUDA Graph E2E parity & lifecycle verification for `tensa-ace-music`
//! (`LoopedQwen35Model::forward_solo_decode_graphed` + `LmState::reset()`).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(clippy::cast_precision_loss, clippy::expect_used, clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use common::{
    builders::{build_mini_lm, mini_lm_cfg, try_cuda_ctx},
    mini_vocab,
};
use tensa_ace_music::{
    core::{LoopDepth, Stage, WeightPrecision},
    lm::LmState,
};

#[test]
fn ace_music_cuda_graph_solo_decode_parity_and_reset_invalidation() {
    let Some(ctx) = try_cuda_ctx() else {
        return;
    };
    let cfg = mini_lm_cfg(LoopDepth::Two, 32);
    let vocab = mini_vocab();
    let model = build_mini_lm(Arc::clone(&ctx), cfg, WeightPrecision::Bf16, Some(1e-6));

    let mut st_eager = LmState::new(&ctx, &cfg).expect("st_eager");
    st_eager.set_decode_graph_enabled(false);
    let mut st_graphed = LmState::new(&ctx, &cfg).expect("st_graphed");

    let prompt = [1u32, 4, 7, 10];
    let _ = model
        .forward_logits(&mut st_eager, &prompt, Stage::Plan, &vocab)
        .expect("prefill eager");
    let _ = model
        .forward_logits(&mut st_graphed, &prompt, Stage::Plan, &vocab)
        .expect("prefill graphed");

    let steps = 8usize;
    let mut run1_graphed = Vec::with_capacity(steps);
    for step in 0..steps {
        let tok = 44 + (step as u32 % 12);
        let l_eager = model
            .forward_logits(&mut st_eager, &[tok], Stage::Music, &vocab)
            .expect("eager decode");
        let l_graph = model
            .forward_logits(&mut st_graphed, &[tok], Stage::Music, &vocab)
            .expect("graphed decode");

        let slice = vocab.first_music_id as usize..=vocab.last_music_id as usize;
        assert!(
            l_graph[slice.clone()].iter().all(|v| v.is_finite()),
            "step {step}: non-finite graphed music logits"
        );
        let max_diff = l_eager[slice.clone()]
            .iter()
            .zip(l_graph[slice].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "step {step}: graphed vs eager logit drift {max_diff}"
        );
        run1_graphed.push(l_graph);
    }

    let eager_stats = st_eager.decode_graph_stats();
    assert_eq!(eager_stats.captures, 0);
    assert_eq!(eager_stats.replays, 0);

    let gstats = st_graphed.decode_graph_stats();
    assert!(
        gstats.captures >= 1 && gstats.replays >= 1 && gstats.capture_fallbacks == 0,
        "expected zero-update CUDA Graph capture+replay on ace-music: {gstats:?}"
    );
    assert_eq!(st_graphed.position(), prompt.len() + steps);

    // LmState::reset() invalidates the captured graph cleanly; follow-up run must re-capture
    // and reproduce run 1 logits with zero ghost state.
    st_graphed.reset().expect("reset");
    assert_eq!(st_graphed.position(), 0);
    let _ = model
        .forward_logits(&mut st_graphed, &prompt, Stage::Plan, &vocab)
        .expect("prefill 2");
    for (step, expected) in run1_graphed.iter().enumerate() {
        let tok = 44 + (step as u32 % 12);
        let l_again = model
            .forward_logits(&mut st_graphed, &[tok], Stage::Music, &vocab)
            .expect("decode 2");
        let slice = vocab.first_music_id as usize..=vocab.last_music_id as usize;
        let max_diff = expected[slice.clone()]
            .iter()
            .zip(l_again[slice].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-3,
            "post-reset step {step}: drift {max_diff} vs run 1"
        );
    }

    let gstats2 = st_graphed.decode_graph_stats();
    assert!(
        gstats2.captures > gstats.captures && gstats2.replays > gstats.replays,
        "expected re-capture and replay after LmState::reset(): before={gstats:?} \
         after={gstats2:?}"
    );
}

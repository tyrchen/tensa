//! End-to-end full-duplex session test covering 400 ms `AuT -> Thinker -> Router -> Talker ->
//! Code2Wav` cycles, instant barge-in epoch cancellation, and `<delegation>` injection
//! (`clade:RFC-175`, `clade:PLAN-147`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::sync::Arc;

use tensa_llada3_live::{
    DUPLEX_CHUNK_SAMPLES, DecodeMode, DuplexTurnEvent, FullDuplexConfig, Llada3LiveBundle,
    Llada3TalkerRootConfig, Llada3ThinkerRootConfig, TalkerSamplingConfig, WeightPrecision,
};

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn make_backend() -> Arc<tensa_metal::MetalContext> {
    Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"))
}

#[cfg(all(feature = "cuda", not(any(target_os = "macos", target_os = "ios"))))]
fn make_backend() -> Arc<tensa_cuda::CudaContext> {
    Arc::new(tensa_cuda::CudaContext::new(0).expect("CudaContext"))
}

#[test]
fn full_duplex_session_runs_400ms_cycles_barge_in_and_delegation() {
    let dev = make_backend();
    let thinker_cfg = Llada3ThinkerRootConfig::synthetic_tiny();
    let talker_cfg = Llada3TalkerRootConfig::synthetic_tiny();
    let expected_frame_samples = talker_cfg.decoder_config.total_upsample();

    let bundle = Llada3LiveBundle::synthetic(
        dev,
        thinker_cfg,
        talker_cfg,
        WeightPrecision::MixedQ4Q8,
        1337,
    )
    .expect("bundle");
    assert!(bundle.memory_bytes() > 0);

    let mut cfg = FullDuplexConfig::default();
    cfg.decode_mode = DecodeMode::Ar;
    cfg.sampling = TalkerSamplingConfig::greedy();
    cfg.max_thinker_seq = 128;
    cfg.max_talker_seq = 64;
    cfg.frames_per_chunk = 3;

    let mut session = bundle.into_session(cfg).expect("session");
    session
        .prefill_system_prompt(&[1, 2, 3, 4])
        .expect("system prompt");

    // 1. Run two 400 ms full-duplex chunks
    let pcm_a: Vec<f32> = (0..DUPLEX_CHUNK_SAMPLES)
        .map(|i| (i as f32 * 0.03).sin() * 0.2)
        .collect();
    let events_1 = session.step_audio_chunk_400ms(&pcm_a).expect("chunk 0");
    let mut audio_frames = 0usize;
    let mut saw_telemetry = false;
    for ev in &events_1 {
        match ev {
            DuplexTurnEvent::AudioFrame {
                utterance_epoch,
                pcm_24k,
                ..
            } => {
                assert_eq!(*utterance_epoch, 1);
                assert_eq!(pcm_24k.len(), expected_frame_samples);
                assert!(pcm_24k.iter().all(|v| v.is_finite()));
                audio_frames += 1;
            }
            DuplexTurnEvent::Telemetry(t) => {
                assert_eq!(t.chunk_index, 0);
                assert!(t.cycle_ms > 0.0);
                saw_telemetry = true;
            }
            _ => {}
        }
    }
    assert!(saw_telemetry);
    assert!(audio_frames >= 1);

    // 2. Test immediate barge-in cancellation (epoch increments + Talker/Code2Wav reset)
    let new_epoch = session.trigger_barge_in().expect("barge-in");
    assert_eq!(new_epoch, 2);
    assert_eq!(session.utterance_epoch(), 2);

    // 3. Test async delegation tag parsing & result token injection
    let calls = session.feed_delegation_text("Let me check <delegation>weather(SF)</delegation>");
    assert_eq!(calls, vec!["weather(SF)".to_owned()]);
    session
        .inject_delegation_result(&[11, 12, 13])
        .expect("inject delegation result");

    // 4. Next 400 ms chunk emits under new epoch
    let events_2 = session.step_audio_chunk_400ms(&pcm_a).expect("chunk 1");
    let saw_epoch_2 = events_2.iter().any(|e| {
        matches!(
            e,
            DuplexTurnEvent::AudioFrame {
                utterance_epoch: 2,
                ..
            } | DuplexTurnEvent::BargeInCancelled { .. }
        )
    });
    assert!(saw_epoch_2);
}

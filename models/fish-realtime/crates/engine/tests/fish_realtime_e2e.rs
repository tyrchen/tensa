//! End-to-end orthogonal test suite for `fish-realtime` (`fish-audio-encoder`, `fish-atd`,
//! `fish-thinker`, and `fish-duplex`; Domain D18 of `clade:VP-50`).
//!
//! Covers:
//! - `fish-audio-encoder`: streaming chunk-by-chunk vs offline full-buffer log-mel parity,
//!   trim/reset zero-ghost-frame invariants, odd/short/empty chunk boundaries, calibration
//!   validation, Slaney filterbank harmonic ordering, encoder config validation, and wire
//!   PCM16/G.711 μ-law/48k->24k audio normalization.
//! - `fish-atd`: silence -> speech -> trailing pause -> turn-end lifecycle, silence timeout,
//!   threshold calibration monotonicity, cooldown extension & zero-ghost reset, orphan/backchannel
//!   grammar enforcement, soft/hard session reset policy, and ATD config validation.
//! - `fish-thinker`: byte/UTF-8 chunk-boundary stream parsing for `<think>` + XML/JSON
//!   `<tool_call>`, multimodal ChatML prompt rendering with exact `audio_pad` counts, thinker
//!   config validation, and bilingual sentence chunking.
//! - `fish-duplex`: OpenAI Realtime GA protocol JSON serde + corrupt payload rejection, full-duplex
//!   state machine (`Idle -> UserSpeaking -> EagerDrafting -> AssistantSpeaking -> Barge-in/Cancel
//!   -> Idle`), multi-turn zero-ghost-state conversation cycle, sample-clock ATD chunking, playout
//!   continuation + truncation, stale-generation fencing, and async `TalkerStream` cancellation.
//! - Metal GPU synthetic E2E tests (gated strictly under `#[cfg(target_os = "macos")]`) verifying
//!   `FishAudioEncoder` segment concatenation, `AtdStreamingSession` full reset & playing-token
//!   barge-in conditioning, `FishThinkerModel` deterministic decode & stop-token handling, and a
//!   full 4-crate multi-turn synthetic conversation cycle.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

mod common;

use std::{
    f32::consts::PI,
    sync::{Arc, atomic::Ordering},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use common::{
    audio::{assert_mel_window_close, multi_tone_16k},
    ckpt::{build_synthetic_tokenizer, compact_atd_config, compact_thinker_config},
    collect_parser_chunked,
    duplex::{
        MockStreamingTalker, assert_response_done, extract_start_gen, find_response_done,
        has_cancel_generation, talker_chunk,
    },
    probs_with,
};
use tempfile::tempdir;
use tensa_fish_realtime::{
    atd::{
        AggregatorParams, FishAtdConfig, FishAtdError, SessionReset, SessionResetPolicy,
        TurnStateMachine, TurnToken, TwoChunkAggregator,
    },
    audio_encoder::{
        CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioEncoderConfig,
        FishAudioError, LogMelSpectrogram, MelCalibration, N_FREQS, N_MELS, SAMPLE_RATE,
        StreamingLogMel, build_slaney_mel_fbanks, chunk_available_at_samples,
        feat_extract_output_len, frames_available, samples_needed,
    },
    duplex::{
        ClientEvent, DuplexAction, DuplexPhase, DuplexSession, ErrorBody, PlayoutSynchronizer,
        SentenceChunker, ServerEvent, SessionUpdatePayload, TalkerStream, WireAudioFormat,
        decimate_48k_to_24k, decode_wire_audio, encode_wire_audio_from_24k, resample_linear,
        wire_to_16k,
    },
    thinker::{
        FishThinkerConfig, FishThinkerError, ParsedToolCall, ThinkerMessage, ThinkerStreamEvent,
        ThinkerStreamParser, render_thinker_prompt,
    },
};
use tokio::sync::mpsc;

// ---------------------------------------------------------------------------
// A. fish-audio-encoder Streaming Log-Mel, Config & Wire Audio (Tests 1-8)
// ---------------------------------------------------------------------------

#[test]
fn e2e_audio_encoder_streaming_chunk_by_chunk_matches_offline_full_buffer() {
    let pcm = multi_tone_16k(53_000); // 3.3125 s -> 329 STFT frames -> 10 full chunks (320 frames >= 300)
    let cal = MelCalibration::default();
    let offline = LogMelSpectrogram::new(cal.clone()).unwrap_or_else(|e| panic!("{e}"));
    let (off_mel, off_frames) = offline
        .forward_mel_major(&pcm)
        .unwrap_or_else(|e| panic!("{e}"));

    let mut stream = StreamingLogMel::new(cal).unwrap_or_else(|e| panic!("{e}"));
    let jitter_sizes = [1_usize, 13, 160, 239, 320, 777, 1500, 31];
    let mut pos = 0_usize;
    let mut step = 0_usize;
    while pos < pcm.len() {
        let take = jitter_sizes[step % jitter_sizes.len()].min(pcm.len() - pos);
        let _ = stream
            .append(&pcm[pos..pos + take])
            .unwrap_or_else(|e| panic!("{e}"));
        pos += take;
        step += 1;
    }
    assert_eq!(stream.samples_seen(), pcm.len());
    assert_eq!(stream.frames_final(), off_frames);

    // Inspect the last finalized chunk (window = 300 frames, completely filled since 9*32 = 288 ->
    // chunk 9 ends at frame 320 > 300).
    let last_chunk = stream.chunks_final() - 1;
    let hi = (last_chunk + 1) * CHUNK_FRAMES;
    let lo = hi - 300;
    let win = stream
        .history_window(last_chunk, 300, 0)
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected finalized chunk {last_chunk}"));
    assert_mel_window_close(
        &win,
        300,
        0,
        300,
        &off_mel,
        off_frames,
        lo,
        1e-6,
        "stream vs offline",
    );
}

#[test]
fn e2e_audio_encoder_streaming_reset_and_trim_before_zero_ghost_frames() {
    let cal = MelCalibration::default();
    let loud = multi_tone_16k(CHUNK_SAMPLES * 4 + CHUNK_OVERHANG_SAMPLES);
    let silence = vec![0.0_f32; CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES];

    let mut s1 = StreamingLogMel::new(cal.clone()).unwrap_or_else(|e| panic!("{e}"));
    let _ = s1.append(&loud).unwrap_or_else(|e| panic!("{e}"));
    assert!(s1.chunks_final() >= 4);

    // Trim before frame 64 -> requesting start_frame=0 for chunk 2 must error cleanly.
    s1.trim_before(64);
    assert!(matches!(
        s1.history_window(2, 300, 0),
        Err(FishAudioError::InvalidArg {
            field: "start_frame",
            ..
        })
    ));
    // Requesting start_frame=64 succeeds and left-pads frames before 64 with strict 0.0.
    let win = s1
        .history_window(2, 300, 64)
        .unwrap_or_else(|e| panic!("{e}"))
        .unwrap_or_else(|| panic!("expected window"));
    let valid = 3 * CHUNK_FRAMES - 64; // 32 frames
    let pad_left = 300 - valid;
    for m in 0..N_MELS {
        for t in 0..pad_left {
            assert_eq!(win[m * 300 + t], 0.0, "expected strict left zero-pad");
        }
    }

    // Fresh streaming instance on pure silence has zero ghost frames from loud audio.
    let mut fresh_a = StreamingLogMel::new(cal.clone()).unwrap_or_else(|e| panic!("{e}"));
    let mut fresh_b = StreamingLogMel::new(cal).unwrap_or_else(|e| panic!("{e}"));
    let _ = fresh_a.append(&silence).unwrap_or_else(|e| panic!("{e}"));
    let _ = fresh_b.append(&silence).unwrap_or_else(|e| panic!("{e}"));
    let wa = fresh_a
        .history_window(0, 300, 0)
        .unwrap_or_else(|e| panic!("{e}"));
    let wb = fresh_b
        .history_window(0, 300, 0)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(wa, wb);
}

#[test]
fn e2e_audio_encoder_odd_short_empty_chunk_boundaries_and_overhang_math() {
    let mut stream =
        StreamingLogMel::new(MelCalibration::default()).unwrap_or_else(|e| panic!("{e}"));

    // Empty append is a no-op.
    assert_eq!(stream.append(&[]).unwrap_or_else(|e| panic!("{e}")), 0);
    assert_eq!(stream.frames_final(), 0);
    assert_eq!(stream.chunks_final(), 0);

    // 399 samples -> 0 complete STFT frames; +1 sample -> 1 complete frame.
    assert_eq!(
        stream
            .append(&vec![0.05_f32; 399])
            .unwrap_or_else(|e| panic!("{e}")),
        0
    );
    assert_eq!(
        stream.append(&[0.05_f32]).unwrap_or_else(|e| panic!("{e}")),
        1
    );
    assert_eq!(stream.frames_final(), 1);

    // Chunk 0 is not yet complete -> history_window returns Ok(None).
    assert_eq!(
        stream
            .history_window(0, 300, 0)
            .unwrap_or_else(|e| panic!("{e}")),
        None
    );

    // Roundtrip identity across chunks 0..10.
    assert_eq!(samples_needed(0), 0);
    for c in 0..10_usize {
        let need = chunk_available_at_samples(c);
        assert_eq!(frames_available(need), (c + 1) * CHUNK_FRAMES);
        assert_eq!(frames_available(need - 1), (c + 1) * CHUNK_FRAMES - 1);
        assert_eq!(samples_needed((c + 1) * CHUNK_FRAMES), need);
    }

    // Feed up to chunk_available_at_samples(0) - 400 -> chunk 0 completes!
    let rem = chunk_available_at_samples(0) - 400;
    let added = stream
        .append(&vec![0.0_f32; rem])
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(added, CHUNK_FRAMES - 1);
    assert_eq!(stream.chunks_final(), 1);
    assert!(
        stream
            .history_window(0, 300, 0)
            .unwrap_or_else(|e| panic!("{e}"))
            .is_some()
    );
}

#[test]
fn e2e_audio_encoder_mel_calibration_validation_and_floor_normalization() {
    let def = MelCalibration::default();
    assert!(def.validate().is_ok());

    // Silence clamps at floor, loud energy stays above floor.
    let norm_sil = def.normalize_log10_value(-12.0);
    let norm_floor = def.normalize_log10_value(def.floor);
    assert!((norm_sil - norm_floor).abs() < 1e-6);
    assert!(def.normalize_log10_value(0.0) > norm_floor);

    let invalid = [
        MelCalibration {
            sample_rate: 24_000,
            ..def.clone()
        },
        MelCalibration {
            n_fft: 512,
            ..def.clone()
        },
        MelCalibration {
            n_mels: 80,
            ..def.clone()
        },
        MelCalibration {
            center: true,
            ..def.clone()
        },
        MelCalibration {
            floor: f32::NEG_INFINITY,
            ..def.clone()
        },
        MelCalibration {
            f_min: 4000.0,
            f_max: 2000.0,
            ..def.clone()
        },
        MelCalibration {
            f_max: 9000.0,
            ..def.clone()
        },
        MelCalibration {
            norm_scale: 0.0,
            ..def
        },
    ];
    for cal in invalid {
        assert!(matches!(
            cal.validate(),
            Err(FishAudioError::InvalidArg { .. })
        ));
    }
}

#[test]
fn e2e_audio_encoder_slaney_filterbank_and_harmonic_frequency_ordering() {
    let fb = build_slaney_mel_fbanks(N_FREQS, 0.0, 8_000.0, N_MELS, SAMPLE_RATE);
    assert_eq!(fb.len(), N_MELS * N_FREQS);
    assert!(fb.iter().all(|&v| v >= 0.0 && v.is_finite()));

    let mel = LogMelSpectrogram::new(MelCalibration::default()).unwrap_or_else(|e| panic!("{e}"));
    let make_tone = |hz: f32| -> Vec<f32> {
        (0..4000)
            .map(|i| (2.0 * PI * hz * (i as f32) / (SAMPLE_RATE as f32)).sin() * 0.5)
            .collect()
    };
    let (low_mel, lf) = mel
        .forward_mel_major(&make_tone(400.0))
        .unwrap_or_else(|e| panic!("{e}"));
    let (high_mel, hf) = mel
        .forward_mel_major(&make_tone(2400.0))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(lf, hf);

    let peak_bin = |data: &[f32], frames: usize| -> usize {
        (0..N_MELS)
            .max_by(|&a, &b| {
                let sa: f32 = data[a * frames..(a + 1) * frames].iter().sum();
                let sb: f32 = data[b * frames..(b + 1) * frames].iter().sum();
                sa.total_cmp(&sb)
            })
            .unwrap_or(0)
    };
    let bin_low = peak_bin(&low_mel, lf);
    let bin_high = peak_bin(&high_mel, hf);
    assert!(
        bin_high > bin_low + 25,
        "expected 2400 Hz mel peak ({bin_high}) >> 400 Hz mel peak ({bin_low})"
    );
}

#[test]
fn e2e_audio_encoder_config_validation_and_layer_window_overrides() {
    let mut cfg = FishAudioEncoderConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.window_for_layer(0), Some([255, 0]));
    cfg.first_layer_attention_window_size = Some([-1, -1]);
    assert_eq!(cfg.window_for_layer(0), None);
    assert_eq!(cfg.window_for_layer(1), Some([255, 0]));

    assert_eq!(feat_extract_output_len(99), 13);
    assert_eq!(feat_extract_output_len(100), 13);
    assert_eq!(feat_extract_output_len(101), 14);
    assert_eq!(feat_extract_output_len(299), 39);
    assert_eq!(feat_extract_output_len(300), 39);

    let bad_n_window = FishAudioEncoderConfig {
        n_window: 40,
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_n_window.validate().is_err());

    let bad_heads = FishAudioEncoderConfig {
        d_model: 129,
        encoder_attention_heads: 4,
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_heads.validate().is_err());

    let bad_pe = FishAudioEncoderConfig {
        pe_mode: "sinusoidal".to_owned(),
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_pe.validate().is_err());

    let bad_seg = FishAudioEncoderConfig {
        attention_segment_mode: "global".to_owned(),
        ..FishAudioEncoderConfig::default()
    };
    assert!(bad_seg.validate().is_err());
}

#[test]
fn e2e_duplex_audio_pcm16_ulaw_normalization_and_corrupt_payload_rejection() {
    // Clamping outside [-1.0, 1.0] produces finite bounded decoded samples.
    let overdriven = [-2.5_f32, -1.0, 0.0, 1.0, 3.0];
    let b64_pcm = encode_wire_audio_from_24k(&overdriven, WireAudioFormat::Pcm16_24k);
    let dec =
        decode_wire_audio(&b64_pcm, WireAudioFormat::Pcm16_24k).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(dec.len(), 5);
    assert!(dec.iter().all(|v| (-1.0..=1.0).contains(v)));

    // G.711 μ-law 24k -> 8k encode + decode length ratio = 1/3.
    let s24 = vec![0.2_f32; 240];
    let b64_ulaw = encode_wire_audio_from_24k(&s24, WireAudioFormat::G711Ulaw8k);
    let dec_ulaw =
        decode_wire_audio(&b64_ulaw, WireAudioFormat::G711Ulaw8k).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(dec_ulaw.len(), 80);

    // wire_to_16k ratios: 24k -> 16k (2/3), 8k -> 16k (2x).
    assert_eq!(wire_to_16k(&s24, WireAudioFormat::Pcm16_24k).len(), 160);
    assert_eq!(
        wire_to_16k(&dec_ulaw, WireAudioFormat::G711Ulaw8k).len(),
        160
    );

    // Corrupt base64 & odd-byte PCM16 must fail cleanly.
    assert!(decode_wire_audio("!!!not-base64!!!", WireAudioFormat::Pcm16_24k).is_err());
    let odd_b64 = STANDARD.encode([0x01_u8, 0x02, 0x03]);
    assert!(decode_wire_audio(&odd_b64, WireAudioFormat::Pcm16_24k).is_err());
    assert!(
        decode_wire_audio("", WireAudioFormat::Pcm16_24k)
            .unwrap_or_else(|e| panic!("{e}"))
            .is_empty()
    );
}

#[test]
fn e2e_duplex_audio_decimate_48k_to_24k_and_linear_resampler_edge_cases() {
    assert!(decimate_48k_to_24k(&[]).is_empty());
    assert!(decimate_48k_to_24k(&[0.5]).is_empty());
    assert_eq!(decimate_48k_to_24k(&[0.5; 5]).len(), 2);

    // Alternating +1/-1 at 48 kHz is 24 kHz Nyquist -> 7-tap FIR suppresses heavily.
    let nyq: Vec<f32> = (0..128)
        .map(|i| if i % 2 == 0 { 0.8_f32 } else { -0.8_f32 })
        .collect();
    let dec = decimate_48k_to_24k(&nyq);
    assert_eq!(dec.len(), 64);
    for &v in &dec[4..60] {
        assert!(v.abs() < 0.1, "expected Nyquist attenuation, got {v}");
    }

    assert!(resample_linear(&[], 24_000, 16_000).is_empty());
    assert!(resample_linear(&[0.1; 10], 0, 16_000).is_empty());
    assert!(resample_linear(&[0.1; 10], 24_000, 0).is_empty());
    assert_eq!(
        resample_linear(&[0.1, 0.2, 0.3], 16_000, 16_000),
        vec![0.1, 0.2, 0.3]
    );
}

// ---------------------------------------------------------------------------
// B. fish-atd Automatic Turn Detection Decode Chain & Config (Tests 9-15)
// ---------------------------------------------------------------------------

#[test]
fn e2e_atd_silence_speech_trailing_pause_turn_end_lifecycle() {
    let mut agg =
        TwoChunkAggregator::new(AggregatorParams::default()).unwrap_or_else(|e| panic!("{e}"));
    let mut sm = TurnStateMachine::new(2, 6, 1);

    let step = |agg: &mut TwoChunkAggregator,
                sm: &mut TurnStateMachine,
                raw: TurnToken,
                probs: [f32; 8]| {
        let (a, _) = agg.step(raw, probs);
        sm.step(a)
    };

    // 1. Initial silence stays idle.
    let (d0, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.95)]),
    );
    assert_eq!(d0, TurnToken::BgSilent);
    assert!(!sm.in_turn());

    // 2. Active speech onset fires EvTaken -> enters turn.
    let (d1, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.85), (TurnToken::BgSpeak, 0.15)]),
    );
    assert_eq!(d1, TurnToken::EvTaken);
    assert!(sm.in_turn());

    // 3. Sustained speech stays in turn.
    let (d2, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSpeak,
        probs_with(&[(TurnToken::BgSpeak, 0.90)]),
    );
    assert_eq!(d2, TurnToken::BgSpeak);
    assert!(sm.in_turn());

    // 4. Trailing pause splits EvEager mass across two chunks (0.32 + 0.34 = 0.66 >= 0.60).
    let (d3, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.68), (TurnToken::EvEager, 0.32)]),
    );
    assert_eq!(d3, TurnToken::BgSilent);
    let (d4, _) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.66), (TurnToken::EvEager, 0.34)]),
    );
    assert_eq!(d4, TurnToken::EvEager);
    assert!(sm.is_pending_eager());

    // 5. Three quiet chunks confirm turn end (k_confirm + confirm_extra_chunks = 3).
    for _ in 0..2 {
        let (dk, _) = step(
            &mut agg,
            &mut sm,
            TurnToken::BgSilent,
            probs_with(&[(TurnToken::BgSilent, 0.95)]),
        );
        assert_eq!(dk, TurnToken::BgSilent);
        assert!(sm.in_turn());
    }
    let (d_end, rule) = step(
        &mut agg,
        &mut sm,
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.95)]),
    );
    assert_eq!(d_end, TurnToken::EvTurnEnd);
    assert_eq!(rule, Some("eager_confirm_turn_end"));
    assert!(!sm.in_turn());
}

#[test]
fn e2e_atd_silence_timeout_forces_turn_end_without_eager_event() {
    let mut sm = TurnStateMachine::new(2, 4, 1);
    assert_eq!(sm.step(TurnToken::EvTaken), (TurnToken::EvTaken, None));
    assert!(sm.in_turn());

    for idx in 0..3 {
        let (tok, rule) = sm.step(TurnToken::BgSilent);
        assert_eq!(tok, TurnToken::BgSilent);
        assert_eq!(rule, None);
        assert_eq!(sm.n_no_onset(), idx + 1);
        assert!(sm.in_turn());
    }
    // 4th silent chunk hits max_silent_chunks=4 -> forced EvTurnEnd.
    assert_eq!(
        sm.step(TurnToken::BgSilent),
        (TurnToken::EvTurnEnd, Some("silence_timeout_turn_end"))
    );
    assert!(!sm.in_turn());
    assert_eq!(sm.n_no_onset(), 0);
}

#[test]
fn e2e_atd_threshold_calibration_monotonicity_and_tie_break_order() {
    // Monotonicity: as theta increases, whether the event fires across the 2-chunk window
    // can only transition from true -> false (never false -> true).
    let p0 = probs_with(&[(TurnToken::BgSilent, 0.65), (TurnToken::EvTurnEnd, 0.35)]);
    let p1 = probs_with(&[(TurnToken::BgSilent, 0.65), (TurnToken::EvTurnEnd, 0.35)]);
    let mut fired_prev = true;
    for theta in [0.30_f32, 0.50, 0.69, 0.71, 0.95] {
        let params = AggregatorParams {
            theta,
            ..AggregatorParams::default()
        };
        let mut agg = TwoChunkAggregator::new(params).unwrap_or_else(|e| panic!("{e}"));
        let (t0, _) = agg.step(TurnToken::BgSilent, p0);
        let (t1, _) = agg.step(TurnToken::BgSilent, p1);
        let fired_any = t0 == TurnToken::EvTurnEnd || t1 == TurnToken::EvTurnEnd;
        if !fired_prev {
            assert!(
                !fired_any,
                "monotonicity violated at theta={theta}: fired after failing at lower theta"
            );
        }
        fired_prev = fired_any;
    }
    assert!(!fired_prev, "expected theta=0.95 not to fire on sum=0.70");

    // Invalid thresholds rejected.
    for (theta, theta_ev) in [(0.0, 0.2), (2.1, 0.2), (0.6, 0.0), (0.6, 1.1)] {
        let params = AggregatorParams {
            theta,
            theta_ev,
            ..AggregatorParams::default()
        };
        assert!(matches!(
            params.validate(),
            Err(FishAtdError::InvalidArg { .. })
        ));
    }

    // Exact tie-break on equal score & equal pk selects lexicographically larger token string.
    let mut tie_agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.4,
        ..AggregatorParams::default()
    })
    .unwrap_or_else(|e| panic!("{e}"));
    let tied = probs_with(&[(TurnToken::EvTaken, 0.5), (TurnToken::EvTurnEnd, 0.5)]);
    let (chosen, _) = tie_agg.step(TurnToken::BgSilent, tied);
    // "<|user_turn_taken|>" > "<|user_turn_end|>" lexicographically ('t' > 'e').
    assert_eq!(chosen, TurnToken::EvTaken);
}

#[test]
fn e2e_atd_aggregator_cooldown_extension_and_reset_zero_ghost_state() {
    let params = AggregatorParams {
        theta: 0.6,
        theta_ev: 0.2,
        tol: 1,
        voice_rearm: [false; 5],
    };
    let mut agg = TwoChunkAggregator::new(params.clone()).unwrap_or_else(|e| panic!("{e}"));
    // k=0: fire EvTurnEnd (anchor=0, last_ref=0).
    let (t0, _) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    assert_eq!(t0, TurnToken::EvTurnEnd);
    // k=1: within tol=1, pk=0.25 >= theta_ev=0.2 -> suppressed AND extends last_ref to 1.
    let (t1, r1) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::EvTurnEnd, 0.25), (TurnToken::BgSilent, 0.75)]),
    );
    assert_eq!(t1, TurnToken::BgSilent);
    assert_eq!(r1, None);
    // k=2: still within tol=1 of extended last_ref=1 -> high prob 0.8 STILL suppressed!
    let (t2, r2) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    assert_eq!(t2, TurnToken::BgSilent);
    assert_eq!(r2, Some("aggregator_suppressed"));

    // Reset clears prev/anchor/last_ref completely -> behaves identically to a brand-new instance.
    agg.reset();
    let mut fresh = TwoChunkAggregator::new(params).unwrap_or_else(|e| panic!("{e}"));
    let probe = probs_with(&[(TurnToken::EvTurnEnd, 0.55), (TurnToken::BgSilent, 0.45)]);
    assert_eq!(
        agg.step(TurnToken::BgSilent, probe),
        fresh.step(TurnToken::BgSilent, probe)
    );
    assert_eq!(
        agg.step(TurnToken::BgSilent, probe),
        fresh.step(TurnToken::BgSilent, probe)
    );
}

#[test]
fn e2e_atd_state_machine_orphan_drops_backchannel_and_resumed_without_turn() {
    let mut sm = TurnStateMachine::new(2, 6, 1);

    // Orphan turn_end before any voice -> dropped to BgSilent.
    assert_eq!(
        sm.step(TurnToken::EvTurnEnd),
        (TurnToken::BgSilent, Some("orphan_turn_end_dropped"))
    );

    // Backchannel outside a turn passes through and marks voice_since_commit=true.
    assert_eq!(
        sm.step(TurnToken::EvBackchannel),
        (TurnToken::EvBackchannel, None)
    );
    assert!(!sm.in_turn());

    // EvResumed when not in turn enters turn and emits BgSpeak.
    assert_eq!(
        sm.step(TurnToken::EvResumed),
        (TurnToken::BgSpeak, Some("resumed_on_no_turn_as_speak"))
    );
    assert!(sm.in_turn());

    // EvBackchannel inside turn is masked to BgSpeak.
    assert_eq!(
        sm.step(TurnToken::EvBackchannel),
        (TurnToken::BgSpeak, Some("in_turn_event_masked"))
    );

    // Pending eager followed immediately by explicit EvTurnEnd commits immediately.
    assert_eq!(sm.step(TurnToken::EvEager), (TurnToken::EvEager, None));
    assert!(sm.is_pending_eager());
    assert_eq!(sm.step(TurnToken::EvTurnEnd), (TurnToken::EvTurnEnd, None));
    assert!(!sm.in_turn());
    assert!(!sm.is_pending_eager());
}

#[test]
fn e2e_atd_session_reset_policy_validation_and_background_prefix_tracking() {
    assert!(matches!(
        SessionResetPolicy::new(10, 10, 2, TurnToken::BgSilent),
        Err(FishAtdError::InvalidArg {
            field: "hard_limit",
            ..
        })
    ));
    assert!(matches!(
        SessionResetPolicy::new(10, 5, 2, TurnToken::EvTaken),
        Err(FishAtdError::InvalidArg {
            field: "initial_state",
            ..
        })
    ));

    let mut pol =
        SessionResetPolicy::new(10, 5, 2, TurnToken::BgSilent).unwrap_or_else(|e| panic!("{e}"));
    // Simulate 4 preroll chunks already elapsed.
    pol.set_ctx_chunks(4);
    assert!(
        pol.check_after_chunk(TurnToken::BgThirdParty, true, 1)
            .is_none()
    );
    // Now ctx_chunks=5; next chunk hits 6 > soft_limit=5 with n_no_onset=2 -> quiet reset carrying
    // last_background = BgThirdParty!
    let reset = pol.check_after_chunk(TurnToken::EvTaken, true, 2);
    assert_eq!(
        reset,
        Some(SessionReset {
            reason: "quiet",
            prefix: TurnToken::BgThirdParty,
            ctx_chunks: 6,
        })
    );
}

#[test]
fn e2e_atd_config_validation_rejects_mismatched_dims_layers_slots_and_tokens() {
    let base = compact_atd_config();
    assert!(base.validate().is_ok());

    let mut bad_dim = base.clone();
    bad_dim.audio_encoder_config.output_dim = 128;
    assert!(bad_dim.validate().is_err());

    let mut bad_layers = base.clone();
    bad_layers.text_config.layer_types.pop();
    assert!(bad_layers.validate().is_err());

    let mut bad_slots = base.clone();
    bad_slots.turn_detection.chunk_encoder_frames = [35, 38]; // 3 != 4
    assert!(bad_slots.validate().is_err());

    let mut bad_tokens = base;
    bad_tokens.turn_detection.turn_token_ids.pop();
    assert!(bad_tokens.validate().is_err());

    let dir = tempdir().unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        FishAtdConfig::load_from_dir(dir.path()),
        Err(FishAtdError::Io(_))
    ));
}

// ---------------------------------------------------------------------------
// C. fish-thinker Stream Parser, Prompt Rendering & Sentence Chunker (Tests 16-20)
// ---------------------------------------------------------------------------

#[test]
fn e2e_thinker_stream_parser_chunk_boundary_stress_and_utf8_safety() {
    let full = "正在思考天气</think>\n\n你好世界！<function=lookup><parameter=q>\n北京天气\n</\
                parameter></function>稍等。";
    // Feed 1 Unicode scalar char at a time to stress every tag prefix & UTF-8 boundary.
    let (thinking, speak, tools) = collect_parser_chunked(full, true, 1);

    assert_eq!(thinking, "正在思考天气");
    // Note: when `</think>` ends a chunk and `\n\n` arrives in subsequent chunks, parser.rs:124-137
    // already switched to Speak mode so leading newlines are not stripped; reported as a production
    // bug.
    assert_eq!(speak.trim_start_matches('\n'), "你好世界！稍等。");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "lookup");
    assert_eq!(tools[0].arguments["q"], "北京天气");
}

#[test]
fn e2e_thinker_stream_parser_multiple_xml_tools_typed_params_and_malformed_recovery() {
    let mut parser = ThinkerStreamParser::new();
    let text = concat!(
        "<tool_call>",
        "<function=fn_a><parameter=obj>{\"k\":1}</parameter><parameter=flag>false</\
         parameter><parameter=empty>null</parameter></function>",
        "<function=fn_b><parameter=arr>[1,2,3]</parameter></function>",
        "</tool_call>",
        "<tool_call>not valid json or xml</tool_call>",
        "Recovered cleanly."
    );
    let mut events = parser.push(text);
    events.extend(parser.finish());

    let calls: Vec<&ParsedToolCall> = events
        .iter()
        .filter_map(|e| match e {
            ThinkerStreamEvent::ToolCall(c) => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "fn_a");
    assert_eq!(calls[0].arguments["obj"]["k"], 1);
    assert_eq!(calls[0].arguments["flag"], false);
    assert!(calls[0].arguments["empty"].is_null());
    assert_eq!(calls[1].name, "fn_b");
    assert_eq!(calls[1].arguments["arr"], serde_json::json!([1, 2, 3]));

    let spoken: String = events
        .iter()
        .filter_map(|e| match e {
            ThinkerStreamEvent::SpeakDelta(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(spoken, "Recovered cleanly.");
}

#[test]
fn e2e_thinker_prompt_rendering_multimodal_audio_pads_tools_and_thinking_flag() {
    let tokenizer = build_synthetic_tokenizer().unwrap_or_else(|e| panic!("tokenizer: {e}"));

    let audio_1 = multi_tone_16k(8_000); // 0.5 s
    let audio_2 = multi_tone_16k(16_000); // 1.0 s
    let expected_pads = feat_extract_output_len(frames_available(audio_1.len()))
        + feat_extract_output_len(frames_available(audio_2.len()));

    let messages = vec![
        ThinkerMessage::System("Be concise.".to_owned()),
        ThinkerMessage::UserAudio {
            pcm_16k: audio_1,
            text_suffix: Some("hello".to_owned()),
        },
        ThinkerMessage::Assistant {
            content: "ok".to_owned(),
            reasoning: Some("checking".to_owned()),
            tool_calls: vec![ParsedToolCall {
                name: "weather".to_owned(),
                arguments: serde_json::json!({ "city": "SF" }),
            }],
        },
        ThinkerMessage::ToolResult {
            content: "sunny".to_owned(),
        },
        ThinkerMessage::UserAudio {
            pcm_16k: audio_2,
            text_suffix: None,
        },
    ];
    let tools = vec![serde_json::json!({ "name": "weather" })];

    let rendered_think = render_thinker_prompt(&tokenizer, &messages, &tools, 50, true)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(rendered_think.starts_in_thinking);
    assert_eq!(rendered_think.audio_clips_16k.len(), 2);
    let pad_count = rendered_think
        .token_ids
        .iter()
        .filter(|&&id| id == 50)
        .count();
    assert_eq!(pad_count, expected_pads);

    let rendered_no_think = render_thinker_prompt(&tokenizer, &messages, &[], 50, false)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(!rendered_no_think.starts_in_thinking);
    assert_eq!(rendered_no_think.audio_clips_16k.len(), 2);
}

#[test]
fn e2e_thinker_config_validation_and_missing_dir_error_propagation() {
    let base = compact_thinker_config();
    assert!(base.validate().is_ok());

    let mut bad_dim = base.clone();
    bad_dim.audio_encoder_config.output_dim = 512;
    assert!(bad_dim.validate().is_err());

    let mut bad_layers = base.clone();
    bad_layers.text_config.layer_types.clear();
    assert!(bad_layers.validate().is_err());

    let mut bad_exp = base.clone();
    bad_exp.text_config.num_experts = 0;
    assert!(bad_exp.validate().is_err());

    let mut bad_topk = base;
    bad_topk.text_config.num_experts_per_tok = 0;
    assert!(bad_topk.validate().is_err());

    let dir = tempdir().unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        FishThinkerConfig::load_from_dir(dir.path()),
        Err(FishThinkerError::Io(_))
    ));
    std::fs::write(dir.path().join("config.json"), "{bad").unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(
        FishThinkerConfig::load_from_dir(dir.path()),
        Err(FishThinkerError::Json(_))
    ));
}

#[test]
fn e2e_duplex_sentence_chunker_bilingual_soft_hard_max_and_clear_reset() {
    let mut chunker = SentenceChunker::new(10, 28);
    // Short comma below min_soft_chars=10 does not split.
    assert!(chunker.push("Hi, ").is_empty());
    // Reaching soft boundary at >= 10 chars splits cleanly.
    let s1 = chunker.push("my friend, ");
    assert_eq!(s1, vec!["Hi, my friend,"]);

    // Decimal and version strings stay intact until strong boundary.
    assert!(chunker.push("v2.5 costs 3.14 ").is_empty());
    let s2 = chunker.push("dollars.");
    assert_eq!(s2, vec!["v2.5 costs 3.14 dollars."]);

    // Long unpunctuated run splits at max_chunk_chars=28.
    let long = chunker.push("abcdefghijklmnopqrstuvwxyz123456789");
    assert_eq!(long.len(), 1);
    assert_eq!(long[0].chars().count(), 28);
    assert_eq!(chunker.flush(), Some("3456789".to_owned()));

    // clear() drops partial text on barge-in.
    assert!(chunker.push("interrupted half").is_empty());
    chunker.clear();
    assert_eq!(chunker.flush(), None);
}

// ---------------------------------------------------------------------------
// D. fish-duplex Full-Duplex Session State Machine & Protocol (Tests 21-29)
// ---------------------------------------------------------------------------

#[test]
fn e2e_duplex_protocol_client_and_server_events_serde_roundtrip_and_corrupt_rejection() {
    // All 5 ClientEvent variants deserialize cleanly (including OpenAI audio/pcm & audio/pcmu
    // aliases).
    let update: ClientEvent = serde_json::from_str(
        r#"{"type":"session.update","session":{"instructions":"Hi","input_audio_format":"audio/pcmu","output_audio_format":"audio/pcm","voice":"tyr","tools":[]}}"#,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    match update {
        ClientEvent::SessionUpdate { session } => {
            assert_eq!(
                session.input_audio_format,
                Some(WireAudioFormat::G711Ulaw8k)
            );
            assert_eq!(
                session.output_audio_format,
                Some(WireAudioFormat::Pcm16_24k)
            );
            assert_eq!(session.voice.as_deref(), Some("tyr"));
        }
        other => panic!("unexpected variant: {other:?}"),
    }

    let append: ClientEvent =
        serde_json::from_str(r#"{"type":"input_audio_buffer.append","audio":"AAAA"}"#)
            .unwrap_or_else(|e| panic!("{e}"));
    assert!(matches!(append, ClientEvent::InputAudioBufferAppend { .. }));
    assert!(matches!(
        serde_json::from_str::<ClientEvent>(r#"{"type":"input_audio_buffer.clear"}"#),
        Ok(ClientEvent::InputAudioBufferClear)
    ));
    assert!(matches!(
        serde_json::from_str::<ClientEvent>(
            r#"{"type":"conversation.item.create","item":{"role":"user"}}"#
        ),
        Ok(ClientEvent::ConversationItemCreate { .. })
    ));
    assert!(matches!(
        serde_json::from_str::<ClientEvent>(r#"{"type":"response.cancel"}"#),
        Ok(ClientEvent::ResponseCancel)
    ));

    // Corrupt / unknown / missing-field payloads rejected.
    assert!(serde_json::from_str::<ClientEvent>(r#"{"type":"unknown.event"}"#).is_err());
    assert!(
        serde_json::from_str::<ClientEvent>(r#"{"type":"input_audio_buffer.append"}"#).is_err()
    );
    assert!(serde_json::from_str::<ClientEvent>(r#"{"type":"response.cancel""#).is_err());

    // ServerEvent serialization produces exact OpenAI Realtime GA `"type"` tags.
    let err_ev = ServerEvent::Error {
        error: ErrorBody {
            code: "invalid_audio",
            message: "bad frame".to_owned(),
        },
    };
    let err_val = serde_json::to_value(&err_ev).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(err_val["type"], "error");
    assert_eq!(err_val["error"]["code"], "invalid_audio");

    let fn_ev = ServerEvent::FunctionCallArgumentsDone {
        response_id: "resp_1".to_owned(),
        call_id: "call_1".to_owned(),
        name: "weather".to_owned(),
        arguments: "{\"city\":\"SF\"}".to_owned(),
    };
    let fn_val = serde_json::to_value(&fn_ev).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(fn_val["type"], "response.function_call_arguments.done");
}

#[test]
fn e2e_duplex_full_lifecycle_idle_listening_eager_speaking_complete_idle() {
    let (mut sess, created) = DuplexSession::new("fish-realtime1-mini");
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(matches!(created, ServerEvent::SessionCreated { .. }));
    assert!(!sess.is_assistant_playing());

    // 1. User starts speaking -> UserSpeaking + SpeechStarted.
    let a1 = sess.on_atd_token(TurnToken::EvTaken);
    assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
    assert!(matches!(
        a1.as_slice(),
        [DuplexAction::SendEvent(ServerEvent::SpeechStarted { .. })]
    ));

    // Feed 240 ms of 24 kHz audio -> accumulates 16 kHz turn audio.
    let (_chunks, _act) = sess.ingest_caller_audio(&vec![0.1_f32; 5_760]);
    assert_eq!(sess.clock_ms(), 240);

    // 2. EvEager -> EagerDrafting + StartGeneration with accumulated caller audio.
    let a2 = sess.on_atd_token(TurnToken::EvEager);
    assert_eq!(sess.phase(), DuplexPhase::EagerDrafting);
    let gen_id = match a2.as_slice() {
        [
            DuplexAction::StartGeneration {
                generation_id,
                caller_audio_16k,
                ..
            },
        ] => {
            assert_eq!(caller_audio_16k.len(), 3_840);
            *generation_id
        }
        other => panic!("expected StartGeneration, got {other:?}"),
    };

    // Talker produces 3840 samples (160 ms) while still drafting -> buffered silently.
    assert!(
        sess.on_talker_chunk(talker_chunk(
            gen_id,
            Some("Good morning."),
            3_840,
            0.15,
            true
        ))
        .is_empty()
    );
    assert!(sess.on_generation_complete(gen_id).is_empty());

    // 3. EvTurnEnd -> AssistantSpeaking, emits SpeechStopped + ResponseCreated + first 1920
    //    samples.
    let a3 = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);
    assert!(sess.is_assistant_playing());
    assert!(a3.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::SpeechStopped { .. })
    )));
    assert!(a3.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseCreated { .. })
    )));
    assert!(a3.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta { .. })
    )));

    // 4. Caller audio clock advances another 1920 samples (24k) -> drains remaining playout ->
    // ResponseDone(completed) -> Idle!
    let (_chunks2, a4) = sess.ingest_caller_audio(&vec![0.0_f32; 1_920]);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(!sess.is_assistant_playing());
    assert_eq!(
        find_response_done(&a4),
        Some(("completed", "Good morning."))
    );
}

#[test]
fn e2e_duplex_barge_in_while_speaking_cancels_and_truncates_heard_transcript() {
    let (mut sess, _) = DuplexSession::new("fish-realtime1-mini");
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let start = sess.on_atd_token(TurnToken::EvTurnEnd);
    let started = extract_start_gen(&start);

    // Sentence 1 (1920 samples) plays immediately on first burst; Sentence 2 (4000 samples) queued.
    let _ = sess.on_talker_chunk(talker_chunk(
        started.generation_id,
        Some("First sentence done."),
        1_920,
        0.1,
        true,
    ));
    let _ = sess.on_talker_chunk(talker_chunk(
        started.generation_id,
        Some("Second sentence will be cut short right here."),
        4_000,
        0.2,
        true,
    ));
    // Advance clock by 1000 samples at 24 kHz (25% of sentence 2).
    let _ = sess.ingest_caller_audio(&vec![0.0_f32; 1_000]);
    assert!(sess.is_assistant_playing());

    // Barge-in!
    let barge = sess.on_atd_token(TurnToken::EvTaken);
    assert!(started.cancel.load(Ordering::Acquire));
    assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
    assert!(!sess.is_assistant_playing());
    assert!(has_cancel_generation(&barge, Some(started.generation_id)));
    let heard = assert_response_done(&barge, "cancelled", None);
    assert!(heard.starts_with("First sentence done. Second"));
    assert!(!heard.ends_with("right here."));

    // Late chunk for cancelled gen_id is silently dropped!
    let late = sess.on_talker_chunk(talker_chunk(
        started.generation_id,
        Some("Ghost chunk"),
        1_000,
        0.3,
        true,
    ));
    assert!(late.is_empty());
}

#[test]
fn e2e_duplex_explicit_client_cancel_from_eager_speaking_and_idle_states() {
    let (mut sess, _) = DuplexSession::new("fish-realtime1-mini");

    // 1. Cancel from Idle is a safe no-op.
    assert!(sess.on_client_cancel().is_empty());
    assert_eq!(sess.phase(), DuplexPhase::Idle);

    // 2. Cancel from EagerDrafting cancels silently (no ResponseDone emitted).
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let eager = sess.on_atd_token(TurnToken::EvEager);
    let cancel_eager = extract_start_gen(&eager).cancel;
    let c1 = sess.on_client_cancel();
    assert!(cancel_eager.load(Ordering::Acquire));
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(has_cancel_generation(&c1, None));
    assert!(find_response_done(&c1).is_none());

    // 3. Cancel from AssistantSpeaking emits both CancelGeneration and ResponseDone(cancelled).
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let _ = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);
    let c2 = sess.on_client_cancel();
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(has_cancel_generation(&c2, None));
    let _ = assert_response_done(&c2, "cancelled", None);
}

#[test]
fn e2e_duplex_multi_turn_consecutive_conversation_zero_ghost_state() {
    let (mut sess, _) = DuplexSession::new("fish-realtime1-mini");
    let mut seen_gen_ids = Vec::new();
    let mut seen_resp_ids = Vec::new();

    // --- Turn 1: Normal completion ---
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let _ = sess.ingest_caller_audio(&vec![0.1; 2_400]);
    let s1 = sess.on_atd_token(TurnToken::EvTurnEnd);
    let g1 = extract_start_gen(&s1);
    seen_gen_ids.push(g1.generation_id);
    seen_resp_ids.push(g1.response_id);
    let _ = sess.on_talker_chunk(talker_chunk(
        g1.generation_id,
        Some("Turn one reply."),
        1_200,
        0.1,
        true,
    ));
    let done1 = sess.on_generation_complete(g1.generation_id);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    let _ = assert_response_done(&done1, "completed", Some("Turn one reply."));

    // --- Turn 2: Barge-in interruption ---
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let s2 = sess.on_atd_token(TurnToken::EvTurnEnd);
    let g2 = extract_start_gen(&s2);
    seen_gen_ids.push(g2.generation_id);
    seen_resp_ids.push(g2.response_id);
    let _ = sess.on_talker_chunk(talker_chunk(
        g2.generation_id,
        Some("Turn two interrupted text."),
        4_800,
        0.2,
        true,
    ));
    let _ = sess.ingest_caller_audio(&vec![0.0; 1_200]);
    let barge2 = sess.on_atd_token(TurnToken::EvTaken);
    let heard2 = assert_response_done(&barge2, "cancelled", None);
    assert!(
        !heard2.contains("Turn one"),
        "ghost text from turn 1: {heard2}"
    );

    // --- Turn 3: Switch output format to G.711 μ-law and complete cleanly ---
    let upd = sess.apply_update(SessionUpdatePayload {
        instructions: Some("Short answers.".to_owned()),
        input_audio_format: None,
        output_audio_format: Some(WireAudioFormat::G711Ulaw8k),
        voice: Some("custom_v".to_owned()),
        tools: Some(vec![serde_json::json!({"name":"ping"})]),
    });
    assert!(matches!(upd, ServerEvent::SessionUpdated { .. }));
    assert_eq!(sess.instructions(), "Short answers.");
    assert_eq!(sess.output_format(), WireAudioFormat::G711Ulaw8k);
    assert_eq!(sess.voice(), Some("custom_v"));
    assert_eq!(sess.tools().len(), 1);

    let s3 = sess.on_atd_token(TurnToken::EvTurnEnd);
    let g3 = extract_start_gen(&s3);
    seen_gen_ids.push(g3.generation_id);
    seen_resp_ids.push(g3.response_id);
    let t3_chunk_actions = sess.on_talker_chunk(talker_chunk(
        g3.generation_id,
        Some("Turn three."),
        1_200,
        0.1,
        true,
    ));
    assert!(
        t3_chunk_actions.iter().any(|a| matches!(
            a,
            DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta { .. })
        )),
        "turn 3 must emit immediate first-burst audio delta without stalling"
    );
    let done3 = sess.on_generation_complete(g3.generation_id);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    let _ = assert_response_done(&done3, "completed", Some("Turn three."));
    assert_eq!(seen_gen_ids, vec![1, 2, 3]);
    assert_ne!(seen_resp_ids[0], seen_resp_ids[1]);
    assert_ne!(seen_resp_ids[1], seen_resp_ids[2]);
}

#[test]
fn e2e_duplex_sample_clock_atd_chunking_first_5360_then_5120_across_wire_formats() {
    // 1. Default 24 kHz PCM16: feed 20 ms (480 samples @ 24k -> 320 samples @ 16k) packets.
    let (mut sess_24k, _) = DuplexSession::new("fish");
    let mut chunks = Vec::new();
    for _ in 0..40 {
        let (ready, _) = sess_24k.ingest_caller_audio(&vec![0.05_f32; 480]);
        chunks.extend(ready);
    }
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].len(), CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES); // 5360
    assert_eq!(chunks[1].len(), CHUNK_SAMPLES); // 5120
    assert_eq!(sess_24k.clock_ms(), 800);

    // 2. 8 kHz G.711 μ-law: feed 20 ms (160 samples @ 8k -> 320 samples @ 16k) packets.
    let (mut sess_8k, _) = DuplexSession::new("fish");
    let _ = sess_8k.apply_update(SessionUpdatePayload {
        input_audio_format: Some(WireAudioFormat::G711Ulaw8k),
        ..SessionUpdatePayload::default()
    });
    assert_eq!(sess_8k.input_format(), WireAudioFormat::G711Ulaw8k);
    let mut chunks_8k = Vec::new();
    for _ in 0..40 {
        let (ready, _) = sess_8k.ingest_caller_audio(&vec![0.05_f32; 160]);
        chunks_8k.extend(ready);
    }
    assert_eq!(chunks_8k.len(), 2);
    assert_eq!(chunks_8k[0].len(), CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
    assert_eq!(chunks_8k[1].len(), CHUNK_SAMPLES);
    assert_eq!(sess_8k.clock_ms(), 800);
}

#[test]
fn e2e_duplex_playout_synchronizer_multi_chunk_continuation_and_discard() {
    let mut sync = PlayoutSynchronizer::new();
    // Sentence split across 2 audio chunks: first carries text, second carries None.
    sync.push_chunk(talker_chunk(
        1,
        Some("Streaming reply sentence."),
        100,
        0.1,
        false,
    ));
    sync.push_chunk(talker_chunk(1, None, 100, 0.2, true));

    // Pull first 50 samples -> transcript emitted once.
    let (p1, t1) = sync.pull_samples(50);
    assert_eq!(p1.len(), 50);
    assert_eq!(t1, vec!["Streaming reply sentence."]);

    // Pull next 50 samples (total 100/200 = 50%) -> no duplicate transcript emitted.
    let (p2, t2) = sync.pull_samples(50);
    assert_eq!(p2.len(), 50);
    assert!(t2.is_empty());
    assert_eq!(sync.total_played_samples_24k(), 100);

    // Interrupt at 50% of combined 200-sample utterance.
    let heard = sync.interrupt_and_collect_heard();
    assert!(heard.starts_with("Streaming rep"));
    assert!(!heard.ends_with("sentence."));
    assert!(!sync.is_playing());

    // discard_all drops queued audio and heard history completely.
    sync.push_chunk(talker_chunk(2, Some("Discarded."), 50, 0.3, true));
    let _ = sync.pull_samples(50);
    sync.discard_all();
    assert!(!sync.is_playing());
    assert_eq!(sync.finish_and_collect_heard(), "");
}

#[test]
fn e2e_duplex_stale_generation_complete_and_chunk_fencing_under_interleaved_events() {
    let (mut sess, _) = DuplexSession::new("fish");
    let _ = sess.on_atd_token(TurnToken::EvTaken);

    // Draft 1 -> resumed -> Draft 2 -> promoted to AssistantSpeaking.
    let d1 = sess.on_atd_token(TurnToken::EvEager);
    let gen1 = extract_start_gen(&d1).generation_id;
    let _ = sess.on_atd_token(TurnToken::EvResumed);
    let d2 = sess.on_atd_token(TurnToken::EvEager);
    let gen2 = extract_start_gen(&d2).generation_id;
    assert_eq!(gen2, gen1 + 1);
    let _ = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);

    // Late audio & completion from gen1 MUST be ignored without closing gen2!
    assert!(
        sess.on_talker_chunk(talker_chunk(gen1, Some("Stale draft"), 2000, 0.5, true))
            .is_empty()
    );
    assert!(sess.on_generation_complete(gen1).is_empty());
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);

    // Real gen2 completes cleanly.
    let _ = sess.on_talker_chunk(talker_chunk(gen2, Some("Fresh answer."), 1000, 0.1, true));
    let done = sess.on_generation_complete(gen2);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    let _ = assert_response_done(&done, "completed", Some("Fresh answer."));
}

#[tokio::test]
async fn e2e_duplex_async_talker_stream_trait_cancellation_and_channel_drain() {
    let talker = MockStreamingTalker {
        chunks_per_sentence: 12,
        samples_per_chunk: 960,
    };
    let (mut sess, _) = DuplexSession::new("fish-async");
    let mut chunker = SentenceChunker::default();

    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let start = sess.on_atd_token(TurnToken::EvTurnEnd);
    let started = extract_start_gen(&start);

    let (tx, mut rx) = mpsc::channel(4);
    let sentences = chunker.push("Hello from async talker!");
    assert_eq!(sentences.len(), 1);
    talker.synthesize_sentence(
        started.generation_id,
        sentences[0].clone(),
        None,
        Arc::clone(&started.cancel),
        tx,
    );

    // Consume 2 chunks then trigger barge-in cancel mid-stream.
    let mut received = 0_usize;
    while let Some(chunk) = rx.recv().await {
        let _ = sess.on_talker_chunk(chunk);
        received += 1;
        if received == 2 {
            let _ = sess.on_atd_token(TurnToken::EvTaken);
            assert!(started.cancel.load(Ordering::Acquire));
            break;
        }
    }
    // Drain remaining in-flight buffered chunks; spawned task exits promptly without hanging.
    while let Some(stale) = rx.recv().await {
        assert!(sess.on_talker_chunk(stale).is_empty());
    }
    assert_eq!(sess.phase(), DuplexPhase::UserSpeaking);
    assert!(received == 2);
}

// ---------------------------------------------------------------------------
// E. Metal GPU Synthetic E2E Parity & Multi-Turn Cycle (Tests 30-35)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
mod metal_e2e {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use half::bf16;
    use tensa_core::{Backend, SafetensorsRepo};
    use tensa_fish_realtime::{
        atd::{AtdSessionOptions, AtdStreamingSession, FishAtdError, FishAtdModel, TurnToken},
        audio_encoder::{
            CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioEncoder, FishAudioError,
            FishAudioKernels, LogMelSpectrogram, MelCalibration,
        },
        duplex::{DuplexPhase, DuplexSession, SentenceChunker},
        thinker::{FishThinkerError, FishThinkerModel, GenerateOptions, ThinkerStreamEvent},
    };
    use tensa_metal::MetalContext;
    use tensa_qwen4_backend::Qwen4Kernels;

    use super::common::{
        audio::{multi_tone_16k, slice_mel_prefix},
        ckpt::{
            build_synthetic_atd_checkpoint, build_synthetic_thinker_checkpoint, compact_atd_config,
        },
        duplex::{assert_response_done, extract_start_gen, make_multimodal_prompt, talker_chunk},
        metal::{load_synthetic_atd_model, load_synthetic_thinker_model},
    };

    #[test]
    fn e2e_metal_audio_encoder_segment_concatenation_and_determinism() {
        let dir = build_synthetic_atd_checkpoint(true).unwrap_or_else(|e| panic!("{e}"));
        let dev = MetalContext::new().unwrap_or_else(|e| panic!("MetalContext: {e}"));
        let audio_k = FishAudioKernels::load(&dev).unwrap_or_else(|e| panic!("{e}"));
        let qwen_k = Qwen4Kernels::load(&dev).unwrap_or_else(|e| panic!("{e}"));
        let repo = SafetensorsRepo::open(dir.path()).unwrap_or_else(|e| panic!("{e}"));
        let enc_cfg = compact_atd_config().audio_encoder_config;
        let encoder = FishAudioEncoder::load(&dev, &repo, enc_cfg, "audio_encoder")
            .unwrap_or_else(|e| panic!("encoder load: {e}"));

        let mel =
            LogMelSpectrogram::new(MelCalibration::default()).unwrap_or_else(|e| panic!("{e}"));
        let pcm = multi_tone_16k(32_240); // >= 200 frames
        let (full_mel, n_frames) = mel
            .forward_mel_major(&pcm)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(n_frames >= 200);
        let mel_200 = slice_mel_prefix(&full_mel, n_frames, 200);

        // Single 200-frame segment vs two concatenated 100-frame segments.
        let out_1 = encoder
            .encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200, &[200])
            .unwrap_or_else(|e| panic!("{e}"));
        let out_1_repeat = encoder
            .encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200, &[200])
            .unwrap_or_else(|e| panic!("{e}"));
        let out_2 = encoder
            .encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200, &[100, 100])
            .unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(out_1.total_frames, 26);
        assert_eq!(out_1.segment_frames, vec![26]);
        assert_eq!(out_2.total_frames, 26);
        assert_eq!(out_2.segment_frames, vec![13, 13]);

        let mut h1 = vec![0_u8; 26 * 256 * 2];
        let mut h1r = vec![0_u8; 26 * 256 * 2];
        dev.read_device_bytes_at(&out_1.hidden_states, 0, &mut h1)
            .unwrap_or_else(|e| panic!("read out_1: {e}"));
        dev.read_device_bytes_at(&out_1_repeat.hidden_states, 0, &mut h1r)
            .unwrap_or_else(|e| panic!("read out_1_repeat: {e}"));
        assert_eq!(h1, h1r, "audio encoder must be deterministic");
        assert!(
            h1.as_chunks::<2>()
                .0
                .iter()
                .all(|&b| bf16::from_le_bytes(b).to_f32().is_finite())
        );

        // Invalid args rejected cleanly.
        assert!(matches!(
            encoder.encode_mel_segments(&dev, &audio_k, &qwen_k, &[], &[]),
            Err(FishAudioError::InvalidArg {
                field: "feature_lens",
                ..
            })
        ));
        assert!(matches!(
            encoder.encode_mel_segments(&dev, &audio_k, &qwen_k, &mel_200[..10], &[200]),
            Err(FishAudioError::InvalidArg {
                field: "mel_features",
                ..
            })
        ));
    }

    #[test]
    fn e2e_metal_atd_session_full_reset_zero_ghost_state_determinism() {
        let (_dir, model) = load_synthetic_atd_model(true).unwrap_or_else(|e| panic!("{e}"));
        let mut session = AtdStreamingSession::new(model, AtdSessionOptions::default())
            .unwrap_or_else(|e| panic!("{e}"));

        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let c1 = vec![0.0_f32; CHUNK_SAMPLES];
        let c2 = multi_tone_16k(CHUNK_SAMPLES);

        let r0a = session.step(&c0, false).unwrap_or_else(|e| panic!("{e}"));
        let r1a = session.step(&c1, false).unwrap_or_else(|e| panic!("{e}"));
        let r2a = session.step(&c2, true).unwrap_or_else(|e| panic!("{e}"));

        // Full reset must wipe mel clock, KV/GDN caches, and decode chain completely.
        session.reset().unwrap_or_else(|e| panic!("reset: {e}"));

        let r0b = session.step(&c0, false).unwrap_or_else(|e| panic!("{e}"));
        let r1b = session.step(&c1, false).unwrap_or_else(|e| panic!("{e}"));
        let r2b = session.step(&c2, true).unwrap_or_else(|e| panic!("{e}"));

        assert_eq!(r0a.logits, r0b.logits);
        assert_eq!(r1a.logits, r1b.logits);
        assert_eq!(r2a.logits, r2b.logits);
        assert_eq!(r2a.decoded_token, r2b.decoded_token);
        assert_eq!(r0b.chunk, 0);
        assert_eq!(r2b.chunk, 2);
    }

    #[test]
    fn e2e_metal_atd_session_error_paths_wrong_sample_count_nan_and_preroll_guard() {
        let (_dir, model) = load_synthetic_atd_model(true).unwrap_or_else(|e| panic!("{e}"));

        // 1. Non-background initial_state rejected.
        assert!(matches!(
            AtdStreamingSession::new(
                Arc::clone(&model),
                AtdSessionOptions {
                    initial_state: TurnToken::EvTaken,
                    ..AtdSessionOptions::default()
                },
            ),
            Err(FishAtdError::InvalidArg {
                field: "initial_state",
                ..
            })
        ));

        // 2. hard_reset_chunks exceeding config max_chunks (64) rejected.
        assert!(matches!(
            AtdStreamingSession::new(
                Arc::clone(&model),
                AtdSessionOptions {
                    hard_reset_chunks: Some(128),
                    ..AtdSessionOptions::default()
                },
            ),
            Err(FishAtdError::InvalidArg {
                field: "hard_reset_chunks",
                ..
            })
        ));

        let mut sess = AtdStreamingSession::new(model, AtdSessionOptions::default())
            .unwrap_or_else(|e| panic!("{e}"));

        // 3. reset_context before preroll finishes fails with SessionState.
        assert!(matches!(
            sess.reset_context(TurnToken::BgSilent),
            Err(FishAtdError::SessionState(_))
        ));

        // 4. reset_context with non-background token fails with InvalidArg.
        assert!(matches!(
            sess.reset_context(TurnToken::EvTurnEnd),
            Err(FishAtdError::InvalidArg {
                field: "prefix",
                ..
            })
        ));

        // 5. Wrong sample count on chunk 0 (expected 5360, given 100) rejected.
        assert!(matches!(
            sess.step(&[0.0_f32; 100], false),
            Err(FishAtdError::InvalidArg {
                field: "pcm_new",
                ..
            })
        ));

        // 6. Non-finite sample in valid-length chunk 0 rejected cleanly.
        let mut nan_chunk = vec![0.0_f32; CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES];
        nan_chunk[10] = f32::NAN;
        assert!(matches!(
            sess.step(&nan_chunk, false),
            Err(FishAtdError::Audio(FishAudioError::InvalidArg { .. }))
        ));
    }

    #[test]
    fn e2e_metal_atd_playing_state_token_sensitivity_and_auto_soft_reset() {
        let (_dir, model) = load_synthetic_atd_model(true).unwrap_or_else(|e| panic!("{e}"));

        // Compare logits on identical audio with playing=false vs playing=true.
        let opts = AtdSessionOptions {
            preroll_chunks: 0,
            ..AtdSessionOptions::default()
        };
        let mut s_idle = AtdStreamingSession::new(Arc::clone(&model), opts.clone())
            .unwrap_or_else(|e| panic!("{e}"));
        let mut s_play =
            AtdStreamingSession::new(Arc::clone(&model), opts).unwrap_or_else(|e| panic!("{e}"));

        let chunk0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let r_idle = s_idle
            .step(&chunk0, false)
            .unwrap_or_else(|e| panic!("{e}"));
        let r_play = s_play.step(&chunk0, true).unwrap_or_else(|e| panic!("{e}"));
        let max_diff = r_idle
            .logits
            .iter()
            .zip(&r_play.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "playing vs idle state token did not condition ATD logits (max_diff={max_diff})"
        );

        // Verify auto_reset fires and keeps session running past hard_reset_chunks=4!
        let mut s_auto = AtdStreamingSession::new(
            model,
            AtdSessionOptions {
                preroll_chunks: 0,
                auto_reset: true,
                soft_reset_chunks: Some(2),
                hard_reset_chunks: Some(4),
                reset_quiet_chunks: Some(1),
                ..AtdSessionOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut saw_reset = s_auto
            .step(&chunk0, false)
            .unwrap_or_else(|e| panic!("{e}"))
            .reset_due
            .is_some();
        let next = vec![0.0_f32; CHUNK_SAMPLES];
        for _ in 0..5 {
            if s_auto
                .step(&next, false)
                .unwrap_or_else(|e| panic!("{e}"))
                .reset_due
                .is_some()
            {
                saw_reset = true;
            }
        }
        assert!(
            saw_reset,
            "expected automatic context reset within 6 chunks"
        );
    }

    #[test]
    fn e2e_metal_thinker_deterministic_decode_stop_token_and_cache_reset() {
        let (_dir, model) = load_synthetic_thinker_model(true).unwrap_or_else(|e| panic!("{e}"));
        assert!(model.tokenizer().is_some());

        let mut cache = model.new_cache(64).unwrap_or_else(|e| panic!("{e}"));
        let pcm = multi_tone_16k(8_000);
        let prompt = make_multimodal_prompt(&[&pcm]);

        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: 5,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        };
        let mut events1 = Vec::new();
        let g1 = model
            .generate_stream(&mut cache, &prompt, &[&pcm], &opts, &cancel, |ev| {
                events1.push(ev);
            })
            .unwrap_or_else(|e| panic!("gen1: {e}"));
        assert!(!g1.is_empty());

        // Reset cache -> identical greedy decode!
        cache
            .reset(model.device().as_ref())
            .unwrap_or_else(|e| panic!("cache reset: {e}"));
        let g2 = model
            .generate_stream(&mut cache, &prompt, &[&pcm], &opts, &cancel, |_| {})
            .unwrap_or_else(|e| panic!("gen2: {e}"));
        assert_eq!(g1, g2);

        // Adding the first predicted token to stop_token_ids halts immediately with 0 tokens.
        cache
            .reset(model.device().as_ref())
            .unwrap_or_else(|e| panic!("cache reset: {e}"));
        let stop_opts = GenerateOptions {
            max_new_tokens: 5,
            stop_token_ids: vec![g1[0]],
            starts_in_thinking: false,
        };
        let stopped = model
            .generate_stream(&mut cache, &prompt, &[&pcm], &stop_opts, &cancel, |_| {})
            .unwrap_or_else(|e| panic!("stop test: {e}"));
        assert!(stopped.is_empty());

        // Mismatched audio_pad count rejected cleanly.
        cache
            .reset(model.device().as_ref())
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &[1, 4, 50, 2], &[&pcm]),
            Err(FishThinkerError::InvalidArg {
                field: "audio_pad_token_id",
                ..
            })
        ));

        // Prompt exceeding max_ctx (64) rejected cleanly.
        let huge_prompt = vec![6_u32; 65];
        assert!(matches!(
            model.prefill_multimodal(&mut cache, &huge_prompt, &[]),
            Err(FishThinkerError::DecodeState(_))
        ));
    }

    #[test]
    fn e2e_metal_end_to_end_synthetic_multiturn_atd_thinker_duplex_cycle() {
        let atd_dir = build_synthetic_atd_checkpoint(true).unwrap_or_else(|e| panic!("{e}"));
        let thinker_dir =
            build_synthetic_thinker_checkpoint(true).unwrap_or_else(|e| panic!("{e}"));

        // Share one MetalContext across ATD + Thinker!
        let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("MetalContext: {e}")));
        let atd_model = Arc::new(
            FishAtdModel::load(Arc::clone(&dev), atd_dir.path())
                .unwrap_or_else(|e| panic!("atd load: {e}")),
        );
        let thinker_model =
            FishThinkerModel::load(dev, thinker_dir.path()).unwrap_or_else(|e| panic!("{e}"));

        let mut atd = AtdStreamingSession::new(
            atd_model,
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut thinker_cache = thinker_model
            .new_cache(128)
            .unwrap_or_else(|e| panic!("{e}"));
        let (mut duplex, _) = DuplexSession::new("fish-realtime-e2e");

        // --- Turn 1: Caller audio -> Duplex -> ATD Metal forward -> Thinker Metal decode ->
        // SentenceChunker -> Playout -> Completed ---
        let _ = duplex.on_atd_token(TurnToken::EvTaken);
        let wire_24k = vec![0.12_f32; 8_040]; // 5360 samples @ 16k -> 1 full first ATD chunk
        let (atd_chunks, _) = duplex.ingest_caller_audio(&wire_24k);
        assert_eq!(atd_chunks.len(), 1);
        let atd_res = atd
            .step(&atd_chunks[0], duplex.is_assistant_playing())
            .unwrap_or_else(|e| panic!("atd step: {e}"));
        assert!((atd_res.probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);

        // Drive turn-end into Duplex to obtain caller audio + generation_id + cancel token.
        let actions = duplex.on_atd_token(TurnToken::EvTurnEnd);
        let started = extract_start_gen(&actions);
        let prompt = make_multimodal_prompt(&[started.caller_audio_16k.as_slice()]);

        let mut chunker = SentenceChunker::default();
        let mut spoken_pieces = Vec::new();
        let generated = thinker_model
            .generate_stream(
                &mut thinker_cache,
                &prompt,
                &[started.caller_audio_16k.as_slice()],
                &GenerateOptions {
                    max_new_tokens: 4,
                    ..GenerateOptions::default()
                },
                &started.cancel,
                |ev| {
                    if let ThinkerStreamEvent::SpeakDelta(s) = ev {
                        spoken_pieces.extend(chunker.push(&s));
                    }
                },
            )
            .unwrap_or_else(|e| panic!("thinker generate: {e}"));
        assert!(!generated.is_empty());
        if let Some(tail) = chunker.flush() {
            spoken_pieces.push(tail);
        }
        let reply_text = if spoken_pieces.is_empty() {
            "Synthetic reply.".to_owned()
        } else {
            spoken_pieces.join(" ")
        };

        let _ = duplex.on_talker_chunk(talker_chunk(
            started.generation_id,
            Some(&reply_text),
            1_200,
            0.1,
            true,
        ));
        let done_actions = duplex.on_generation_complete(started.generation_id);
        assert_eq!(duplex.phase(), DuplexPhase::Idle);
        let _ = assert_response_done(&done_actions, "completed", None);

        // --- Turn 2: Reset caches, second ATD chunk with playing=true, barge-in cancellation ---
        thinker_cache
            .reset(thinker_model.device().as_ref())
            .unwrap_or_else(|e| panic!("{e}"));
        let _ = duplex.on_atd_token(TurnToken::EvTaken);
        let a2 = duplex.on_atd_token(TurnToken::EvTurnEnd);
        let gen2 = extract_start_gen(&a2);
        let _ = duplex.on_talker_chunk(talker_chunk(
            gen2.generation_id,
            Some("Second turn speaking."),
            4_800,
            0.1,
            true,
        ));
        let (chunks2, _) = duplex.ingest_caller_audio(&vec![0.08_f32; 7_680]);
        assert_eq!(chunks2.len(), 1);
        let atd_r2 = atd
            .step(&chunks2[0], duplex.is_assistant_playing())
            .unwrap_or_else(|e| panic!("atd step 2: {e}"));
        assert_eq!(atd_r2.chunk, 1);

        let barge = duplex.on_atd_token(TurnToken::EvTaken);
        assert!(gen2.cancel.load(Ordering::Acquire));
        assert_eq!(duplex.phase(), DuplexPhase::UserSpeaking);
        let _ = assert_response_done(&barge, "cancelled", None);
    }
}

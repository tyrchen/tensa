//! Standalone deep end-to-end integration tests for `fish-atd` (Domain D33 of `clade:VP-50`).
//!
//! Covers exhaustive `TurnToken` taxonomy & serde, `FishAtdConfig` validation, `TwoChunkAggregator`
//! threshold/cooldown/voice-rearm/tie-break/reset invariants, `TurnStateMachine` full transition
//! matrix & rapid barge-in oscillations, `SessionResetPolicy` soft/hard boundaries & prefix
//! tracking, composed multi-turn decode chains, and Metal GPU synthetic `AtdStreamingSession`
//! streaming, preroll, `playing` conditioning, manual reset recovery, and full reset determinism.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]
#![allow(clippy::disallowed_methods)]

use std::collections::HashSet;

use tensa_fish_realtime::{
    atd::{
        ALL_TURN_TOKENS, AggregatorParams, AtdRopeParams, AtdSessionOptions, CHUNK_TOKENS,
        ChunkResult, DecodeDefaults, EVENT_TOKENS, FishAtdConfig, FishAtdError, FishAtdTextConfig,
        HARD_RESET_CHUNKS, RESET_QUIET_CHUNKS, SOFT_RESET_CHUNKS, SessionReset, SessionResetPolicy,
        StateTokenIds, TurnDetectionConfig, TurnStateMachine, TurnToken, TwoChunkAggregator,
    },
    audio_encoder::{FishAudioEncoderConfig, MelCalibration},
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn probs_with(entries: &[(TurnToken, f32)]) -> [f32; 8] {
    let mut p = [0.0_f32; 8];
    for &(tok, val) in entries {
        p[tok.index()] = val;
    }
    p
}

fn valid_compact_atd_config() -> FishAtdConfig {
    FishAtdConfig {
        audio_encoder_config: FishAudioEncoderConfig {
            num_mel_bins: 128,
            d_model: 128,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 256,
            downsample_hidden_size: 8,
            output_dim: 256,
            proj_hidden_dim: Some(128),
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 4096,
            pe_mode: "rope".to_owned(),
            rope_base: 10_000,
            attention_segment_mode: "sample".to_owned(),
            attention_window_size: Some([255, 0]),
            first_layer_attention_window_size: None,
            conv_block_limit: 500,
            scale_embedding: false,
        },
        text_config: FishAtdTextConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 32,
            layer_types: vec!["linear_attention".to_owned(), "full_attention".to_owned()],
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            attn_output_gate: true,
            layernorm_zero_centered_gamma: true,
            use_qk_norm: true,
            rms_norm_eps: 1e-6,
            rope_parameters: AtdRopeParams::default(),
            tie_word_embeddings: true,
        },
        turn_detection: TurnDetectionConfig {
            chunk_duration_sec: 0.32,
            tokens_per_chunk: 8,
            audio_slots_per_chunk: 4,
            chunk_frames: 300,
            chunk_encoder_frames: [35, 39],
            preroll_chunks: 4,
            max_chunks: 64,
            turn_token_ids: (0..8).collect(),
            state_token_ids: StateTokenIds {
                playing: 10,
                idle: 11,
            },
            turn_slot_token_id: 12,
            audio_start_token_id: 13,
            audio_end_token_id: 14,
            audio_pad_token_id: 15,
            mel_calibration: MelCalibration::default(),
            decode_defaults: DecodeDefaults {
                soft_reset_chunks: 20,
                hard_reset_chunks: 64,
                ..DecodeDefaults::default()
            },
        },
    }
}

// ============================================================================
// A. TurnToken Taxonomy & FishAtdConfig Validation (3)
// ============================================================================

#[test]
fn e2e_turn_token_exhaustive_index_roundtrip_and_partition() {
    assert_eq!(ALL_TURN_TOKENS.len(), 8);
    assert_eq!(EVENT_TOKENS.len(), 5);

    let mut bg_count = 0_usize;
    let mut ev_count = 0_usize;
    for (idx, &tok) in ALL_TURN_TOKENS.iter().enumerate() {
        assert_eq!(tok.index(), idx);
        assert_eq!(TurnToken::from_index(idx), Some(tok));
        assert_ne!(tok.is_background(), tok.is_event());
        if tok.is_background() {
            bg_count += 1;
            assert!(tok.event_index().is_none());
            assert_eq!(tok.class_background(), tok);
        } else {
            ev_count += 1;
            let ei = tok
                .event_index()
                .unwrap_or_else(|| panic!("missing event_index"));
            assert_eq!(EVENT_TOKENS[ei], tok);
            assert!(tok.class_background().is_background());
        }
    }
    assert_eq!(bg_count, 3);
    assert_eq!(ev_count, 5);
    for oob in [8_usize, 9, 100, usize::MAX] {
        assert_eq!(TurnToken::from_index(oob), None);
    }

    assert_eq!(TurnToken::EvEager.class_background(), TurnToken::BgSilent);
    assert_eq!(TurnToken::EvTurnEnd.class_background(), TurnToken::BgSilent);
    assert_eq!(TurnToken::EvTaken.class_background(), TurnToken::BgSpeak);
    assert_eq!(TurnToken::EvResumed.class_background(), TurnToken::BgSpeak);
    assert_eq!(
        TurnToken::EvBackchannel.class_background(),
        TurnToken::BgSpeak
    );
}

#[test]
fn e2e_turn_token_voice_classification_display_and_serde_roundtrip() -> TestResult {
    let expected_voice: HashSet<TurnToken> = [
        TurnToken::BgSpeak,
        TurnToken::EvTaken,
        TurnToken::EvResumed,
        TurnToken::EvBackchannel,
    ]
    .into_iter()
    .collect();

    let mut names = HashSet::new();
    for tok in ALL_TURN_TOKENS {
        assert_eq!(tok.is_voice(), expected_voice.contains(&tok));
        assert_eq!(tok.to_string(), tok.as_str());
        assert!(tok.as_str().starts_with("<|") && tok.as_str().ends_with("|>"));
        assert!(names.insert(tok.as_str()));

        let wire = serde_json::to_string(&tok)?;
        let back: TurnToken = serde_json::from_str(&wire)?;
        assert_eq!(back, tok);
    }
    Ok(())
}

#[test]
fn e2e_atd_config_serde_defaults_and_exhaustive_validation() -> TestResult {
    let dir = tempfile::tempdir()?;
    assert!(FishAtdConfig::load_from_dir(dir.path()).is_err());

    std::fs::write(dir.path().join("config.json"), "{corrupt")?;
    assert!(FishAtdConfig::load_from_dir(dir.path()).is_err());

    let base = valid_compact_atd_config();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&base)?,
    )?;
    let loaded = FishAtdConfig::load_from_dir(dir.path())?;
    assert_eq!(loaded.text_config.hidden_size, 256);

    // Dimension mismatch: output_dim != hidden_size.
    let mut bad_dim = base.clone();
    bad_dim.audio_encoder_config.output_dim = 128;
    assert!(bad_dim.validate().is_err());

    // Layer types mismatch.
    let mut bad_layers = base.clone();
    bad_layers.text_config.layer_types.pop();
    assert!(bad_layers.validate().is_err());

    // Inverted or wrong-width chunk_encoder_frames.
    let mut bad_inv = base.clone();
    bad_inv.turn_detection.chunk_encoder_frames = [39, 35];
    assert!(bad_inv.validate().is_err());
    let mut bad_span = base.clone();
    bad_span.turn_detection.chunk_encoder_frames = [34, 39];
    assert!(bad_span.validate().is_err());

    // Wrong turn_token_ids count.
    let mut bad_ids = base.clone();
    bad_ids.turn_detection.turn_token_ids.pop();
    assert!(bad_ids.validate().is_err());

    // Invalid nested mel calibration and audio encoder config propagate cleanly.
    let mut bad_mel = base.clone();
    bad_mel.turn_detection.mel_calibration.norm_scale = 0.0;
    assert!(bad_mel.validate().is_err());

    let mut bad_audio = base;
    bad_audio.audio_encoder_config.n_window = 25;
    assert!(bad_audio.validate().is_err());
    Ok(())
}

// ============================================================================
// B. TwoChunkAggregator Deep State Transitions & Cooldowns (6)
// ============================================================================

#[test]
fn e2e_aggregator_exact_threshold_boundaries_and_params_validation() -> TestResult {
    // Upper valid boundaries pass.
    let edge_ok = AggregatorParams {
        theta: 2.0,
        theta_ev: 1.0,
        tol: 0,
        voice_rearm: [false; 5],
    };
    edge_ok.validate()?;

    // from_defaults propagates DecodeDefaults validation.
    let ok_from_def = AggregatorParams::from_defaults(&DecodeDefaults::default())?;
    assert!((ok_from_def.theta - 0.6).abs() < 1e-6);

    let bad_def = DecodeDefaults {
        theta: f32::NAN,
        ..DecodeDefaults::default()
    };
    assert!(AggregatorParams::from_defaults(&bad_def).is_err());

    for (theta, theta_ev) in [
        (f32::NAN, 0.2),
        (-0.5, 0.2),
        (2.001, 0.2),
        (0.6, f32::NAN),
        (0.6, -0.1),
        (0.6, 1.001),
    ] {
        let p = AggregatorParams {
            theta,
            theta_ev,
            ..AggregatorParams::default()
        };
        assert!(matches!(p.validate(), Err(FishAtdError::InvalidArg { .. })));
    }

    // Score strictly below theta does not fire; score == theta fires on exact chunk.
    let mut agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        ..AggregatorParams::default()
    })?;
    let (t0, _) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.701), (TurnToken::EvEager, 0.299)]),
    );
    assert_eq!(t0, TurnToken::BgSilent);
    let (t1, _) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.70), (TurnToken::EvEager, 0.30)]),
    );
    assert_eq!(t1, TurnToken::BgSilent); // 0.299 + 0.30 = 0.599 < 0.6

    let (t2, r2) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.70), (TurnToken::EvEager, 0.30)]),
    );
    assert_eq!(t2, TurnToken::EvEager); // 0.30 + 0.30 = 0.60 >= 0.6
    assert_eq!(r2, Some("aggregator_fired"));
    Ok(())
}

#[test]
fn e2e_aggregator_cooldown_expiry_at_exact_tol_plus_one() -> TestResult {
    let mut agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        theta_ev: 0.2,
        tol: 2,
        voice_rearm: [false; 5],
    })?;

    // k=0: fire EvTurnEnd (anchor=0, last_ref=0).
    let (t0, _) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    assert_eq!(t0, TurnToken::EvTurnEnd);

    // k=1 (diff=1 <= tol=2) and k=2 (diff=2 <= tol=2): low prob < theta_ev does not extend
    // last_ref, and even if pk >= theta it would still be suppressed.
    let (t1, _) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.9), (TurnToken::EvTurnEnd, 0.1)]),
    );
    assert_eq!(t1, TurnToken::BgSilent);
    let (t2, _) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.9), (TurnToken::EvTurnEnd, 0.1)]),
    );
    assert_eq!(t2, TurnToken::BgSilent);

    // k=3 (diff = 3 - 0 = 3 > tol = 2): cooldown expired! Fires immediately on score >= 0.6.
    let (t3, r3) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.7), (TurnToken::BgSilent, 0.3)]),
    );
    assert_eq!(t3, TurnToken::EvTurnEnd);
    assert_eq!(r3, None);
    Ok(())
}

#[test]
fn e2e_aggregator_voice_rearm_selectivity_eager_vs_non_rearmed_events() -> TestResult {
    // Default voice_rearm enables ONLY EvEager (index 2), NOT EvTurnEnd (index 4).
    let mut agg_def = TwoChunkAggregator::new(AggregatorParams::default())?;
    let (t0, _) = agg_def.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    assert_eq!(t0, TurnToken::EvTurnEnd);
    // Voice arrives at k=1 (within tol=2).
    let (t1, _) = agg_def.step(
        TurnToken::BgSpeak,
        probs_with(&[(TurnToken::BgSpeak, 0.95)]),
    );
    assert_eq!(t1, TurnToken::BgSpeak);
    // k=2 (still within tol=2 of k=0): EvTurnEnd is NOT voice-rearmed -> remains suppressed!
    let (t2, r2) = agg_def.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.9), (TurnToken::BgSilent, 0.1)]),
    );
    assert_eq!(t2, TurnToken::BgSilent);
    assert_eq!(r2, Some("aggregator_suppressed"));

    // Custom voice_rearm = [true; 5] enables voice re-arming for EvTurnEnd too!
    let mut agg_all = TwoChunkAggregator::new(AggregatorParams {
        voice_rearm: [true; 5],
        ..AggregatorParams::default()
    })?;
    let _ = agg_all.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    let _ = agg_all.step(
        TurnToken::BgSpeak,
        probs_with(&[(TurnToken::BgSpeak, 0.95)]),
    );
    let (t2_rearmed, _) = agg_all.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.9), (TurnToken::BgSilent, 0.1)]),
    );
    assert_eq!(t2_rearmed, TurnToken::EvTurnEnd);
    Ok(())
}

#[test]
fn e2e_aggregator_multi_event_competition_score_pk_and_lexicographic_tie_break() -> TestResult {
    // 1. Higher 2-chunk sum wins even if lower current-chunk pk.
    let mut agg1 = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        ..AggregatorParams::default()
    })?;
    let _ = agg1.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.5), (TurnToken::EvEager, 0.5)]),
    );
    let (w1, _) = agg1.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::EvEager, 0.35), (TurnToken::EvTurnEnd, 0.65)]),
    );
    // EvEager sum = 0.85 > EvTurnEnd sum = 0.65 -> EvEager wins despite lower pk (0.35 < 0.65).
    assert_eq!(w1, TurnToken::EvEager);

    // 2. Equal 2-chunk sum (exact dyadic f32: 0.50 + 0.25 == 0.75 == 0.0 + 0.75) -> higher
    // current-chunk pk wins.
    let mut agg2 = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        ..AggregatorParams::default()
    })?;
    let _ = agg2.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.50), (TurnToken::EvEager, 0.50)]),
    );
    let (w2, _) = agg2.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::EvEager, 0.25), (TurnToken::EvTurnEnd, 0.75)]),
    );
    // Both sum to exact 0.75, but EvTurnEnd has pk=0.75 > EvEager pk=0.25 -> EvTurnEnd wins.
    assert_eq!(w2, TurnToken::EvTurnEnd);

    // 3. Equal score & equal pk -> lexicographically larger canonical token string wins:
    // "<|user_turn_taken|>" > "<|user_turn_resumed|>" > "<|user_turn_end_eager|>"
    // > "<|user_turn_end|>" > "<|user_backchannel|>"
    let mut agg3 = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.4,
        ..AggregatorParams::default()
    })?;
    let (w3, _) = agg3.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::EvResumed, 0.5), (TurnToken::EvEager, 0.5)]),
    );
    assert_eq!(w3, TurnToken::EvResumed);
    Ok(())
}

#[test]
fn e2e_aggregator_raw_event_suppression_maps_to_class_background_and_rule_tags() -> TestResult {
    let mut agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.8,
        ..AggregatorParams::default()
    })?;

    // Raw EvTaken with p=0.45 < theta=0.8 -> suppressed to BgSpeak.
    let (t0, r0) = agg.step(
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.45), (TurnToken::BgSilent, 0.55)]),
    );
    assert_eq!(t0, TurnToken::BgSpeak);
    assert_eq!(r0, Some("aggregator_suppressed"));

    // Raw EvEager with p=0.45 < theta=0.8 -> suppressed to BgSilent.
    let mut agg2 = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.8,
        ..AggregatorParams::default()
    })?;
    let (t1, r1) = agg2.step(
        TurnToken::EvEager,
        probs_with(&[(TurnToken::EvEager, 0.45), (TurnToken::BgSilent, 0.55)]),
    );
    assert_eq!(t1, TurnToken::BgSilent);
    assert_eq!(r1, Some("aggregator_suppressed"));
    Ok(())
}

#[test]
fn e2e_aggregator_reset_idempotence_and_zero_history_leak() -> TestResult {
    let mut agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        ..AggregatorParams::default()
    })?;

    // Prime prev with 0.35 on EvEager and open cooldown on EvTaken.
    let _ = agg.step(
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.65), (TurnToken::EvEager, 0.35)]),
    );
    agg.reset();
    agg.reset(); // idempotent

    // After reset, 0.35 on EvEager must NOT sum with pre-reset 0.35!
    let (t0, r0) = agg.step(
        TurnToken::BgSilent,
        probs_with(&[(TurnToken::BgSilent, 0.65), (TurnToken::EvEager, 0.35)]),
    );
    assert_eq!(t0, TurnToken::BgSilent);
    assert_eq!(r0, None);

    // And EvTaken cooldown was cleared, so EvTaken fires cleanly on chunk 1.
    let (t1, _) = agg.step(
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.7), (TurnToken::BgSilent, 0.3)]),
    );
    assert_eq!(t1, TurnToken::EvTaken);
    Ok(())
}

// ============================================================================
// C. TurnStateMachine Exhaustive Grammar & Rapid Oscillations (6)
// ============================================================================

#[test]
fn e2e_state_machine_all_8_tokens_from_idle_before_and_after_voice() {
    // 1. Fresh idle (voice_since_commit == false).
    for tok in ALL_TURN_TOKENS {
        let mut sm = TurnStateMachine::new(2, 6, 1);
        let (out, rule) = sm.step(tok);
        match tok {
            TurnToken::BgSilent | TurnToken::BgSpeak | TurnToken::BgThirdParty => {
                assert_eq!((out, rule), (tok, None));
                assert!(!sm.in_turn());
            }
            TurnToken::EvBackchannel => {
                assert_eq!((out, rule), (TurnToken::EvBackchannel, None));
                assert!(!sm.in_turn());
            }
            TurnToken::EvTaken => {
                assert_eq!((out, rule), (TurnToken::EvTaken, None));
                assert!(sm.in_turn());
            }
            TurnToken::EvEager => {
                assert_eq!(
                    (out, rule),
                    (TurnToken::BgSilent, Some("orphan_eager_dropped"))
                );
                assert!(!sm.in_turn());
            }
            TurnToken::EvTurnEnd => {
                assert_eq!(
                    (out, rule),
                    (TurnToken::BgSilent, Some("orphan_turn_end_dropped"))
                );
                assert!(!sm.in_turn());
            }
            TurnToken::EvResumed => {
                assert_eq!(
                    (out, rule),
                    (TurnToken::BgSpeak, Some("resumed_on_no_turn_as_speak"))
                );
                assert!(sm.in_turn());
            }
        }
    }

    // 2. Idle AFTER BgSpeak (voice_since_commit == true): EvEager arms turn+pending; EvTurnEnd
    // commits cleanly without orphan drop!
    let mut sm_eager = TurnStateMachine::new(2, 6, 1);
    assert_eq!(
        sm_eager.step(TurnToken::BgSpeak),
        (TurnToken::BgSpeak, None)
    );
    assert!(!sm_eager.in_turn());
    assert_eq!(
        sm_eager.step(TurnToken::EvEager),
        (TurnToken::EvEager, None)
    );
    assert!(sm_eager.in_turn());
    assert!(sm_eager.is_pending_eager());

    let mut sm_end = TurnStateMachine::new(2, 6, 1);
    assert_eq!(sm_end.step(TurnToken::BgSpeak), (TurnToken::BgSpeak, None));
    assert_eq!(
        sm_end.step(TurnToken::EvTurnEnd),
        (TurnToken::EvTurnEnd, None)
    );
    assert!(!sm_end.in_turn());
}

#[test]
fn e2e_state_machine_rapid_barge_in_eager_resumed_oscillations() {
    let mut sm = TurnStateMachine::new(2, 6, 1);
    assert_eq!(sm.step(TurnToken::EvTaken), (TurnToken::EvTaken, None));

    for cycle in 0..5 {
        assert_eq!(sm.step(TurnToken::EvEager), (TurnToken::EvEager, None));
        assert!(sm.is_pending_eager());
        // Wait 2 silent chunks (1 short of confirmation=3), then user resumes speaking!
        assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
        assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
        assert!(sm.is_pending_eager());

        if cycle % 2 == 0 {
            assert_eq!(
                sm.step(TurnToken::BgSpeak),
                (TurnToken::EvResumed, Some("resumed_written"))
            );
        } else {
            assert_eq!(sm.step(TurnToken::EvResumed), (TurnToken::EvResumed, None));
        }
        assert!(sm.in_turn());
        assert!(!sm.is_pending_eager());
        assert_eq!(sm.n_no_onset(), 0);
    }

    // Final eager + 3 quiet chunks commits the turn cleanly.
    assert_eq!(sm.step(TurnToken::EvEager), (TurnToken::EvEager, None));
    assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
    assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
    assert_eq!(
        sm.step(TurnToken::BgSilent),
        (TurnToken::EvTurnEnd, Some("eager_confirm_turn_end"))
    );
    assert!(!sm.in_turn());
}

#[test]
fn e2e_state_machine_pending_eager_all_exit_paths() {
    // (a) Voice token EvTaken / EvBackchannel in pending -> rewritten to EvResumed.
    for voice_tok in [
        TurnToken::BgSpeak,
        TurnToken::EvTaken,
        TurnToken::EvBackchannel,
    ] {
        let mut sm = TurnStateMachine::new(2, 6, 1);
        let _ = sm.step(TurnToken::EvTaken);
        let _ = sm.step(TurnToken::EvEager);
        assert_eq!(
            sm.step(voice_tok),
            (TurnToken::EvResumed, Some("resumed_written"))
        );
        assert!(sm.in_turn() && !sm.is_pending_eager());
    }

    // (b) Explicit EvTurnEnd during pending commits immediately on chunk 1.
    let mut sm_end = TurnStateMachine::new(2, 6, 1);
    let _ = sm_end.step(TurnToken::EvTaken);
    let _ = sm_end.step(TurnToken::EvEager);
    assert_eq!(
        sm_end.step(TurnToken::EvTurnEnd),
        (TurnToken::EvTurnEnd, None)
    );
    assert!(!sm_end.in_turn() && !sm_end.is_pending_eager());

    // (c) BgThirdParty and duplicate EvEager both advance confirmation counter until commit.
    let mut sm_tp = TurnStateMachine::new(1, 6, 1); // confirm at 2 chunks
    let _ = sm_tp.step(TurnToken::EvTaken);
    let _ = sm_tp.step(TurnToken::EvEager);
    assert_eq!(
        sm_tp.step(TurnToken::BgThirdParty),
        (TurnToken::BgThirdParty, None)
    );
    assert!(sm_tp.is_pending_eager());
    assert_eq!(
        sm_tp.step(TurnToken::BgThirdParty),
        (TurnToken::EvTurnEnd, Some("eager_confirm_turn_end"))
    );
    assert!(!sm_tp.in_turn());
}

#[test]
fn e2e_state_machine_in_turn_masked_events_and_silence_timeout_disabled_at_zero() {
    let mut sm = TurnStateMachine::new(2, 0, 1); // max_silent_chunks == 0 disables timeout
    let _ = sm.step(TurnToken::EvTaken);

    for ev in [
        TurnToken::EvTaken,
        TurnToken::EvBackchannel,
        TurnToken::EvResumed,
    ] {
        // Advance silence counter first, then ensure masked voice event resets n_no_onset to 0.
        let _ = sm.step(TurnToken::BgSilent);
        assert_eq!(sm.n_no_onset(), 1);
        assert_eq!(
            sm.step(ev),
            (TurnToken::BgSpeak, Some("in_turn_event_masked"))
        );
        assert_eq!(sm.n_no_onset(), 0);
    }

    // With max_silent_chunks == 0, 50 silent chunks never force EvTurnEnd.
    for k in 1..=50 {
        assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
        assert!(sm.in_turn());
        assert_eq!(sm.n_no_onset(), k);
    }
}

#[test]
fn e2e_state_machine_silence_timeout_exact_boundary_reset_by_single_speak() {
    let mut sm = TurnStateMachine::new(2, 5, 1);
    let _ = sm.step(TurnToken::EvTaken);

    for _ in 0..4 {
        assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
    }
    assert_eq!(sm.n_no_onset(), 4);

    // Single BgSpeak resets silence counter to 0.
    assert_eq!(sm.step(TurnToken::BgSpeak), (TurnToken::BgSpeak, None));
    assert_eq!(sm.n_no_onset(), 0);

    // Another 4 silent chunks stay in turn; 5th fires silence_timeout_turn_end.
    for _ in 0..4 {
        assert_eq!(sm.step(TurnToken::BgSilent), (TurnToken::BgSilent, None));
    }
    assert!(sm.in_turn());
    assert_eq!(
        sm.step(TurnToken::BgSilent),
        (TurnToken::EvTurnEnd, Some("silence_timeout_turn_end"))
    );
    assert!(!sm.in_turn());
}

#[test]
fn e2e_state_machine_reset_idempotence_from_every_internal_state() {
    let mut sm = TurnStateMachine::new(2, 6, 1);
    let _ = sm.step(TurnToken::EvTaken);
    let _ = sm.step(TurnToken::EvEager);
    let _ = sm.step(TurnToken::BgSilent);
    assert!(sm.in_turn() && sm.is_pending_eager() && sm.n_no_onset() == 1);

    sm.reset();
    sm.reset(); // idempotent
    assert!(!sm.in_turn());
    assert!(!sm.is_pending_eager());
    assert_eq!(sm.n_no_onset(), 0);

    // voice_since_commit was cleared too -> orphan EvEager is dropped again.
    assert_eq!(
        sm.step(TurnToken::EvEager),
        (TurnToken::BgSilent, Some("orphan_eager_dropped"))
    );
}

// ============================================================================
// D. SessionResetPolicy & Composed Multi-Turn Decode Chain (5)
// ============================================================================

#[test]
fn e2e_reset_policy_validation_and_initial_state_rejection() {
    // hard_limit <= soft_limit rejected.
    assert!(SessionResetPolicy::new(10, 10, 2, TurnToken::BgSilent).is_err());
    assert!(SessionResetPolicy::new(5, 10, 2, TurnToken::BgSilent).is_err());

    // All 5 event tokens rejected as initial_state.
    for ev in EVENT_TOKENS {
        assert!(matches!(
            SessionResetPolicy::new(100, 50, 4, ev),
            Err(FishAtdError::InvalidArg {
                field: "initial_state",
                ..
            })
        ));
    }

    // All 3 background tokens accepted.
    for bg in [
        TurnToken::BgSilent,
        TurnToken::BgSpeak,
        TurnToken::BgThirdParty,
    ] {
        assert!(SessionResetPolicy::new(100, 50, 4, bg).is_ok());
    }
}

#[test]
fn e2e_reset_policy_soft_quiet_boundary_and_active_turn_deferral() -> TestResult {
    let mut pol = SessionResetPolicy::new(10, 4, 3, TurnToken::BgSilent)?;

    // Chunks 1..=4 (<= soft_limit=4) never fire quiet reset even when no_turn && quiet.
    for _ in 0..4 {
        assert_eq!(pol.check_after_chunk(TurnToken::BgSilent, true, 10), None);
    }
    // Chunk 5 (> soft_limit=4), but n_no_onset=2 < quiet_chunks=3 -> deferred.
    assert_eq!(pol.check_after_chunk(TurnToken::BgSilent, true, 2), None);
    // Chunk 6, no_turn=false (active turn) -> deferred even with n_no_onset=5.
    assert_eq!(pol.check_after_chunk(TurnToken::BgSilent, false, 5), None);
    // Chunk 7, no_turn=true && n_no_onset=3 -> fires "quiet" reset!
    assert_eq!(
        pol.check_after_chunk(TurnToken::BgSilent, true, 3),
        Some(SessionReset {
            reason: "quiet",
            prefix: TurnToken::BgSilent,
            ctx_chunks: 7,
        })
    );
    Ok(())
}

#[test]
fn e2e_reset_policy_prefix_tracking_ignores_events_and_set_ctx_chunks() -> TestResult {
    let mut pol = SessionResetPolicy::new(8, 3, 1, TurnToken::BgSilent)?;
    pol.set_ctx_chunks(3); // simulate preroll chunks already in context

    // Feed BgThirdParty then events -> last_background remains BgThirdParty!
    assert_eq!(
        pol.check_after_chunk(TurnToken::BgThirdParty, false, 0),
        None
    );
    assert_eq!(pol.check_after_chunk(TurnToken::EvTaken, false, 0), None);
    let due = pol.check_after_chunk(TurnToken::EvTurnEnd, true, 1);
    assert_eq!(
        due,
        Some(SessionReset {
            reason: "quiet",
            prefix: TurnToken::BgThirdParty,
            ctx_chunks: 6,
        })
    );

    // reset(None) restores constructor initial_state (BgSilent); reset(Some(BgSpeak)) overrides it.
    pol.reset(None);
    pol.set_ctx_chunks(7);
    let h1 = pol.check_after_chunk(TurnToken::EvTurnEnd, false, 0);
    assert_eq!(h1.map(|r| r.prefix), Some(TurnToken::BgSilent));

    pol.reset(Some(TurnToken::BgSpeak));
    pol.set_ctx_chunks(7);
    let h2 = pol.check_after_chunk(TurnToken::EvTurnEnd, false, 0);
    assert_eq!(h2.map(|r| r.prefix), Some(TurnToken::BgSpeak));
    Ok(())
}

#[test]
fn e2e_decode_chain_composed_multi_turn_realistic_conversation() -> TestResult {
    let mut agg = TwoChunkAggregator::new(AggregatorParams::default())?;
    let mut sm = TurnStateMachine::new(2, 4, 1);
    let mut pol = SessionResetPolicy::new(40, 18, 3, TurnToken::BgSilent)?;

    let mut turn_ends = 0_usize;
    let mut quiet_resets = 0_usize;
    let mut idle_quiet = 0_usize;

    let mut feed = |raw: TurnToken, probs: [f32; 8]| -> usize {
        let (a, _) = agg.step(raw, probs);
        let (d, _) = sm.step(a);
        if d == TurnToken::EvTurnEnd {
            turn_ends += 1;
        }
        if d.is_voice() || sm.in_turn() {
            idle_quiet = 0;
        } else {
            idle_quiet += 1;
        }
        let n_no = if sm.in_turn() {
            sm.n_no_onset()
        } else {
            idle_quiet
        };
        if let Some(res) = pol.check_after_chunk(raw, !sm.in_turn(), n_no) {
            if res.reason == "quiet" {
                quiet_resets += 1;
            }
            if !sm.in_turn() {
                agg.reset();
                sm.reset();
            }
        }
        turn_ends
    };

    let sil = probs_with(&[(TurnToken::BgSilent, 0.95)]);
    let spk = probs_with(&[(TurnToken::BgSpeak, 0.95)]);

    // Turn 1: clean EvTaken -> BgSpeak -> EvTurnEnd.
    feed(TurnToken::BgSilent, sil);
    feed(
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.85), (TurnToken::BgSpeak, 0.15)]),
    );
    feed(TurnToken::BgSpeak, spk);
    assert_eq!(
        feed(
            TurnToken::EvTurnEnd,
            probs_with(&[(TurnToken::EvTurnEnd, 0.85), (TurnToken::BgSilent, 0.15)]),
        ),
        1
    );

    // Turn 2: EvTaken -> EvEager -> resume -> EvEager -> 3 quiet confirm.
    feed(
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.85), (TurnToken::BgSpeak, 0.15)]),
    );
    feed(
        TurnToken::EvEager,
        probs_with(&[(TurnToken::EvEager, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    feed(TurnToken::BgSpeak, spk);
    feed(
        TurnToken::EvEager,
        probs_with(&[(TurnToken::EvEager, 0.8), (TurnToken::BgSilent, 0.2)]),
    );
    let mut after_t2 = 0;
    for _ in 0..3 {
        after_t2 = feed(TurnToken::BgSilent, sil);
    }
    assert_eq!(after_t2, 2);

    // Turn 3: EvTaken -> 4 silent chunks (silence timeout).
    feed(
        TurnToken::EvTaken,
        probs_with(&[(TurnToken::EvTaken, 0.85), (TurnToken::BgSpeak, 0.15)]),
    );
    let mut after_t3 = 0;
    for _ in 0..4 {
        after_t3 = feed(TurnToken::BgSilent, sil);
    }
    assert_eq!(after_t3, 3);

    // Trailing quiet chunks trigger soft quiet reset once ctx > 18.
    for _ in 0..10 {
        feed(TurnToken::BgSilent, sil);
    }
    drop(feed);
    assert!(quiet_resets >= 1);
    assert!(!sm.in_turn());
    Ok(())
}

#[test]
fn e2e_atd_session_options_and_chunk_result_serde_roundtrip() -> TestResult {
    assert_eq!(CHUNK_TOKENS, 8);
    assert_eq!(SOFT_RESET_CHUNKS, 906);
    assert_eq!(HARD_RESET_CHUNKS, 2000);
    assert_eq!(RESET_QUIET_CHUNKS, 6);

    let opts = AtdSessionOptions::default();
    assert_eq!(opts.preroll_chunks, 4);
    assert_eq!(opts.initial_state, TurnToken::BgSilent);
    assert!(opts.auto_reset);

    let cr = ChunkResult {
        chunk: 2,
        engine_chunk: 6,
        ctx_chunk: 7,
        t_end_s: 0.96,
        raw_token: TurnToken::BgSpeak,
        aggregated_token: TurnToken::BgSpeak,
        decoded_token: TurnToken::BgSpeak,
        aggregator_rule: None,
        state_machine_rule: None,
        logits: [0.1, 2.0, -0.5, 0.0, -1.0, -0.2, 0.3, -0.4],
        probs: [0.05, 0.65, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        step_ms: 4.5,
        reset_due: None,
    };
    let val = serde_json::to_value(&cr)?;
    assert_eq!(val["chunk"], 2);
    assert_eq!(val["decoded_token"], "BgSpeak");
    assert_eq!(val["t_end_s"], 0.96);

    // Deserialize from a `'static` JSON payload (required because ChunkResult stores
    // `Option<&'static str>` rule names).
    const STATIC_WIRE: &str = r#"{
        "chunk": 2,
        "engine_chunk": 6,
        "ctx_chunk": 7,
        "t_end_s": 0.96,
        "raw_token": "BgSpeak",
        "aggregated_token": "BgSpeak",
        "decoded_token": "BgSpeak",
        "aggregator_rule": null,
        "state_machine_rule": null,
        "logits": [0.1, 2.0, -0.5, 0.0, -1.0, -0.2, 0.3, -0.4],
        "probs": [0.05, 0.65, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
        "step_ms": 4.5,
        "reset_due": null
    }"#;
    let back: ChunkResult = serde_json::from_str(STATIC_WIRE)?;
    assert_eq!(back.chunk, 2);
    assert_eq!(back.decoded_token, TurnToken::BgSpeak);
    assert!((back.t_end_s - 0.96).abs() < 1e-12);
    Ok(())
}

// ============================================================================
// E. Metal GPU Synthetic FishAtdModel & AtdStreamingSession (5)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{collections::BTreeMap, sync::Arc};

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::TempDir;
    use tensa_fish_realtime::{
        atd::{AtdSessionOptions, AtdStreamingSession, FishAtdError, FishAtdModel, TurnToken},
        audio_encoder::{CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES},
    };
    use tensa_metal::MetalContext;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn bf16_bytes(count: usize, seed: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for i in 0..count {
            let v = (((i as f32) * 0.017 + seed).sin()) * 0.025;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn f32_bytes(count: usize, val: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn build_synthetic_atd_checkpoint() -> Result<TempDir, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let cfg = super::valid_compact_atd_config();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg)?,
        )?;

        let d_model = cfg.audio_encoder_config.d_model;
        let ds = cfg.audio_encoder_config.downsample_hidden_size;
        let conv_out_in = cfg.audio_encoder_config.conv_out_in_dim();
        let hidden_size = cfg.text_config.hidden_size;
        let intermediate_size = cfg.text_config.intermediate_size;
        let vocab_size = cfg.text_config.vocab_size;

        let mut storage: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let mut add_bf16 = |name: &str, shape: Vec<usize>, seed: f32| {
            let elems: usize = shape.iter().product();
            storage.insert(
                name.to_owned(),
                (Dtype::BF16, shape, bf16_bytes(elems, seed)),
            );
        };

        // Audio encoder weights.
        add_bf16("audio_encoder.conv2d1.weight", vec![ds, 1, 3, 3], 0.1);
        add_bf16("audio_encoder.conv2d1.bias", vec![ds], 0.2);
        add_bf16("audio_encoder.conv2d2.weight", vec![ds, ds, 3, 3], 0.3);
        add_bf16("audio_encoder.conv2d2.bias", vec![ds], 0.4);
        add_bf16("audio_encoder.conv2d3.weight", vec![ds, ds, 3, 3], 0.5);
        add_bf16("audio_encoder.conv2d3.bias", vec![ds], 0.6);
        add_bf16(
            "audio_encoder.conv_out.weight",
            vec![d_model, conv_out_in],
            0.7,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn_layer_norm.weight",
            vec![d_model],
            0.8,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn_layer_norm.bias",
            vec![d_model],
            0.9,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.q_proj.weight",
            vec![d_model, d_model],
            1.0,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.q_proj.bias",
            vec![d_model],
            1.1,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.k_proj.weight",
            vec![d_model, d_model],
            1.2,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.k_proj.bias",
            vec![d_model],
            1.3,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.v_proj.weight",
            vec![d_model, d_model],
            1.4,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.v_proj.bias",
            vec![d_model],
            1.5,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.out_proj.weight",
            vec![d_model, d_model],
            1.6,
        );
        add_bf16(
            "audio_encoder.layers.0.self_attn.out_proj.bias",
            vec![d_model],
            1.7,
        );
        add_bf16(
            "audio_encoder.layers.0.final_layer_norm.weight",
            vec![d_model],
            1.8,
        );
        add_bf16(
            "audio_encoder.layers.0.final_layer_norm.bias",
            vec![d_model],
            1.9,
        );
        add_bf16("audio_encoder.layers.0.fc1.weight", vec![256, d_model], 2.0);
        add_bf16("audio_encoder.layers.0.fc1.bias", vec![256], 2.1);
        add_bf16("audio_encoder.layers.0.fc2.weight", vec![d_model, 256], 2.2);
        add_bf16("audio_encoder.layers.0.fc2.bias", vec![d_model], 2.3);
        add_bf16("audio_encoder.ln_post.weight", vec![d_model], 2.4);
        add_bf16("audio_encoder.ln_post.bias", vec![d_model], 2.5);
        add_bf16("audio_encoder.proj1.weight", vec![d_model, d_model], 2.6);
        add_bf16("audio_encoder.proj1.bias", vec![d_model], 2.7);
        add_bf16(
            "audio_encoder.proj2.weight",
            vec![hidden_size, d_model],
            2.8,
        );
        add_bf16("audio_encoder.proj2.bias", vec![hidden_size], 2.9);

        // Language model backbone weights.
        add_bf16(
            "model.language_model.embed_tokens.weight",
            vec![vocab_size, hidden_size],
            3.0,
        );
        add_bf16("model.language_model.norm.weight", vec![hidden_size], 3.1);

        let qkv_dim = (2 * 2 + 4) * 128;
        let z_dim = 4 * 128;
        add_bf16(
            "model.language_model.layers.0.input_layernorm.weight",
            vec![hidden_size],
            3.2,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            vec![qkv_dim, hidden_size],
            3.3,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            vec![z_dim, hidden_size],
            3.4,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            vec![4, hidden_size],
            3.5,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            vec![4, hidden_size],
            3.6,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            vec![qkv_dim, 1, 4],
            3.7,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.dt_bias",
            vec![4],
            3.8,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.norm.weight",
            vec![128],
            3.9,
        );
        add_bf16(
            "model.language_model.layers.0.linear_attn.out_proj.weight",
            vec![hidden_size, z_dim],
            4.0,
        );
        add_bf16(
            "model.language_model.layers.0.post_attention_layernorm.weight",
            vec![hidden_size],
            4.1,
        );
        add_bf16(
            "model.language_model.layers.0.mlp.gate_proj.weight",
            vec![intermediate_size, hidden_size],
            4.2,
        );
        add_bf16(
            "model.language_model.layers.0.mlp.up_proj.weight",
            vec![intermediate_size, hidden_size],
            4.3,
        );
        add_bf16(
            "model.language_model.layers.0.mlp.down_proj.weight",
            vec![hidden_size, intermediate_size],
            4.4,
        );

        // Layer 1: GQA + Dense MLP.
        add_bf16(
            "model.language_model.layers.1.input_layernorm.weight",
            vec![hidden_size],
            4.5,
        );
        add_bf16(
            "model.language_model.layers.1.self_attn.q_proj.weight",
            vec![4 * 256 * 2, hidden_size],
            4.6,
        );
        add_bf16(
            "model.language_model.layers.1.self_attn.k_proj.weight",
            vec![2 * 256, hidden_size],
            4.7,
        );
        add_bf16(
            "model.language_model.layers.1.self_attn.v_proj.weight",
            vec![2 * 256, hidden_size],
            4.8,
        );
        add_bf16(
            "model.language_model.layers.1.self_attn.q_norm.weight",
            vec![256],
            4.9,
        );
        add_bf16(
            "model.language_model.layers.1.self_attn.k_norm.weight",
            vec![256],
            5.0,
        );
        add_bf16(
            "model.language_model.layers.1.self_attn.o_proj.weight",
            vec![hidden_size, 4 * 256],
            5.1,
        );
        add_bf16(
            "model.language_model.layers.1.post_attention_layernorm.weight",
            vec![hidden_size],
            5.2,
        );
        add_bf16(
            "model.language_model.layers.1.mlp.gate_proj.weight",
            vec![intermediate_size, hidden_size],
            5.3,
        );
        add_bf16(
            "model.language_model.layers.1.mlp.up_proj.weight",
            vec![intermediate_size, hidden_size],
            5.4,
        );
        add_bf16(
            "model.language_model.layers.1.mlp.down_proj.weight",
            vec![hidden_size, intermediate_size],
            5.5,
        );
        storage.insert(
            "model.language_model.layers.0.linear_attn.A_log".to_owned(),
            (Dtype::F32, vec![4], f32_bytes(4, 0.0)),
        );

        let views: BTreeMap<String, TensorView<'_>> = storage
            .iter()
            .map(|(k, (dt, shape, bytes))| {
                let tv = TensorView::new(*dt, shape.clone(), bytes)
                    .unwrap_or_else(|e| panic!("view {k}: {e}"));
                (k.clone(), tv)
            })
            .collect();
        safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))?;
        Ok(dir)
    }

    type LoadedAtdModel = (TempDir, Arc<FishAtdModel<MetalContext>>);

    fn load_model() -> Result<LoadedAtdModel, Box<dyn std::error::Error>> {
        let dir = build_synthetic_atd_checkpoint()?;
        let dev = Arc::new(MetalContext::new()?);
        let model = Arc::new(FishAtdModel::load(dev, dir.path())?);
        Ok((dir, model))
    }

    #[test]
    fn e2e_metal_atd_zero_preroll_streaming_and_exact_timestamps() -> TestResult {
        let (_dir, model) = load_model()?;
        let mut sess = AtdStreamingSession::new(
            model,
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )?;
        assert_eq!(sess.reset_limits(), (20, 64));

        let c0_pcm: Vec<f32> = (0..CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES)
            .map(|i| ((i as f32) * 0.03).sin() * 0.15)
            .collect();
        let r0 = sess.step(&c0_pcm, false)?;
        assert_eq!(r0.chunk, 0);
        assert_eq!(r0.engine_chunk, 0);
        assert_eq!(r0.ctx_chunk, 1);
        assert!((r0.t_end_s - 0.32).abs() < 1e-6);
        assert!(r0.logits.iter().all(|v| v.is_finite()));
        assert!((r0.probs.iter().sum::<f32>() - 1.0).abs() < 1e-4);

        let next_pcm = vec![0.05_f32; CHUNK_SAMPLES];
        for idx in 1..=3 {
            let r = sess.step(&next_pcm, false)?;
            assert_eq!(r.chunk, idx);
            assert_eq!(r.engine_chunk, idx);
            assert_eq!(r.ctx_chunk, idx + 1);
            assert!((r.t_end_s - 0.32 * ((idx + 1) as f64)).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_explicit_preroll_head_tail_and_error_guards() -> TestResult {
        let (_dir, model) = load_model()?;
        let mut sess = AtdStreamingSession::new(model, AtdSessionOptions::default())?;

        // Calling reset_context before preroll finishes fails with SessionState.
        assert!(matches!(
            sess.reset_context(TurnToken::BgSilent),
            Err(FishAtdError::SessionState(_))
        ));

        // Explicit preroll head + invalid tail length rejected.
        sess.run_preroll_head()?;
        assert!(matches!(
            sess.run_preroll_tail(&[0.0; 10]),
            Err(FishAtdError::InvalidArg {
                field: "caller_head_240",
                ..
            })
        ));

        // Valid tail completes preroll -> chunk 0 now requires 5120 (not 5360!) samples.
        sess.run_preroll_tail(&[0.0; CHUNK_OVERHANG_SAMPLES])?;
        assert!(matches!(
            sess.reset_context(TurnToken::EvTaken),
            Err(FishAtdError::InvalidArg {
                field: "prefix",
                ..
            })
        ));
        let r0 = sess.step(&vec![0.0; CHUNK_SAMPLES], false)?;
        assert_eq!(r0.chunk, 0);
        assert_eq!(r0.engine_chunk, 4);
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_playing_vs_idle_logit_sensitivity_and_determinism() -> TestResult {
        let (_dir, model) = load_model()?;
        let opts = AtdSessionOptions {
            preroll_chunks: 0,
            ..AtdSessionOptions::default()
        };
        let mut s_idle = AtdStreamingSession::new(Arc::clone(&model), opts.clone())?;
        let mut s_play = AtdStreamingSession::new(model, opts)?;

        let c0: Vec<f32> = (0..CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES)
            .map(|i| ((i as f32) * 0.04).sin() * 0.2)
            .collect();
        let c1: Vec<f32> = (0..CHUNK_SAMPLES)
            .map(|i| ((i as f32) * 0.06).cos() * 0.25)
            .collect();

        // Identical chunk 0 with playing=false produces identical logits.
        let r0_a = s_idle.step(&c0, false)?;
        let r0_b = s_play.step(&c0, false)?;
        for (a, b) in r0_a.logits.iter().zip(&r0_b.logits) {
            assert!(
                (a - b).abs() < 1e-4,
                "chunk 0 determinism drift: {a} vs {b}"
            );
        }

        // Chunk 1 flips playing=false vs playing=true -> logits diverge measurably.
        let r1_idle = s_idle.step(&c1, false)?;
        let r1_play = s_play.step(&c1, true)?;
        let max_diff = r1_idle
            .logits
            .iter()
            .zip(&r1_play.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff > 1e-4,
            "expected <asst_playing> vs <asst_idle> token conditioning to shift logits, \
             diff={max_diff}"
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_manual_auto_reset_false_hits_hard_reset_error_then_recovers() -> TestResult {
        let (_dir, model) = load_model()?;
        let mut sess = AtdStreamingSession::new(
            model,
            AtdSessionOptions {
                preroll_chunks: 0,
                auto_reset: false,
                soft_reset_chunks: Some(3),
                hard_reset_chunks: Some(5),
                reset_quiet_chunks: Some(10),
                ..AtdSessionOptions::default()
            },
        )?;

        let c0 = vec![0.0_f32; CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES];
        let c_next = vec![0.0_f32; CHUNK_SAMPLES];
        let _ = sess.step(&c0, false)?;
        for _ in 1..4 {
            let r = sess.step(&c_next, false)?;
            assert!(r.reset_due.is_none());
        }
        // Chunk 4 is the 5th ctx chunk -> hits hard_reset=5 and reports reset_due = "hard".
        let r4 = sess.step(&c_next, false)?;
        assert_eq!(r4.reset_due.map(|d| d.reason), Some("hard"));

        // Because auto_reset=false, stepping again without reset_context fails with SessionState!
        assert!(matches!(
            sess.step(&c_next, false),
            Err(FishAtdError::SessionState(_))
        ));

        // Explicit reset_context recovers cleanly and keeps audio chunk numbering continuous.
        sess.reset_context(TurnToken::BgSilent)?;
        let r5 = sess.step(&c_next, false)?;
        assert_eq!(r5.chunk, 5);
        assert_eq!(r5.ctx_chunk, 1);
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_session_options_validation_and_full_reset_idempotence() -> TestResult {
        let (_dir, model) = load_model()?;

        // Reject event initial_state, hard > max_chunks, and hard <= soft.
        assert!(
            AtdStreamingSession::new(
                Arc::clone(&model),
                AtdSessionOptions {
                    initial_state: TurnToken::EvTaken,
                    ..AtdSessionOptions::default()
                },
            )
            .is_err()
        );
        assert!(
            AtdStreamingSession::new(
                Arc::clone(&model),
                AtdSessionOptions {
                    hard_reset_chunks: Some(999),
                    ..AtdSessionOptions::default()
                },
            )
            .is_err()
        );
        assert!(
            AtdStreamingSession::new(
                Arc::clone(&model),
                AtdSessionOptions {
                    soft_reset_chunks: Some(30),
                    hard_reset_chunks: Some(20),
                    ..AtdSessionOptions::default()
                },
            )
            .is_err()
        );

        let mut sess = AtdStreamingSession::new(
            model,
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )?;
        let c0: Vec<f32> = (0..CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES)
            .map(|i| ((i as f32) * 0.05).sin() * 0.2)
            .collect();
        let first = sess.step(&c0, false)?;
        let _ = sess.step(&vec![0.1_f32; CHUNK_SAMPLES], true)?;

        // Full reset (called twice for idempotence) restores bit-close chunk 0 output.
        sess.reset()?;
        sess.reset()?;
        let after = sess.step(&c0, false)?;
        assert_eq!(after.chunk, 0);
        assert_eq!(after.engine_chunk, 0);
        for (a, b) in first.logits.iter().zip(&after.logits) {
            assert!((a - b).abs() < 1e-4, "full reset drift: {a} vs {b}");
        }
        Ok(())
    }
}

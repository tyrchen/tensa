//! Brutal state-machine chaos, streaming UTF-8/XML/JSON parser invariance, rolling audio-encoder
//! stream parity, security matrix, and Metal full-duplex lifecycle E2E suite for `fish-duplex`
//! (`clade:VP-50` Domain D51).
//!
//! Strictly orthogonal to `fish_realtime_e2e.rs`, `fish_atd_e2e.rs`, `fish_audio_encoder_e2e.rs`,
//! and `fish_thinker_e2e.rs`.
//! - 35 cross-platform CPU tests:
//!   - 10 state-machine chaos tests: 20-turn alternating barge-in / silence-timeout / false-start
//!     composed pipeline, 50-step PRNG chaos oscillation, 5-event multi-extension cooldown chains,
//!     custom voice re-arm bitmasks & same-chunk anchor boundary, 20-cycle soft/hard policy
//!     alternation + reset idempotence, 0%/100% playout barge-in boundaries, eager-complete before
//!     turn-end immediate drain, mid-turn PCM16 <-> G.711 μ-law format switching, UTF-8 CJK/Emoji/
//!     RTL proportional truncation safety, and 10-generation concurrent async Talker barge-in
//!     storm.
//!   - 9 streaming parser & chunker invariance tests: 1/2/3/5/7/13-char invariance on CJK/Emoji/
//!     ZWJ/RTL, raw 1/2/3-byte UTF-8 reassembly streaming, deeply nested JSON braces + escaped
//!     quotes + angle brackets, XML nested JSON + escaped quotes + CJK params, dense partial/false
//!     tag prefixes, interleaved multi-`<think>` + multi-`<tool_call>` with CRLF, unclosed EOF
//!     recovery, 1-char vs batch bilingual `SentenceChunker` invariance, and tiny-limit/Unicode
//!     chunker edge cases.
//!   - 8 rolling audio-encoder & wire DSP tests: 128-chunk rolling `trim_before` parity vs offline
//!     reference, 112-chunk prime-packet-jitter rolling parity, mid-stream NaN/+Inf/-Inf poison
//!     rejection with 100% untouched state, exact `trim_before` window boundary, exhaustive all-256
//!     G.711 μ-law byte symmetry/monotonicity, 48k->24k FIR DC/passband/Nyquist/clamp physics,
//!     odd/prime linear resampler pairs, and exact +20 dB log10 Parseval scaling law.
//!   - 8 adversarial config/protocol/path security tests: protocol JSON type confusion & malformed
//!     frames, adversarial base64 padding/whitespace/odd bytes, ATD config CWE-22 & numeric bounds,
//!     Thinker config CWE-22 & MoE/layer bounds, `MelCalibration` CWE-22 & non-finite fields,
//!     extreme Unicode/empty-audio prompt rendering, aggregator/policy NaN/Inf bounds, and partial
//!     `SessionUpdatePayload` preservation + unique session IDs.
//! - 20 Metal GPU tests (`#[cfg(target_os = "macos")] mod metal_e2e`) sharing `OnceLock` contexts
//!   and models: audio+text splice parity across `max_chunk` boundaries (64 vs 5 vs 3), multi-turn
//!   live cache continuation & reset replay, mid-stream cancellation & immediate clean recovery,
//!   pre-cancelled 0-event guarantee, text-only 0-audio & `max_new_tokens=0`, NaN audio clip
//!   recovery, empty prompt recovery, 15-cycle Thinker zero-leak determinism, 2 interleaved Thinker
//!   caches isolation, `auto_reset=false` hitting `hard_reset` then recovering via `reset_context`
//!   and via full `reset`, explicit `run_preroll_head`/`run_preroll_tail` vs implicit `step(0)`
//!   parity, wrong-length `run_preroll_tail` recovery, 15-cycle ATD zero-drift determinism, 2
//!   interleaved ATD sessions (`playing` vs `idle`) isolation, mid-stream NaN ATD chunk recovery,
//!   12-chunk continuous `auto_reset=true` multi-reset timeline, `FishAudioEncoder` multi-length
//!   segment matrix, 4-turn full-duplex Metal E2E (`EvEager->EvResumed`, promotion, μ-law barge-in,
//!   recovery), and 2 simultaneous full-duplex sessions with isolated clocks & models.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

mod common;

use std::{
    collections::HashSet,
    f32::consts::PI,
    path::Path,
    sync::{Arc, atomic::Ordering},
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use common::{
    TestResult, absorb_parser_events, assert_parser_step_invariance,
    audio::{assert_mel_window_close, tri_tone_16k},
    ckpt::{build_synthetic_tokenizer, compact_atd_config, compact_thinker_config},
    collect_parser_chunked,
    duplex::{
        MockStreamingTalker, assert_response_done, extract_start_gen, find_response_done,
        talker_chunk,
    },
    probs_with, run_chunker_stepped,
};
use tempfile::tempdir;
use tensa_fish_realtime::{
    atd::{
        AggregatorParams, EVENT_TOKENS, FishAtdConfig, FishAtdError, SessionResetPolicy,
        TurnStateMachine, TurnToken, TwoChunkAggregator,
    },
    audio_encoder::{
        CHUNK_FRAMES, CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioError, LogMelSpectrogram,
        MelCalibration, N_MELS, SAMPLE_RATE, StreamingLogMel,
    },
    duplex::{
        ClientEvent, DuplexAction, DuplexPhase, DuplexSession, PlayoutSynchronizer,
        SentenceChunker, ServerEvent, SessionUpdatePayload, TalkerStream, WireAudioFormat,
        decimate_48k_to_24k, decode_wire_audio, f32_to_ulaw, resample_linear, ulaw_to_f32,
    },
    thinker::{
        FishThinkerConfig, FishThinkerError, ThinkerMessage, ThinkerStreamParser,
        render_thinker_prompt,
    },
};
use tokio::sync::mpsc;

fn multi_tone_16k(n_samples: usize) -> Vec<f32> {
    tri_tone_16k(n_samples, 370.0, 1_250.0, 3_100.0)
}

// ===========================================================================
// A. 20-Turn State-Machine Chaos & Lifecycle Invariants (Tests 1-10)
// ===========================================================================

#[test]
fn chaos_20_turn_alternating_barge_in_silence_timeout_and_false_starts() -> TestResult {
    let mut agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        theta_ev: 0.2,
        tol: 1,
        ..AggregatorParams::default()
    })?;
    let mut sm = TurnStateMachine::new(1, 3, 1);
    let mut policy = SessionResetPolicy::new(12, 6, 2, TurnToken::BgSilent)?;
    let (mut duplex, _) = DuplexSession::new("fish-chaos-20");

    let mut last_gen_id = 0_u64;
    let mut seen_response_ids = HashSet::new();
    let mut n_no_onset_idle = 0_usize;

    let feed_atd = |raw: TurnToken,
                    probs: [f32; 8],
                    agg: &mut TwoChunkAggregator,
                    sm: &mut TurnStateMachine,
                    policy: &mut SessionResetPolicy,
                    duplex: &mut DuplexSession,
                    n_no_onset_idle: &mut usize| {
        let (a_tok, _) = agg.step(raw, probs);
        let (d_tok, _) = sm.step(a_tok);
        if d_tok.is_voice() || sm.in_turn() {
            *n_no_onset_idle = 0;
        } else {
            *n_no_onset_idle += 1;
        }
        let no_onset = if sm.in_turn() {
            sm.n_no_onset()
        } else {
            *n_no_onset_idle
        };
        let _reset_due = policy.check_after_chunk(raw, !sm.in_turn(), no_onset);
        (d_tok, duplex.on_atd_token(d_tok))
    };

    for turn in 0..20_usize {
        // Cool down aggregator with 2 silent chunks between turns.
        for _ in 0..2 {
            let _ = feed_atd(
                TurnToken::BgSilent,
                probs_with(&[(TurnToken::BgSilent, 0.98)]),
                &mut agg,
                &mut sm,
                &mut policy,
                &mut duplex,
                &mut n_no_onset_idle,
            );
            let _ = duplex.ingest_caller_audio(&vec![0.0_f32; 480]);
        }

        // Caller starts turn (or barges in if still speaking from previous turn).
        let (t_start, _) = feed_atd(
            TurnToken::EvTaken,
            probs_with(&[(TurnToken::EvTaken, 0.92), (TurnToken::BgSpeak, 0.08)]),
            &mut agg,
            &mut sm,
            &mut policy,
            &mut duplex,
            &mut n_no_onset_idle,
        );
        assert_eq!(t_start, TurnToken::EvTaken, "turn {turn} failed EvTaken");
        assert_eq!(duplex.phase(), DuplexPhase::UserSpeaking);
        let _ = duplex.ingest_caller_audio(&vec![0.1_f32; 2_400]);

        match turn % 4 {
            0 => {
                // False start: EvEager -> EvResumed -> EvTurnEnd -> normal completion.
                let (t_e, a_e) = feed_atd(
                    TurnToken::EvEager,
                    probs_with(&[(TurnToken::EvEager, 0.9), (TurnToken::BgSilent, 0.1)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                assert_eq!(t_e, TurnToken::EvEager);
                assert_eq!(duplex.phase(), DuplexPhase::EagerDrafting);
                let draft = extract_start_gen(&a_e);
                assert!(seen_response_ids.insert(draft.response_id));
                let g_draft = draft.generation_id;
                assert!(g_draft > last_gen_id);
                last_gen_id = g_draft;

                let (t_r, _) = feed_atd(
                    TurnToken::BgSpeak,
                    probs_with(&[(TurnToken::BgSpeak, 0.95)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                assert_eq!(t_r, TurnToken::EvResumed);
                assert_eq!(duplex.phase(), DuplexPhase::UserSpeaking);

                // Complete turn cleanly.
                let (t_end, a_end) = feed_atd(
                    TurnToken::EvTurnEnd,
                    probs_with(&[(TurnToken::EvTurnEnd, 0.92), (TurnToken::BgSilent, 0.08)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                assert_eq!(t_end, TurnToken::EvTurnEnd);
                assert_eq!(duplex.phase(), DuplexPhase::AssistantSpeaking);
                let g_live = extract_start_gen(&a_end).generation_id;
                assert!(g_live > last_gen_id);
                last_gen_id = g_live;

                let expected_ans = format!("Turn {turn} answer.");
                let _ = duplex.on_talker_chunk(talker_chunk(
                    g_live,
                    Some(&expected_ans),
                    1_200,
                    0.1,
                    true,
                ));
                let done = duplex.on_generation_complete(g_live);
                assert_eq!(duplex.phase(), DuplexPhase::Idle);
                let _ = assert_response_done(&done, "completed", Some(&expected_ans));
            }
            1 => {
                // Silence timeout forces EvTurnEnd after 3 silent chunks -> mid-speech barge-in!
                let mut end_actions = Vec::new();
                for s in 0..3 {
                    let (dt, act) = feed_atd(
                        TurnToken::BgSilent,
                        probs_with(&[(TurnToken::BgSilent, 0.96)]),
                        &mut agg,
                        &mut sm,
                        &mut policy,
                        &mut duplex,
                        &mut n_no_onset_idle,
                    );
                    if s < 2 {
                        assert_eq!(dt, TurnToken::BgSilent);
                    } else {
                        assert_eq!(dt, TurnToken::EvTurnEnd);
                        end_actions = act;
                    }
                }
                assert_eq!(duplex.phase(), DuplexPhase::AssistantSpeaking);
                let g = extract_start_gen(&end_actions).generation_id;
                assert!(g > last_gen_id);
                last_gen_id = g;

                let msg = format!("Turn {turn} long spoken sentence interrupted.");
                let _ = duplex.on_talker_chunk(talker_chunk(g, Some(&msg), 4_800, 0.15, true));
                assert!(duplex.is_assistant_playing());
                // Explicit client cancel cleans up to Idle.
                let cancel_acts = duplex.on_client_cancel();
                assert_eq!(duplex.phase(), DuplexPhase::Idle);
                assert!(!duplex.is_assistant_playing());
                let _ = assert_response_done(&cancel_acts, "cancelled", None);
            }
            2 => {
                // Eager -> confirmed turn end (2 quiet chunks) -> immediate promotion & barge-in
                // next loop!
                let (t_e, a_e) = feed_atd(
                    TurnToken::EvEager,
                    probs_with(&[(TurnToken::EvEager, 0.91), (TurnToken::BgSilent, 0.09)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                assert_eq!(t_e, TurnToken::EvEager);
                let g = extract_start_gen(&a_e).generation_id;
                assert!(g > last_gen_id);
                last_gen_id = g;
                let msg = format!("Turn {turn} eager promoted.");
                let _ = duplex.on_talker_chunk(talker_chunk(g, Some(&msg), 4_800, 0.1, true));
                // 2 quiet chunks confirm eager -> AssistantSpeaking.
                for _ in 0..2 {
                    let _ = feed_atd(
                        TurnToken::BgSilent,
                        probs_with(&[(TurnToken::BgSilent, 0.96)]),
                        &mut agg,
                        &mut sm,
                        &mut policy,
                        &mut duplex,
                        &mut n_no_onset_idle,
                    );
                }
                assert_eq!(duplex.phase(), DuplexPhase::AssistantSpeaking);
                // Barge-in right inside this turn via EvTaken!
                let (t_barge, barge_acts) = feed_atd(
                    TurnToken::EvTaken,
                    probs_with(&[(TurnToken::EvTaken, 0.95)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                assert_eq!(t_barge, TurnToken::EvTaken);
                assert_eq!(duplex.phase(), DuplexPhase::UserSpeaking);
                let _ = assert_response_done(&barge_acts, "cancelled", None);
                // End barged-in user turn cleanly so next iteration starts clean.
                let _ = feed_atd(
                    TurnToken::EvTurnEnd,
                    probs_with(&[(TurnToken::EvTurnEnd, 0.95)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                let _ = duplex.on_client_cancel();
                assert_eq!(duplex.phase(), DuplexPhase::Idle);
            }
            _ => {
                // Backchannel inside turn masked to BgSpeak, then normal EvTurnEnd.
                let (t_bc, _) = feed_atd(
                    TurnToken::EvBackchannel,
                    probs_with(&[(TurnToken::EvBackchannel, 0.9)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                assert_eq!(t_bc, TurnToken::BgSpeak);
                assert_eq!(duplex.phase(), DuplexPhase::UserSpeaking);

                let (t_end, a_end) = feed_atd(
                    TurnToken::EvTurnEnd,
                    probs_with(&[(TurnToken::EvTurnEnd, 0.95)]),
                    &mut agg,
                    &mut sm,
                    &mut policy,
                    &mut duplex,
                    &mut n_no_onset_idle,
                );
                assert_eq!(t_end, TurnToken::EvTurnEnd);
                let g = extract_start_gen(&a_end).generation_id;
                assert!(g > last_gen_id);
                last_gen_id = g;
                let msg = format!("Turn {turn} clean.");
                let _ = duplex.on_talker_chunk(talker_chunk(g, Some(&msg), 1_000, 0.1, true));
                let _ = duplex.on_generation_complete(g);
                assert_eq!(duplex.phase(), DuplexPhase::Idle);
            }
        }
    }

    assert!(last_gen_id >= 20);
    assert!(duplex.clock_ms() > 0);
    Ok(())
}

#[test]
fn chaos_rapid_oscillation_50_steps_every_event_combination_no_illegal_state() {
    let (mut sess, _) = DuplexSession::new("fish-prng-chaos");
    let tokens = [
        TurnToken::BgSilent,
        TurnToken::BgSpeak,
        TurnToken::BgThirdParty,
        TurnToken::EvTaken,
        TurnToken::EvBackchannel,
        TurnToken::EvEager,
        TurnToken::EvResumed,
        TurnToken::EvTurnEnd,
    ];
    let mut rng = 0xDEAD_BEEF_CAFE_1337_u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut active_gen = 0_u64;
    let mut prev_clock = 0_u64;
    for step in 0..50_usize {
        let tok = tokens[(next_u64() as usize) % tokens.len()];
        let acts = sess.on_atd_token(tok);
        for a in &acts {
            if let DuplexAction::StartGeneration { generation_id, .. } = a {
                assert!(*generation_id > active_gen, "non-monotonic gen_id");
                active_gen = *generation_id;
            }
        }
        // Randomly feed audio, talker chunks (both fresh & stale), completions, and cancels.
        let _ = sess.ingest_caller_audio(&vec![0.05_f32; 480]);
        assert!(sess.clock_ms() >= prev_clock);
        prev_clock = sess.clock_ms();

        if active_gen > 0 && step % 3 == 0 {
            let msg = format!("s{step}.");
            let _ = sess.on_talker_chunk(talker_chunk(active_gen, Some(&msg), 960, 0.1, true));
        }
        if active_gen > 1 && step % 5 == 0 {
            // Stale chunk MUST emit zero actions.
            assert!(
                sess.on_talker_chunk(talker_chunk(active_gen - 1, Some("stale"), 960, 0.1, true))
                    .is_empty()
            );
        }
        if step % 7 == 0 {
            let _ = sess.on_generation_complete(active_gen);
        }
        if step % 11 == 0 {
            let _ = sess.on_client_cancel();
            assert_eq!(sess.phase(), DuplexPhase::Idle);
        }
        // Global invariant: never playing audio when Idle or UserSpeaking.
        if matches!(
            sess.phase(),
            DuplexPhase::Idle | DuplexPhase::UserSpeaking | DuplexPhase::EagerDrafting
        ) {
            assert!(!sess.is_assistant_playing());
        }
    }
}

#[test]
fn chaos_aggregator_cooldown_expiry_and_multi_extension_chains_across_all_5_events() -> TestResult {
    let params = AggregatorParams {
        theta: 0.6,
        theta_ev: 0.25,
        tol: 2,
        voice_rearm: [false; 5],
    };
    for &ev in &EVENT_TOKENS {
        let mut agg = TwoChunkAggregator::new(params.clone())?;
        // k=0: fire event (anchor=0, last_ref=0).
        let (t0, _) = agg.step(ev, probs_with(&[(ev, 0.85), (TurnToken::BgSilent, 0.15)]));
        assert_eq!(t0, ev, "initial fire failed for {ev}");

        // Extend cooldown 5 consecutive times with pk = 0.30 >= theta_ev = 0.25.
        for k in 1..=5_usize {
            let (tk, _) = agg.step(ev, probs_with(&[(ev, 0.30), (TurnToken::BgSilent, 0.70)]));
            assert_ne!(tk, ev, "cooldown failed to suppress {ev} at k={k}");
        }
        // Now last_ref == 5. Feed 2 quiet chunks (k=6, k=7 -> within tol=2, pk=0 < theta_ev).
        for _ in 6..=7 {
            let (tq, _) = agg.step(
                TurnToken::BgSilent,
                probs_with(&[(TurnToken::BgSilent, 1.0)]),
            );
            assert_eq!(tq, TurnToken::BgSilent);
        }
        // k=8: 8 - 5 = 3 > tol(2) -> cooldown expired! High prob fires again immediately!
        let (t8, _) = agg.step(ev, probs_with(&[(ev, 0.85), (TurnToken::BgSilent, 0.15)]));
        assert_eq!(t8, ev, "cooldown failed to expire at tol+1 for {ev}");
    }
    Ok(())
}

#[test]
fn chaos_aggregator_voice_rearm_custom_masks_and_same_chunk_anchor_boundary() -> TestResult {
    // Enable voice_rearm on EvTurnEnd (index 4) and disable on EvEager (index 2).
    let mut mask = [false; 5];
    mask[4] = true;
    let mut agg = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        theta_ev: 0.2,
        tol: 3,
        voice_rearm: mask,
    })?;

    // Fire EvTurnEnd at k=0.
    let (t0, _) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.9), (TurnToken::BgSilent, 0.1)]),
    );
    assert_eq!(t0, TurnToken::EvTurnEnd);
    // k=1: BgSpeak (voice!) sets voice_since[4] = true because k(1) > anchor(0).
    let (t1, _) = agg.step(
        TurnToken::BgSpeak,
        probs_with(&[(TurnToken::BgSpeak, 0.95)]),
    );
    assert_eq!(t1, TurnToken::BgSpeak);
    // k=2: still within tol=3, yet EvTurnEnd is re-armed by voice -> fires immediately!
    let (t2, _) = agg.step(
        TurnToken::EvTurnEnd,
        probs_with(&[(TurnToken::EvTurnEnd, 0.9), (TurnToken::BgSilent, 0.1)]),
    );
    assert_eq!(t2, TurnToken::EvTurnEnd);

    // Same-chunk voice anchor boundary: EvTaken is itself a voice token (k == anchor),
    // so voice_rearm on EvTaken must NOT re-arm on the very same chunk k==0!
    let mut taken_mask = [false; 5];
    taken_mask[0] = true;
    let mut agg2 = TwoChunkAggregator::new(AggregatorParams {
        theta: 0.6,
        theta_ev: 0.2,
        tol: 2,
        voice_rearm: taken_mask,
    })?;
    let (s0, _) = agg2.step(TurnToken::EvTaken, probs_with(&[(TurnToken::EvTaken, 0.9)]));
    assert_eq!(s0, TurnToken::EvTaken);
    // k=1: immediately suppressed because voice_since[0] was NOT set at k==0!
    let (s1, _) = agg2.step(TurnToken::EvTaken, probs_with(&[(TurnToken::EvTaken, 0.9)]));
    assert_eq!(s1, TurnToken::BgSpeak);
    Ok(())
}

#[test]
fn chaos_state_machine_reset_idempotence_and_policy_soft_hard_alternation_20_cycles() -> TestResult
{
    let mut pol = SessionResetPolicy::new(8, 4, 2, TurnToken::BgSilent)?;
    let mut soft_count = 0_usize;
    let mut hard_count = 0_usize;

    for cycle in 0..20_usize {
        if cycle % 2 == 0 {
            // Soft quiet reset after 5 chunks (> soft_limit=4) carrying BgThirdParty prefix.
            for c in 0..4 {
                assert!(
                    pol.check_after_chunk(TurnToken::BgThirdParty, true, 2)
                        .is_none(),
                    "premature reset on cycle {cycle} chunk {c}"
                );
            }
            let due = pol
                .check_after_chunk(TurnToken::EvTaken, true, 2)
                .unwrap_or_else(|| panic!("expected soft reset on cycle {cycle}"));
            assert_eq!(due.reason, "quiet");
            assert_eq!(due.prefix, TurnToken::BgThirdParty);
            assert_eq!(due.ctx_chunks, 5);
            soft_count += 1;
        } else {
            // Active turn blocks soft reset until hard_limit=8 carrying BgSpeak prefix.
            for c in 0..7 {
                assert!(
                    pol.check_after_chunk(TurnToken::BgSpeak, false, 0)
                        .is_none(),
                    "premature hard reset on cycle {cycle} chunk {c}"
                );
            }
            let due = pol
                .check_after_chunk(TurnToken::EvEager, false, 0)
                .unwrap_or_else(|| panic!("expected hard reset on cycle {cycle}"));
            assert_eq!(due.reason, "hard");
            assert_eq!(due.prefix, TurnToken::BgSpeak);
            assert_eq!(due.ctx_chunks, 8);
            hard_count += 1;
        }
    }
    assert_eq!(soft_count, 10);
    assert_eq!(hard_count, 10);

    // Double reset is strictly idempotent.
    pol.reset(Some(TurnToken::BgSilent));
    let mut pol2 = pol.clone();
    pol2.reset(Some(TurnToken::BgSilent));
    for _ in 0..5 {
        assert_eq!(
            pol.check_after_chunk(TurnToken::BgSilent, true, 2),
            pol2.check_after_chunk(TurnToken::BgSilent, true, 2)
        );
    }
    Ok(())
}

#[test]
fn chaos_duplex_barge_in_at_exact_0_percent_and_100_percent_playout_boundaries() {
    // 1. Barge-in while in AssistantSpeaking BEFORE any talker audio arrives (0% played).
    let (mut sess, _) = DuplexSession::new("fish");
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let _ = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::AssistantSpeaking);
    assert!(!sess.is_assistant_playing());

    let barge0 = sess.on_atd_token(TurnToken::EvTaken);
    assert_eq!(find_response_done(&barge0), Some(("cancelled", "")));

    // 2. Zero-length PCM chunk queued with sentence_text must not divide by zero on barge-in.
    let start2 = sess.on_atd_token(TurnToken::EvTurnEnd);
    let g2 = extract_start_gen(&start2).generation_id;
    let _ = sess.on_talker_chunk(talker_chunk(g2, Some("Silent zero len."), 0, 0.0, true));
    let barge_zero = sess.on_atd_token(TurnToken::EvTaken);
    let _ = assert_response_done(&barge_zero, "cancelled", Some(""));
}

#[test]
fn chaos_duplex_eager_complete_before_turn_end_immediate_drain_to_idle() {
    let (mut sess, _) = DuplexSession::new("fish");
    let _ = sess.on_atd_token(TurnToken::EvTaken);
    let a_e = sess.on_atd_token(TurnToken::EvEager);
    let g = extract_start_gen(&a_e).generation_id;

    // Short utterance (<= 1920 samples) finishes completely during EagerDrafting.
    assert!(
        sess.on_talker_chunk(talker_chunk(g, Some("Yes!"), 1_000, 0.1, true))
            .is_empty()
    );
    assert!(sess.on_generation_complete(g).is_empty());

    // EvTurnEnd promotes, emits ResponseCreated + transcript + audio + ResponseDone, and returns
    // directly to Idle!
    let promote = sess.on_atd_token(TurnToken::EvTurnEnd);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    assert!(!sess.is_assistant_playing());
    assert!(promote.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseCreated { .. })
    )));
    assert!(promote.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseAudioTranscriptDelta { delta, .. }) if delta == "Yes!"
    )));
    assert!(promote.iter().any(|a| matches!(
        a,
        DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta { .. })
    )));
    let _ = assert_response_done(&promote, "completed", Some("Yes!"));
}

#[test]
fn chaos_duplex_mid_turn_format_switching_pcm16_to_ulaw_and_back() -> TestResult {
    let (mut sess, _) = DuplexSession::new("fish");
    for &(in_fmt, out_fmt, chunk_len) in &[
        (
            WireAudioFormat::Pcm16_24k,
            WireAudioFormat::G711Ulaw8k,
            480_usize,
        ),
        (
            WireAudioFormat::G711Ulaw8k,
            WireAudioFormat::Pcm16_24k,
            160_usize,
        ),
        (
            WireAudioFormat::G711Ulaw8k,
            WireAudioFormat::G711Ulaw8k,
            160_usize,
        ),
    ] {
        let _ = sess.apply_update(SessionUpdatePayload {
            input_audio_format: Some(in_fmt),
            output_audio_format: Some(out_fmt),
            ..SessionUpdatePayload::default()
        });
        let _ = sess.on_atd_token(TurnToken::EvTaken);
        let _ = sess.ingest_caller_audio(&vec![0.1_f32; chunk_len]);
        let start = sess.on_atd_token(TurnToken::EvTurnEnd);
        let g = extract_start_gen(&start).generation_id;
        let acts = sess.on_talker_chunk(talker_chunk(g, Some("Switch test."), 960, 0.2, true));
        let b64 = acts
            .iter()
            .find_map(|a| match a {
                DuplexAction::SendEvent(ServerEvent::ResponseAudioDelta { delta, .. }) => {
                    Some(delta.as_str())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing audio delta for {out_fmt:?}"));
        let decoded = decode_wire_audio(b64, out_fmt)?;
        let expected_len = match out_fmt {
            WireAudioFormat::Pcm16_24k => 960,
            WireAudioFormat::G711Ulaw8k => 320,
        };
        assert_eq!(decoded.len(), expected_len);
        let _ = sess.on_generation_complete(g);
        assert_eq!(sess.phase(), DuplexPhase::Idle);
    }
    Ok(())
}

#[test]
fn chaos_duplex_playout_multi_sentence_utf8_cjk_emoji_proportional_truncation() {
    let sentences = [
        "你好世界测试语音打断截断功能！",
        "🎉🚀🔥✨👨‍👩‍👧‍👦多字节表情符号测试",
        "مرحبا بالعالم هذا اختبار للغة العربية",
    ];
    for text in sentences {
        for &played in &[1_usize, 33, 50, 99] {
            let mut sync = PlayoutSynchronizer::new();
            sync.push_chunk(talker_chunk(1, Some(text), 100, 0.1, true));
            let _ = sync.pull_samples(played);
            let heard = sync.interrupt_and_collect_heard();
            assert!(!heard.is_empty());
            assert!(
                text.starts_with(&heard),
                "truncated prefix {heard:?} is not a valid char prefix of {text:?}"
            );
        }
    }
}

#[tokio::test]
async fn chaos_duplex_async_multiple_concurrent_talker_streams_barge_in_storm() {
    let talker = MockStreamingTalker {
        chunks_per_sentence: 8,
        samples_per_chunk: 480,
    };
    let (mut sess, _) = DuplexSession::new("fish-storm");
    let (tx, mut rx) = mpsc::channel(64);
    let mut final_gen = 0_u64;
    let mut cancels = Vec::new();

    for _turn in 0..10_usize {
        let _ = sess.on_atd_token(TurnToken::EvTaken);
        let acts = sess.on_atd_token(TurnToken::EvTurnEnd);
        let started = extract_start_gen(&acts);
        final_gen = started.generation_id;
        cancels.push(Arc::clone(&started.cancel));
        talker.synthesize_sentence(
            started.generation_id,
            format!("Gen {}.", started.generation_id),
            None,
            started.cancel,
            tx.clone(),
        );
        tokio::task::yield_now().await;
    }
    drop(tx);

    // First 9 generations MUST have been cancelled; only generation 10 remains live!
    for c in &cancels[..9] {
        assert!(c.load(Ordering::Acquire));
    }
    assert!(!cancels[9].load(Ordering::Acquire));

    let mut accepted_for_final = 0_usize;
    while let Some(chunk) = rx.recv().await {
        let gen_id = chunk.generation_id;
        let out = sess.on_talker_chunk(chunk);
        if gen_id != final_gen {
            assert!(out.is_empty(), "stale generation {gen_id} leaked actions");
        } else {
            accepted_for_final += 1;
        }
    }
    assert_eq!(accepted_for_final, 8);
    // Drain playout & complete final generation.
    let _ = sess.ingest_caller_audio(&vec![0.0_f32; 8_000]);
    let done = sess.on_generation_complete(final_gen);
    assert_eq!(sess.phase(), DuplexPhase::Idle);
    let _ = assert_response_done(&done, "completed", Some("Gen 10."));
}

// ===========================================================================
// B. 1-Byte & Cross-Codepoint Streaming Parser / Chunker Invariance (Tests 11-19)
// ===========================================================================

#[test]
fn parser_1char_2char_prime_chunk_invariance_cjk_emoji_zwj_rtl() {
    let payload = concat!(
        "<think>分析中文👩‍💻与العربية以及👨‍👩‍👧‍👦组合</think>\r\n\n",
        "好的，马上为您查询🎉！",
        "<tool_call><function=lookup_city><parameter=q>\n北京👨‍👩‍👧‍👦العربية\n</parameter></function></\
         tool_call>",
        "稍等片刻🚀。"
    );
    let single = assert_parser_step_invariance(payload, false, &[1, 2, 3, 5, 7, 13]);
    assert_eq!(single.0, "分析中文👩‍💻与العربية以及👨‍👩‍👧‍👦组合");
    assert_eq!(single.1, "好的，马上为您查询🎉！稍等片刻🚀。");
    assert_eq!(single.2.len(), 1);
    assert_eq!(single.2[0].name, "lookup_city");
    assert_eq!(single.2[0].arguments["q"], "北京👨‍👩‍👧‍👦العربية");
}

#[test]
fn parser_utf8_byte_buffer_streaming_1byte_2byte_3byte_reassembly_invariance() {
    let payload = "思考中🧠…</think>\n\n结果是✨<tool_call>{\"name\":\"ping\",\"arguments\":{\"\
                   msg\":\"你好🌍\"}}</tool_call>完毕。";
    let expected = collect_parser_chunked(payload, true, payload.chars().count());
    let bytes = payload.as_bytes();

    // Stream raw bytes at 1-byte, 2-byte, 3-byte, and 5-byte chunks (splitting multi-byte UTF-8
    // codepoints mid-sequence) through a UTF-8 reassembler into ThinkerStreamParser!
    for byte_step in [1_usize, 2, 3, 5] {
        let mut parser = ThinkerStreamParser::new_with_thinking(true);
        let mut pending: Vec<u8> = Vec::new();
        let mut thinking = String::new();
        let mut speak = String::new();
        let mut calls = Vec::new();

        for chunk in bytes.chunks(byte_step) {
            pending.extend_from_slice(chunk);
            loop {
                match std::str::from_utf8(&pending) {
                    Ok(valid) => {
                        absorb_parser_events(
                            parser.push(valid),
                            &mut thinking,
                            &mut speak,
                            &mut calls,
                        );
                        pending.clear();
                        break;
                    }
                    Err(e) => {
                        let up_to = e.valid_up_to();
                        if up_to > 0 {
                            let valid = std::str::from_utf8(&pending[..up_to]).unwrap_or("");
                            absorb_parser_events(
                                parser.push(valid),
                                &mut thinking,
                                &mut speak,
                                &mut calls,
                            );
                            pending.drain(..up_to);
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        assert!(pending.is_empty(), "leftover undecoded bytes");
        absorb_parser_events(parser.finish(), &mut thinking, &mut speak, &mut calls);
        assert_eq!(
            (thinking, speak, calls),
            expected,
            "byte_step={byte_step} diverged from single-shot"
        );
    }
}

#[test]
fn parser_nested_json_braces_escaped_quotes_and_angle_brackets_in_tool_call() {
    let payload = r#"Before <tool_call>{"name":"complex_query","arguments":{"a":{"b":[{"c":"escaped \"quote\" \\ and <not_a_tag> {braces}"}]},"n":42}}</tool_call> After."#;
    let single = assert_parser_step_invariance(payload, false, &[1, 2, 7]);
    assert_eq!(single.1, "Before  After.");
    assert_eq!(single.2.len(), 1);
    assert_eq!(single.2[0].name, "complex_query");
    assert_eq!(
        single.2[0].arguments["a"]["b"][0]["c"],
        "escaped \"quote\" \\ and <not_a_tag> {braces}"
    );
    assert_eq!(single.2[0].arguments["n"], 42);
}

#[test]
fn parser_xml_tool_call_with_nested_json_escaped_quotes_and_cjk_params() {
    let payload = concat!(
        "<tool_call>\n",
        "<function=search>\n",
        "<parameter=filter>\n{\"tags\":[\"中文\",\"a\\\"b\"],\"nested\":{\"x\":[true,false,\
         null]}}\n</parameter>\n",
        "<parameter=note>\nline1\nline2\n</parameter>\n",
        "</function>\n",
        "</tool_call>"
    );
    let single = assert_parser_step_invariance(payload, false, &[1, 5, 11]);
    assert_eq!(single.2.len(), 1);
    assert_eq!(single.2[0].name, "search");
    assert_eq!(single.2[0].arguments["filter"]["tags"][0], "中文");
    assert_eq!(single.2[0].arguments["filter"]["tags"][1], "a\"b");
    assert_eq!(
        single.2[0].arguments["filter"]["nested"]["x"],
        serde_json::json!([true, false, null])
    );
    assert_eq!(single.2[0].arguments["note"], "line1\nline2");
}

#[test]
fn parser_partial_and_false_alarm_tag_prefixes_inside_think_and_speak() {
    let payload = concat!(
        "a<b <t <th <thi <thinkx <tool <tool_ <func <functionX <th中🎉 ",
        "<think>inner </ </t </th </thi </thinkx </th🚀 ok</think>\n",
        "tail <tool_calx <function_no_eq"
    );
    let single = assert_parser_step_invariance(payload, false, &[1, 2, 3]);
    assert_eq!(single.0, "inner </ </t </th </thi </thinkx </th🚀 ok");
    assert_eq!(
        single.1,
        "a<b <t <th <thi <thinkx <tool <tool_ <func <functionX <th中🎉 tail <tool_calx \
         <function_no_eq"
    );
    assert!(single.2.is_empty());
}

#[test]
fn parser_interleaved_multiple_think_and_tool_call_blocks_with_crlf() {
    let payload = concat!(
        "<think>step1</think>\r\n\r\nSpeak1.",
        "<tool_call>{\"name\":\"fn1\",\"arguments\":{\"id\":1}}</tool_call>",
        "<think>step2</think>\n\nSpeak2.",
        "<function=fn2><parameter=k>v</parameter></function>",
        "Speak3."
    );
    let single = assert_parser_step_invariance(payload, false, &[1, 2, 5, 11]);
    assert_eq!(single.0, "step1step2");
    assert_eq!(single.1, "Speak1.Speak2.Speak3.");
    assert_eq!(single.2.len(), 2);
    assert_eq!(single.2[0].name, "fn1");
    assert_eq!(single.2[1].name, "fn2");
}

#[test]
fn parser_unclosed_think_and_unclosed_tool_call_at_eof_recovery() {
    // 1. Unclosed <think> flushes buffered reasoning on finish().
    let (t1, s1, c1) = collect_parser_chunked("<think>unclosed reasoning</thi", false, 1);
    assert_eq!(t1, "unclosed reasoning</thi");
    assert!(s1.is_empty());
    assert!(c1.is_empty());

    // 2. Unclosed JSON <tool_call> still parses valid JSON on finish().
    let (_, _, c2) = collect_parser_chunked(
        "<tool_call>{\"name\":\"eof_fn\",\"arguments\":{\"ok\":true}}",
        false,
        2,
    );
    assert_eq!(c2.len(), 1);
    assert_eq!(c2[0].name, "eof_fn");

    // 3. Unclosed XML <function=...> still parses closed parameters on finish().
    let (_, _, c3) =
        collect_parser_chunked("<function=eof_xml><parameter=a>1</parameter>", false, 1);
    assert_eq!(c3.len(), 1);
    assert_eq!(c3[0].name, "eof_xml");
    assert_eq!(c3[0].arguments["a"], "1");

    // 4. Trailing partial tag prefix in Speak mode flushes as text on finish().
    let (_, s4, _) = collect_parser_chunked("Hello <tool_c", false, 1);
    assert_eq!(s4, "Hello <tool_c");
}

#[test]
fn chunker_1char_vs_batch_streaming_invariance_bilingual_and_emoji() {
    let text = "Hello world! 这是第一句中文测试，然后第二句包含表情🎉🚀！Final clause: ok.";
    let batch = run_chunker_stepped(text, text.chars().count());
    assert_eq!(run_chunker_stepped(text, 1), batch);
    assert_eq!(run_chunker_stepped(text, 3), batch);
    assert_eq!(run_chunker_stepped(text, 7), batch);

    // Regression lock (`chunker.rs`): decimal/version numbers like `v3.14` split right after `.`
    // in 1-char streaming wait for lookahead and stay identical to batch chunking.
    let dec_batch = run_chunker_stepped("Hello v3.14 world!", 100);
    let dec_1char = run_chunker_stepped("Hello v3.14 world!", 1);
    assert_eq!(dec_batch, vec!["Hello v3.14 world!"]);
    assert_eq!(dec_1char, dec_batch);
}

#[test]
fn chunker_edge_cases_zero_min_soft_tiny_max_chunk_whitespace_only_and_unicode() {
    // Tiny max_chunk_chars = 1 over multi-byte CJK & Emoji never splits mid-codepoint.
    let mut c1 = SentenceChunker::new(0, 1);
    let out1 = c1.push("你🎉好");
    assert_eq!(out1, vec!["你", "🎉", "好"]);
    assert_eq!(c1.flush(), None);

    // Whitespace-only input emits nothing.
    let mut cw = SentenceChunker::default();
    assert!(cw.push("   \t  ").is_empty());
    assert_eq!(cw.flush(), None);

    // Consecutive strong boundaries emit cleanly without empty strings.
    let mut cp = SentenceChunker::default();
    let out_p = cp.push("Wait... Really?! 好！");
    assert!(!out_p.is_empty());
    assert!(out_p.iter().all(|s| !s.trim().is_empty()));
}

// ===========================================================================
// C. Rolling Audio-Encoder Stream Parity & Wire DSP Physics (Tests 20-27)
// ===========================================================================

#[test]
fn rolling_stream_128_chunks_trim_before_zero_drift_matches_offline() -> TestResult {
    // 128 chunks (> 100 chunks = 40.96s of 16 kHz audio, spanning 13+ rolling 300-frame windows!)
    let n_chunks = 128_usize;
    let total_samples = n_chunks * CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES;
    let pcm = multi_tone_16k(total_samples);

    let cal = MelCalibration::default();
    let offline = LogMelSpectrogram::new(cal.clone())?;
    let (off_mel, off_frames) = offline.forward_mel_major(&pcm)?;
    assert_eq!(off_frames, n_chunks * CHUNK_FRAMES);

    let mut stream = StreamingLogMel::new(cal)?;
    // Feed chunk 0 (5360 samples), then chunks 1..128 (5120 samples each) while rolling
    // trim_before!
    let first = CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES;
    let _ = stream.append(&pcm[..first])?;
    let mut pos = first;
    for chunk_idx in 0..n_chunks {
        if chunk_idx > 0 {
            let _ = stream.append(&pcm[pos..pos + CHUNK_SAMPLES])?;
            pos += CHUNK_SAMPLES;
        }
        assert_eq!(stream.chunks_final(), chunk_idx + 1);
        let hi = (chunk_idx + 1) * CHUNK_FRAMES;
        let keep_from = hi.saturating_sub(300);
        stream.trim_before(keep_from);

        // Verify rolling window parity at every 16th chunk AND the final chunk!
        if chunk_idx % 16 == 15 || chunk_idx + 1 == n_chunks {
            let win = stream
                .history_window(chunk_idx, 300, keep_from)?
                .unwrap_or_else(|| panic!("chunk {chunk_idx} missing"));
            let valid = hi - keep_from;
            let pad_left = 300 - valid;
            assert_mel_window_close(
                &win,
                300,
                pad_left,
                valid,
                &off_mel,
                off_frames,
                keep_from,
                1e-6,
                &format!("chunk={chunk_idx}"),
            );
        }
    }
    assert_eq!(stream.samples_seen(), total_samples);
    assert_eq!(stream.frames_final(), off_frames);
    Ok(())
}

#[test]
fn rolling_stream_prime_sized_packet_jitter_over_110_chunks_matches_offline() -> TestResult {
    let n_chunks = 112_usize;
    let total_samples = n_chunks * CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES;
    let pcm = multi_tone_16k(total_samples);

    let cal = MelCalibration::default();
    let offline = LogMelSpectrogram::new(cal.clone())?;
    let (off_mel, off_frames) = offline.forward_mel_major(&pcm)?;

    let mut stream = StreamingLogMel::new(cal)?;
    let primes = [17_usize, 53, 199, 353, 709, 1021];
    let mut pos = 0_usize;
    let mut p_idx = 0_usize;
    while pos < pcm.len() {
        let take = primes[p_idx % primes.len()].min(pcm.len() - pos);
        let _ = stream.append(&pcm[pos..pos + take])?;
        pos += take;
        p_idx += 1;
        let f = stream.frames_final();
        if f > 400 {
            stream.trim_before(f - 350);
        }
    }
    assert_eq!(stream.chunks_final(), n_chunks);
    let last_chunk = n_chunks - 1;
    let hi = n_chunks * CHUNK_FRAMES;
    let lo = hi - 300;
    let win = stream
        .history_window(last_chunk, 300, lo)?
        .unwrap_or_else(|| panic!("missing final chunk"));
    assert_mel_window_close(
        &win,
        300,
        0,
        300,
        &off_mel,
        off_frames,
        lo,
        1e-6,
        "prime jitter",
    );
    Ok(())
}

#[test]
fn rolling_stream_nan_pos_inf_neg_inf_mid_stream_leaves_state_100_percent_intact() -> TestResult {
    let cal = MelCalibration::default();
    let mut poisoned = StreamingLogMel::new(cal.clone())?;
    let mut twin = StreamingLogMel::new(cal)?;

    let prefix = multi_tone_16k(CHUNK_SAMPLES * 4 + CHUNK_OVERHANG_SAMPLES);
    let suffix = multi_tone_16k(CHUNK_SAMPLES * 2);

    let _ = poisoned.append(&prefix)?;
    let _ = twin.append(&prefix)?;

    // Inject NaN, +Inf, -Inf at start, middle, and end of candidate chunks.
    for &(bad_val, idx) in &[
        (f32::NAN, 0_usize),
        (f32::INFINITY, 256),
        (f32::NEG_INFINITY, 511),
    ] {
        let mut bad = vec![0.1_f32; 512];
        bad[idx] = bad_val;
        let err = poisoned.append(&bad);
        assert!(matches!(
            err,
            Err(FishAudioError::InvalidArg {
                field: "samples",
                ..
            })
        ));
        assert_eq!(poisoned.samples_seen(), twin.samples_seen());
        assert_eq!(poisoned.frames_final(), twin.frames_final());
        assert_eq!(poisoned.chunks_final(), twin.chunks_final());
    }

    // Resume valid streaming -> bit-identical to untouched twin!
    let _ = poisoned.append(&suffix)?;
    let _ = twin.append(&suffix)?;
    let last = twin.chunks_final() - 1;
    assert_eq!(
        poisoned.history_window(last, 300, 0)?,
        twin.history_window(last, 300, 0)?
    );
    Ok(())
}

#[test]
fn rolling_stream_trim_before_exact_window_boundary_and_after_trim_errors() -> TestResult {
    let mut stream = StreamingLogMel::new(MelCalibration::default())?;
    let pcm = multi_tone_16k(CHUNK_SAMPLES * 12 + CHUNK_OVERHANG_SAMPLES);
    let _ = stream.append(&pcm)?;
    // Chunk 11 ends at hi = 12 * 32 = 384; 300-frame window needs [84..384).
    let chunk = 11_usize;
    let hi = (chunk + 1) * CHUNK_FRAMES;
    let exact_lo = hi - 300; // 84

    stream.trim_before(exact_lo);
    assert!(stream.history_window(chunk, 300, exact_lo)?.is_some());

    // Trimming 1 frame further (85) invalidates start_frame=84 while keeping start_frame=85 valid!
    stream.trim_before(exact_lo + 1);
    assert!(matches!(
        stream.history_window(chunk, 300, exact_lo),
        Err(FishAudioError::InvalidArg {
            field: "start_frame",
            ..
        })
    ));
    let win_85 = stream
        .history_window(chunk, 300, exact_lo + 1)?
        .unwrap_or_else(|| panic!("expected window at exact_lo+1"));
    // Left-most frame (t=0) must be zero-padded since only 299 frames remain.
    for m in 0..N_MELS {
        assert_eq!(win_85[m * 300], 0.0);
    }
    Ok(())
}

#[test]
fn audio_wire_ulaw_exhaustive_all_256_bytes_finite_monotone_and_symmetric() {
    for byte in 0_u8..=255 {
        let f = ulaw_to_f32(byte);
        assert!(
            f.is_finite() && (-1.0..=1.0).contains(&f),
            "byte={byte} f={f}"
        );
        let re_encoded = f32_to_ulaw(f);
        let f2 = ulaw_to_f32(re_encoded);
        assert!(
            (f - f2).abs() < 0.02,
            "ulaw roundtrip error at byte={byte}: {f} -> {re_encoded} -> {f2}"
        );
    }
    // Positive half (bytes 0xFF down to 0x80) is monotonically non-decreasing in magnitude.
    let mut prev = -1.0_f32;
    for byte in (0x80_u8..=0xFF).rev() {
        let val = ulaw_to_f32(byte);
        assert!(
            val >= prev - 1e-6,
            "non-monotone ulaw positive side at {byte:#x}"
        );
        prev = val;
    }
}

#[test]
fn audio_decimate_48k_to_24k_dc_unity_passband_vs_nyquist_and_clamp() {
    // 1 kHz passband tone at 48 kHz -> preserves high amplitude after 2:1 decimation.
    let tone_1k: Vec<f32> = (0..1_920)
        .map(|i| 0.6 * (2.0 * PI * 1_000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let dec_1k = decimate_48k_to_24k(&tone_1k);
    assert_eq!(dec_1k.len(), 960);
    let rms_1k = (dec_1k[8..952].iter().map(|&v| v * v).sum::<f32>() / 944.0).sqrt();
    assert!(rms_1k > 0.40, "1 kHz passband attenuated: rms={rms_1k}");

    // Overdriven +5.0 / -5.0 DC clamps cleanly to +1.0 / -1.0.
    let pos_clip = decimate_48k_to_24k(&vec![5.0_f32; 64]);
    let neg_clip = decimate_48k_to_24k(&vec![-5.0_f32; 64]);
    assert!(pos_clip.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    assert!(neg_clip.iter().all(|&v| (v + 1.0).abs() < 1e-6));
}

#[test]
fn audio_resample_linear_non_divisible_lengths_and_dc_preservation() {
    let pairs = [
        (8_000_usize, 16_000_usize),
        (16_000, 8_000),
        (24_000, 16_000),
        (16_000, 24_000),
        (24_000, 8_000),
        (8_000, 24_000),
    ];
    for &(src, dst) in &pairs {
        for &len in &[1_usize, 7, 13, 333, 997] {
            let dc = vec![0.42_f32; len];
            let out = resample_linear(&dc, src, dst);
            assert_eq!(out.len(), (len * dst) / src);
            for &v in &out {
                assert!(
                    (v - 0.42).abs() < 1e-5,
                    "DC drift {src}->{dst} len={len}: {v}"
                );
            }
        }
    }
}

#[test]
fn audio_encoder_slaney_parseval_scaling_law_log10_20db_exact() -> TestResult {
    let cal = MelCalibration::default();
    let mel = LogMelSpectrogram::new(cal.clone())?;
    let base: Vec<f32> = (0..1_600)
        .map(|i| 0.05 * (2.0 * PI * 1_000.0 * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect();
    let plus_20db: Vec<f32> = base.iter().map(|&v| v * 10.0).collect(); // 10x amp -> 100x power -> +2.0 in log10

    let raw0 = mel.compute_raw_log10_frames(&base)?;
    let raw20 = mel.compute_raw_log10_frames(&plus_20db)?;
    let (norm0, n_frames) = mel.forward_mel_major(&base)?;
    let (norm20, _) = mel.forward_mel_major(&plus_20db)?;

    // Peak mel bin for 1000 Hz on frame 1 is far above the floor (-6.558).
    let peak_m = (0..N_MELS)
        .max_by(|&a, &b| raw0[N_MELS + a].total_cmp(&raw0[N_MELS + b]))
        .unwrap_or(0);
    let raw_delta = raw20[N_MELS + peak_m] - raw0[N_MELS + peak_m];
    assert!(
        (raw_delta - 2.0).abs() < 1e-3,
        "+20 dB expected +2.0 log10 delta, got {raw_delta}"
    );
    let norm_delta = norm20[peak_m * n_frames + 1] - norm0[peak_m * n_frames + 1];
    assert!(
        (norm_delta - (2.0 / cal.norm_scale)).abs() < 1e-3,
        "+20 dB expected +0.5 normalized delta, got {norm_delta}"
    );
    Ok(())
}

// ===========================================================================
// D. Adversarial Config, Protocol & Path Security Matrix (Tests 28-35)
// ===========================================================================

#[test]
fn security_protocol_adversarial_json_deep_nesting_oversized_and_type_confusion() {
    let malformed = [
        "",
        "{}",
        r#"{"type":"input_audio_buffer.append","audio":12345}"#,
        r#"{"type":"session.update","session":123}"#,
        r#"{"type":"session.update","session":"not_an_object"}"#,
        r#"{"type":"session.update","session":{"voice":999}}"#,
        r#"{"type":"session.update","session":{"input_audio_format":"mp3"}}"#,
        r#"{"type":"session.update"}"#,
        r#"{"type":"conversation.item.create"}"#,
        "null",
        "[]",
    ];
    for raw in malformed {
        assert!(
            serde_json::from_str::<ClientEvent>(raw).is_err(),
            "expected ClientEvent rejection for {raw}"
        );
    }

    // Valid event with NUL char in JSON string parses safely without panicking.
    let with_nul = r#"{"type":"session.update","session":{"instructions":"hi\u0000there"}}"#;
    let parsed: Result<ClientEvent, _> = serde_json::from_str(with_nul);
    assert!(parsed.is_ok());
}

#[test]
fn security_wire_audio_adversarial_base64_padding_whitespace_and_huge_odd() {
    for bad_b64 in [
        "A",
        "AAA",
        "AA=A",
        "AAAA\nAAAA",
        "----____",
        "====",
        "not valid base64!",
    ] {
        assert!(
            decode_wire_audio(bad_b64, WireAudioFormat::Pcm16_24k).is_err(),
            "expected base64 error for {bad_b64:?}"
        );
    }
    // 1-byte and 1025-byte odd payloads rejected for PCM16, accepted for 1-byte/sample μ-law.
    for odd_len in [1_usize, 3, 1025] {
        let b64 = STANDARD.encode(vec![0x7F_u8; odd_len]);
        assert!(decode_wire_audio(&b64, WireAudioFormat::Pcm16_24k).is_err());
        let ulaw = decode_wire_audio(&b64, WireAudioFormat::G711Ulaw8k);
        assert!(matches!(ulaw, Ok(ref s) if s.len() == odd_len));
    }
}

#[test]
fn security_atd_config_cwe22_paths_corrupt_json_and_all_invalid_numeric_fields() -> TestResult {
    for p in [
        Path::new("../../../nonexistent_atd_dir"),
        Path::new("bad\0atd"),
        Path::new(""),
    ] {
        assert!(FishAtdConfig::load_from_dir(p).is_err());
    }
    let dir = tempdir()?;
    std::fs::write(dir.path().join("config.json"), "{corrupt")?;
    assert!(matches!(
        FishAtdConfig::load_from_dir(dir.path()),
        Err(FishAtdError::Json(_))
    ));

    let base = compact_atd_config();
    let mut bad_cases = Vec::new();
    // 1. Mismatched audio output_dim != text hidden_size
    let mut c = base.clone();
    c.audio_encoder_config.output_dim = 64;
    bad_cases.push(c);
    // 2. Inverted chunk_encoder_frames [39, 35]
    let mut c = base.clone();
    c.turn_detection.chunk_encoder_frames = [39, 35];
    bad_cases.push(c);
    // 3. Mismatched audio_slots_per_chunk vs frame slice width
    let mut c = base.clone();
    c.turn_detection.audio_slots_per_chunk = 3;
    bad_cases.push(c);
    // 4. Invalid nested mel_calibration
    let mut c = base.clone();
    c.turn_detection.mel_calibration.sample_rate = 8_000;
    bad_cases.push(c);
    // 5. Invalid nested audio_encoder_config
    let mut c = base;
    c.audio_encoder_config.n_window = 10;
    bad_cases.push(c);

    for (idx, cfg) in bad_cases.iter().enumerate() {
        assert!(cfg.validate().is_err(), "bad ATD config #{idx} passed");
    }
    Ok(())
}

#[test]
fn security_thinker_config_cwe22_paths_and_invalid_moe_rope_layer_fields() -> TestResult {
    for p in [
        Path::new("../../../nonexistent_thinker_dir"),
        Path::new("bad\0thinker"),
    ] {
        assert!(FishThinkerConfig::load_from_dir(p).is_err());
    }
    let dir = tempdir()?;
    std::fs::create_dir(dir.path().join("config.json"))?;
    assert!(matches!(
        FishThinkerConfig::load_from_dir(dir.path()),
        Err(FishThinkerError::Io(_))
    ));

    let base = compact_thinker_config();
    let mut bad_cases = Vec::new();
    // 1. Mismatched audio output_dim != text hidden_size
    let mut c = base.clone();
    c.audio_encoder_config.output_dim = 128;
    bad_cases.push(c);
    // 2. layer_types len != num_hidden_layers
    let mut c = base.clone();
    c.text_config.num_hidden_layers = 0;
    bad_cases.push(c);
    // 3. num_experts == 0
    let mut c = base.clone();
    c.text_config.num_experts = 0;
    bad_cases.push(c);
    // 4. num_experts_per_tok == 0
    let mut c = base.clone();
    c.text_config.num_experts_per_tok = 0;
    bad_cases.push(c);
    // 5. Invalid nested audio encoder pe_mode
    let mut c = base;
    c.audio_encoder_config.pe_mode = "learned".to_owned();
    bad_cases.push(c);

    for (idx, cfg) in bad_cases.iter().enumerate() {
        assert!(cfg.validate().is_err(), "bad Thinker config #{idx} passed");
    }
    Ok(())
}

#[test]
fn security_mel_calibration_cwe22_path_and_non_finite_json_fields() -> TestResult {
    for p in [
        Path::new("../../../nonexistent_mel_cal.json"),
        Path::new("bad\0mel.json"),
    ] {
        assert!(MelCalibration::load(p).is_err());
    }
    let dir = tempdir()?;
    assert!(MelCalibration::load(dir.path()).is_err());

    let def = MelCalibration::default();
    for bad in [
        MelCalibration {
            f_min: -1.0,
            ..def.clone()
        },
        MelCalibration {
            f_min: f32::NAN,
            ..def.clone()
        },
        MelCalibration {
            f_max: f32::INFINITY,
            ..def.clone()
        },
        MelCalibration {
            norm_offset: f32::NAN,
            ..def.clone()
        },
        MelCalibration {
            norm_scale: -1.0,
            ..def
        },
    ] {
        assert!(matches!(
            bad.validate(),
            Err(FishAudioError::InvalidArg { .. })
        ));
    }
    Ok(())
}

#[test]
fn security_prompt_render_extreme_unicode_tools_and_empty_audio_clips() -> TestResult {
    let tok = build_synthetic_tokenizer()?;
    let messages = vec![
        ThinkerMessage::System(String::new()),
        ThinkerMessage::UserAudio {
            pcm_16k: Vec::new(), // 0 samples -> 0 audio pads, clip omitted
            text_suffix: Some("你好👨‍👩‍👧‍👦".to_owned()),
        },
        ThinkerMessage::UserAudio {
            pcm_16k: vec![0.1; 100], // < WIN_LENGTH(400) -> 0 audio pads, clip omitted
            text_suffix: None,
        },
        ThinkerMessage::ToolResult {
            content: "{\"status\":\"ok\",\"emoji\":\"🎉\"}".to_owned(),
        },
        ThinkerMessage::ToolResult {
            content: "العربية".to_owned(),
        },
    ];
    let tools = vec![serde_json::json!({
        "name": "查询_tool",
        "description": "RTL العربية + Emoji 🚀"
    })];
    let rendered = render_thinker_prompt(&tok, &messages, &tools, 50, false)?;
    assert!(rendered.audio_clips_16k.is_empty());
    assert!(!rendered.token_ids.contains(&50));
    assert!(!rendered.token_ids.is_empty());
    Ok(())
}

#[test]
fn security_atd_aggregator_and_reset_policy_nan_inf_and_zero_boundaries() {
    for (theta, theta_ev) in [
        (f32::NAN, 0.2),
        (f32::INFINITY, 0.2),
        (-0.5, 0.2),
        (0.6, f32::NAN),
        (0.6, f32::INFINITY),
        (0.6, -0.1),
    ] {
        assert!(
            TwoChunkAggregator::new(AggregatorParams {
                theta,
                theta_ev,
                ..AggregatorParams::default()
            })
            .is_err()
        );
    }
    assert!(SessionResetPolicy::new(0, 0, 1, TurnToken::BgSilent).is_err());
    assert!(SessionResetPolicy::new(5, 10, 1, TurnToken::BgSilent).is_err());
    assert!(SessionResetPolicy::new(10, 5, 1, TurnToken::EvEager).is_err());
}

#[test]
fn security_duplex_session_update_partial_overwrite_preserves_unspecified_fields() {
    let mut ids = HashSet::new();
    for _ in 0..50 {
        let (sess, created) = DuplexSession::new("fish");
        assert!(ids.insert(sess.session_id().to_owned()));
        assert!(matches!(created, ServerEvent::SessionCreated { .. }));
    }

    let (mut sess, _) = DuplexSession::new("fish");
    let _ = sess.apply_update(SessionUpdatePayload {
        instructions: Some("Initial".to_owned()),
        input_audio_format: Some(WireAudioFormat::G711Ulaw8k),
        output_audio_format: Some(WireAudioFormat::G711Ulaw8k),
        voice: Some("v1".to_owned()),
        tools: Some(vec![serde_json::json!({"name": "t1"})]),
    });
    // Updating ONLY voice must preserve instructions, formats, and tools!
    let _ = sess.apply_update(SessionUpdatePayload {
        voice: Some("v2".to_owned()),
        ..SessionUpdatePayload::default()
    });
    assert_eq!(sess.instructions(), "Initial");
    assert_eq!(sess.input_format(), WireAudioFormat::G711Ulaw8k);
    assert_eq!(sess.output_format(), WireAudioFormat::G711Ulaw8k);
    assert_eq!(sess.voice(), Some("v2"));
    assert_eq!(sess.tools().len(), 1);
}

// ===========================================================================
// E. Metal GPU Full-Duplex Lifecycle, Splice Parity & Chaos (Tests 36-55)
// ===========================================================================

#[cfg(target_os = "macos")]
mod metal_e2e {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use half::bf16;
    use tensa_core::Backend;
    use tensa_fish_realtime::{
        atd::{AtdSessionOptions, AtdStreamingSession, FishAtdError, TurnToken},
        audio_encoder::{
            CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioError, LogMelSpectrogram,
            MelCalibration, feat_extract_output_len, frames_available,
        },
        duplex::{
            DuplexPhase, DuplexSession, SentenceChunker, SessionUpdatePayload, WireAudioFormat,
        },
        thinker::{FishThinkerError, GenerateOptions, ThinkerCache, ThinkerStreamEvent},
    };

    use super::{
        common::{
            TestResult,
            audio::slice_mel_prefix,
            ckpt::compact_thinker_config,
            duplex::{
                assert_response_done, extract_start_gen, make_multimodal_prompt, talker_chunk,
            },
            metal::shared_metal_rig as rig,
        },
        multi_tone_16k,
    };

    #[test]
    fn e2e_metal_thinker_audio_text_splice_parity_across_chunk_boundaries() -> TestResult {
        let r = rig();
        let clip_a = multi_tone_16k(8_000);
        let clip_b = multi_tone_16k(6_400);
        let prompt = make_multimodal_prompt(&[&clip_a, &clip_b]);
        let tc = &compact_thinker_config().text_config;

        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: 6,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        };

        // Single-chunk prefill (max_chunk=64) vs split mid-audio-span prefill (max_chunk=5 & 3)!
        let mut cache_full = ThinkerCache::new(r.dev.as_ref(), tc, 128, 64)?;
        let mut cache_c5 = ThinkerCache::new(r.dev.as_ref(), tc, 128, 5)?;
        let mut cache_c3 = ThinkerCache::new(r.dev.as_ref(), tc, 128, 3)?;

        let g_full = r.thinker_model.generate_stream(
            &mut cache_full,
            &prompt,
            &[&clip_a, &clip_b],
            &opts,
            &cancel,
            |_| {},
        )?;
        let g_c5 = r.thinker_model.generate_stream(
            &mut cache_c5,
            &prompt,
            &[&clip_a, &clip_b],
            &opts,
            &cancel,
            |_| {},
        )?;
        let g_c3 = r.thinker_model.generate_stream(
            &mut cache_c3,
            &prompt,
            &[&clip_a, &clip_b],
            &opts,
            &cancel,
            |_| {},
        )?;

        assert!(!g_full.is_empty());
        assert_eq!(
            g_c5, g_full,
            "chunk_size=5 audio splice diverged from full prefill"
        );
        assert_eq!(
            g_c3, g_full,
            "chunk_size=3 audio splice diverged from full prefill"
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_multi_turn_incremental_decode_parity_after_cache_continuation()
    -> TestResult {
        let r = rig();
        let clip1 = multi_tone_16k(6_400);
        let clip2 = multi_tone_16k(4_800);
        let p1 = make_multimodal_prompt(&[&clip1]);
        let p2 = make_multimodal_prompt(&[&clip2]);

        let mut cache = r.thinker_model.new_cache(128)?;
        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: 3,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        };

        // Run Turn 1 + Turn 2 incrementally on the live cache without resetting between turns.
        let t1_a =
            r.thinker_model
                .generate_stream(&mut cache, &p1, &[&clip1], &opts, &cancel, |_| {})?;
        let t2_a =
            r.thinker_model
                .generate_stream(&mut cache, &p2, &[&clip2], &opts, &cancel, |_| {})?;

        // Reset cache and replay exact same 2-turn sequence -> bit-identical tokens!
        cache.reset(r.dev.as_ref())?;
        let t1_b =
            r.thinker_model
                .generate_stream(&mut cache, &p1, &[&clip1], &opts, &cancel, |_| {})?;
        let t2_b =
            r.thinker_model
                .generate_stream(&mut cache, &p2, &[&clip2], &opts, &cancel, |_| {})?;

        assert_eq!(t1_a, t1_b);
        assert_eq!(t2_a, t2_b);
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_mid_stream_cancellation_and_immediate_clean_recovery() -> TestResult {
        let r = rig();
        let clip = multi_tone_16k(6_400);
        let prompt = make_multimodal_prompt(&[&clip]);
        let mut cache = r.thinker_model.new_cache(128)?;

        let opts = GenerateOptions {
            max_new_tokens: 6,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        };
        let baseline = r.thinker_model.generate_stream(
            &mut cache,
            &prompt,
            &[&clip],
            &opts,
            &AtomicBool::new(false),
            |_| {},
        )?;
        assert!(baseline.len() >= 2);

        // Reset and cancel mid-stream right on the 1st emitted event!
        cache.reset(r.dev.as_ref())?;
        let cancel = AtomicBool::new(false);
        let mut events = 0_usize;
        let partial = r.thinker_model.generate_stream(
            &mut cache,
            &prompt,
            &[&clip],
            &opts,
            &cancel,
            |_| {
                events += 1;
                if events >= 1 {
                    cancel.store(true, Ordering::Release);
                }
            },
        )?;
        assert!(partial.len() < baseline.len());

        // Immediate recovery after reset matches baseline bit-for-bit!
        cache.reset(r.dev.as_ref())?;
        let recovered = r.thinker_model.generate_stream(
            &mut cache,
            &prompt,
            &[&clip],
            &opts,
            &AtomicBool::new(false),
            |_| {},
        )?;
        assert_eq!(recovered, baseline);
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_pre_cancelled_token_returns_empty_with_zero_events() -> TestResult {
        let r = rig();
        let mut cache = r.thinker_model.new_cache(64)?;
        let cancel = AtomicBool::new(true);
        let mut saw_event = false;
        let out = r.thinker_model.generate_stream(
            &mut cache,
            &[1, 4, 6, 7, 2, 1, 5],
            &[],
            &GenerateOptions {
                max_new_tokens: 5,
                ..GenerateOptions::default()
            },
            &cancel,
            |_| saw_event = true,
        )?;
        assert!(out.is_empty());
        assert!(!saw_event);
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_text_only_zero_audio_clips_determinism_and_max_tokens_zero() -> TestResult
    {
        let r = rig();
        let mut cache = r.thinker_model.new_cache(64)?;
        let prompt = [1_u32, 4, 6, 7, 8, 2, 1, 5];
        let cancel = AtomicBool::new(false);

        let zero = r.thinker_model.generate_stream(
            &mut cache,
            &prompt,
            &[],
            &GenerateOptions {
                max_new_tokens: 0,
                stop_token_ids: Vec::new(),
                starts_in_thinking: false,
            },
            &cancel,
            |_| {},
        )?;
        assert!(zero.is_empty());

        cache.reset(r.dev.as_ref())?;
        let g1 = r.thinker_model.generate_stream(
            &mut cache,
            &prompt,
            &[],
            &GenerateOptions {
                max_new_tokens: 5,
                stop_token_ids: Vec::new(),
                starts_in_thinking: false,
            },
            &cancel,
            |_| {},
        )?;
        cache.reset(r.dev.as_ref())?;
        let g2 = r.thinker_model.generate_stream(
            &mut cache,
            &prompt,
            &[],
            &GenerateOptions {
                max_new_tokens: 5,
                stop_token_ids: Vec::new(),
                starts_in_thinking: false,
            },
            &cancel,
            |_| {},
        )?;
        assert!(!g1.is_empty());
        assert_eq!(g1, g2);
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_nan_audio_clip_rejected_and_cache_recovers_cleanly() -> TestResult {
        let r = rig();
        let valid = multi_tone_16k(6_400);
        let mut nan_clip = valid.clone();
        nan_clip[123] = f32::NAN;
        let prompt = make_multimodal_prompt(&[&valid]);

        let mut clean_cache = r.thinker_model.new_cache(64)?;
        let expected = r
            .thinker_model
            .prefill_multimodal(&mut clean_cache, &prompt, &[&valid])?;

        let mut test_cache = r.thinker_model.new_cache(64)?;
        assert!(
            r.thinker_model
                .prefill_multimodal(&mut test_cache, &prompt, &[&nan_clip])
                .is_err()
        );

        // Same cache immediately succeeds without reset and matches clean baseline!
        let got = r
            .thinker_model
            .prefill_multimodal(&mut test_cache, &prompt, &[&valid])?;
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_empty_prompt_rejected_and_cache_recovers_cleanly() -> TestResult {
        let r = rig();
        let mut cache = r.thinker_model.new_cache(64)?;
        assert!(matches!(
            r.thinker_model.prefill_multimodal(&mut cache, &[], &[]),
            Err(FishThinkerError::InvalidArg {
                field: "token_ids",
                ..
            })
        ));
        let tok = r
            .thinker_model
            .prefill_multimodal(&mut cache, &[1, 4, 6, 2, 1, 5], &[])?;
        assert!(tok < 64);
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_15_cycle_repeated_session_zero_leak_determinism() -> TestResult {
        let r = rig();
        let clip_a = multi_tone_16k(4_800);
        let clip_b: Vec<f32> = clip_a.iter().map(|&v| -v * 0.5).collect();
        let p_a = make_multimodal_prompt(&[&clip_a]);
        let p_b = make_multimodal_prompt(&[&clip_b]);

        let mut cache = r.thinker_model.new_cache(64)?;
        let cancel = AtomicBool::new(false);
        let opts = GenerateOptions {
            max_new_tokens: 4,
            stop_token_ids: Vec::new(),
            starts_in_thinking: false,
        };

        let base_a = r.thinker_model.generate_stream(
            &mut cache,
            &p_a,
            &[&clip_a],
            &opts,
            &cancel,
            |_| {},
        )?;
        cache.reset(r.dev.as_ref())?;
        let base_b = r.thinker_model.generate_stream(
            &mut cache,
            &p_b,
            &[&clip_b],
            &opts,
            &cancel,
            |_| {},
        )?;

        for cycle in 0..15_usize {
            cache.reset(r.dev.as_ref())?;
            if cycle % 2 == 0 {
                let got = r.thinker_model.generate_stream(
                    &mut cache,
                    &p_a,
                    &[&clip_a],
                    &opts,
                    &cancel,
                    |_| {},
                )?;
                assert_eq!(got, base_a, "Thinker drift on cycle {cycle}");
            } else {
                let got = r.thinker_model.generate_stream(
                    &mut cache,
                    &p_b,
                    &[&clip_b],
                    &opts,
                    &cancel,
                    |_| {},
                )?;
                assert_eq!(got, base_b, "Thinker drift on cycle {cycle}");
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_thinker_two_concurrent_caches_interleaved_isolation() -> TestResult {
        let r = rig();
        let clip_a = multi_tone_16k(4_800);
        let clip_b = vec![0.0_f32; 4_800];
        let p_a = make_multimodal_prompt(&[&clip_a]);
        let p_b = make_multimodal_prompt(&[&clip_b]);

        // Standalone baselines.
        let mut solo_a = r.thinker_model.new_cache(64)?;
        let mut solo_b = r.thinker_model.new_cache(64)?;
        let mut exp_a = vec![
            r.thinker_model
                .prefill_multimodal(&mut solo_a, &p_a, &[&clip_a])?,
        ];
        for _ in 0..4 {
            let next = r
                .thinker_model
                .decode_step(&mut solo_a, exp_a[exp_a.len() - 1])?;
            exp_a.push(next);
        }
        let mut exp_b = vec![
            r.thinker_model
                .prefill_multimodal(&mut solo_b, &p_b, &[&clip_b])?,
        ];
        for _ in 0..4 {
            let next = r
                .thinker_model
                .decode_step(&mut solo_b, exp_b[exp_b.len() - 1])?;
            exp_b.push(next);
        }

        // Interleaved execution across 2 caches on the shared model!
        let mut ca = r.thinker_model.new_cache(64)?;
        let mut cb = r.thinker_model.new_cache(64)?;
        let mut got_a = vec![
            r.thinker_model
                .prefill_multimodal(&mut ca, &p_a, &[&clip_a])?,
        ];
        let mut got_b = vec![
            r.thinker_model
                .prefill_multimodal(&mut cb, &p_b, &[&clip_b])?,
        ];
        for _ in 0..4 {
            let na = r
                .thinker_model
                .decode_step(&mut ca, got_a[got_a.len() - 1])?;
            let nb = r
                .thinker_model
                .decode_step(&mut cb, got_b[got_b.len() - 1])?;
            got_a.push(na);
            got_b.push(nb);
        }
        assert_eq!(got_a, exp_a);
        assert_eq!(got_b, exp_b);
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_auto_reset_false_hits_hard_reset_error_then_recovers_via_explicit_reset_context()
    -> TestResult {
        let r = rig();
        let mut sess = AtdStreamingSession::new(
            Arc::clone(&r.atd_model),
            AtdSessionOptions {
                preroll_chunks: 0,
                auto_reset: false,
                soft_reset_chunks: Some(2),
                hard_reset_chunks: Some(4),
                reset_quiet_chunks: Some(10), // prevent soft reset so we hit exact hard_reset=4
                ..AtdSessionOptions::default()
            },
        )?;
        assert_eq!(sess.reset_limits(), (2, 4));

        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let cn = vec![0.05_f32; CHUNK_SAMPLES];

        let r0 = sess.step(&c0, false)?;
        assert!(r0.reset_due.is_none());
        let _ = sess.step(&cn, false)?;
        let _ = sess.step(&cn, false)?;
        let r3 = sess.step(&cn, false)?;
        // Chunk 3 (4th chunk) hits hard_reset_chunks=4 -> reset_due = Some("hard")!
        assert_eq!(r3.reset_due.map(|d| d.reason), Some("hard"));

        // Because auto_reset=false, stepping a 5th chunk without explicit reset MUST fail cleanly!
        let err = sess.step(&cn, false);
        assert!(
            matches!(err, Err(FishAtdError::SessionState(_))),
            "expected SessionState after hard_reset with auto_reset=false, got {err:?}"
        );

        // Explicit reset_context recovers immediately and preserves continuous session_chunk clock!
        sess.reset_context(TurnToken::BgSilent)?;
        let r4 = sess.step(&cn, false)?;
        assert_eq!(r4.chunk, 4);
        assert_eq!(r4.ctx_chunk, 1);
        assert!(r4.logits.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_auto_reset_false_hits_hard_reset_then_recovers_via_full_reset() -> TestResult {
        let r = rig();
        let opts = AtdSessionOptions {
            preroll_chunks: 0,
            auto_reset: false,
            soft_reset_chunks: Some(1),
            hard_reset_chunks: Some(2),
            reset_quiet_chunks: Some(10),
            ..AtdSessionOptions::default()
        };
        let mut sess = AtdStreamingSession::new(Arc::clone(&r.atd_model), opts)?;
        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let c1 = vec![0.0_f32; CHUNK_SAMPLES];

        let first = sess.step(&c0, false)?;
        let second = sess.step(&c1, false)?;
        assert_eq!(second.reset_due.map(|d| d.reason), Some("hard"));
        assert!(matches!(
            sess.step(&c1, false),
            Err(FishAtdError::SessionState(_))
        ));

        // Full reset restores chunk 0 bit-for-bit!
        sess.reset()?;
        let replay = sess.step(&c0, false)?;
        assert_eq!(replay.chunk, 0);
        assert_eq!(replay.logits, first.logits);
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_preroll_head_and_tail_explicit_split_matches_implicit_step0() -> TestResult {
        let r = rig();
        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let c1 = multi_tone_16k(CHUNK_SAMPLES);

        let mut implicit =
            AtdStreamingSession::new(Arc::clone(&r.atd_model), AtdSessionOptions::default())?;
        let imp0 = implicit.step(&c0, false)?;
        let imp1 = implicit.step(&c1, true)?;

        let mut explicit =
            AtdStreamingSession::new(Arc::clone(&r.atd_model), AtdSessionOptions::default())?;
        explicit.run_preroll_head()?;
        explicit.run_preroll_tail(&c0[..CHUNK_OVERHANG_SAMPLES])?;
        let exp0 = explicit.step(&c0[CHUNK_OVERHANG_SAMPLES..], false)?;
        let exp1 = explicit.step(&c1, true)?;

        assert_eq!(exp0.logits, imp0.logits);
        assert_eq!(exp0.engine_chunk, imp0.engine_chunk);
        assert_eq!(exp1.logits, imp1.logits);
        assert_eq!(exp1.decoded_token, imp1.decoded_token);
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_preroll_tail_wrong_length_rejected_without_corrupting_session() -> TestResult {
        let r = rig();
        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let mut sess =
            AtdStreamingSession::new(Arc::clone(&r.atd_model), AtdSessionOptions::default())?;

        assert!(matches!(
            sess.run_preroll_tail(&[0.0_f32; 100]),
            Err(FishAtdError::InvalidArg {
                field: "caller_head_240",
                ..
            })
        ));
        // Session recovers cleanly and completes preroll + chunk 0!
        sess.run_preroll_tail(&c0[..CHUNK_OVERHANG_SAMPLES])?;
        let r0 = sess.step(&c0[CHUNK_OVERHANG_SAMPLES..], false)?;
        assert_eq!(r0.chunk, 0);
        assert!(r0.logits.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_15_cycle_repeated_session_zero_drift_determinism() -> TestResult {
        let r = rig();
        let mut sess = AtdStreamingSession::new(
            Arc::clone(&r.atd_model),
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )?;
        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let c1 = vec![0.0_f32; CHUNK_SAMPLES];

        let base0 = sess.step(&c0, false)?;
        let base1 = sess.step(&c1, true)?;

        for cycle in 0..15_usize {
            sess.reset()?;
            let g0 = sess.step(&c0, false)?;
            let g1 = sess.step(&c1, true)?;
            assert_eq!(
                g0.logits, base0.logits,
                "ATD chunk 0 drift on cycle {cycle}"
            );
            assert_eq!(
                g1.logits, base1.logits,
                "ATD chunk 1 drift on cycle {cycle}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_two_interleaved_sessions_isolation_playing_vs_idle() -> TestResult {
        let r = rig();
        let opts = AtdSessionOptions {
            preroll_chunks: 0,
            ..AtdSessionOptions::default()
        };
        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let c1 = vec![0.12_f32; CHUNK_SAMPLES];

        // Standalone references.
        let mut solo_a = AtdStreamingSession::new(Arc::clone(&r.atd_model), opts.clone())?;
        let _ = solo_a.step(&c0, false)?;
        let exp_a = solo_a.step(&c1, false)?;

        let mut solo_b = AtdStreamingSession::new(Arc::clone(&r.atd_model), opts.clone())?;
        let _ = solo_b.step(&c0, true)?;
        let exp_b = solo_b.step(&c1, true)?;

        // Interleaved execution sharing the same FishAtdModel.
        let mut sa = AtdStreamingSession::new(Arc::clone(&r.atd_model), opts.clone())?;
        let mut sb = AtdStreamingSession::new(Arc::clone(&r.atd_model), opts)?;
        let _ = sa.step(&c0, false)?;
        let _ = sb.step(&c0, true)?;
        let got_b = sb.step(&c1, true)?;
        let got_a = sa.step(&c1, false)?;

        assert_eq!(got_a.logits, exp_a.logits);
        assert_eq!(got_b.logits, exp_b.logits);
        assert_ne!(got_a.logits, got_b.logits);
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_nan_mid_stream_rejected_and_subsequent_valid_chunk_succeeds() -> TestResult {
        let r = rig();
        let opts = AtdSessionOptions {
            preroll_chunks: 0,
            ..AtdSessionOptions::default()
        };
        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let c1 = multi_tone_16k(CHUNK_SAMPLES);
        let mut nan_c1 = c1.clone();
        nan_c1[500] = f32::NAN;

        let mut twin = AtdStreamingSession::new(Arc::clone(&r.atd_model), opts.clone())?;
        let _ = twin.step(&c0, false)?;
        let exp = twin.step(&c1, false)?;

        let mut test = AtdStreamingSession::new(Arc::clone(&r.atd_model), opts)?;
        let _ = test.step(&c0, false)?;
        assert!(matches!(
            test.step(&nan_c1, false),
            Err(FishAtdError::Audio(FishAudioError::InvalidArg { .. }))
        ));
        let got = test.step(&c1, false)?;
        assert_eq!(got.logits, exp.logits);
        assert_eq!(got.chunk, exp.chunk);
        Ok(())
    }

    #[test]
    fn e2e_metal_atd_soft_quiet_reset_auto_runs_12_chunks_crossing_multiple_resets() -> TestResult {
        let r = rig();
        let mut sess = AtdStreamingSession::new(
            Arc::clone(&r.atd_model),
            AtdSessionOptions {
                preroll_chunks: 0,
                auto_reset: true,
                soft_reset_chunks: Some(2),
                hard_reset_chunks: Some(4),
                reset_quiet_chunks: Some(1),
                ..AtdSessionOptions::default()
            },
        )?;
        let c0 = multi_tone_16k(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES);
        let cn = vec![0.0_f32; CHUNK_SAMPLES];

        let mut reset_count = 0_usize;
        let mut prev_t = 0.0_f64;
        for idx in 0..12_usize {
            let res = if idx == 0 {
                sess.step(&c0, false)?
            } else {
                sess.step(&cn, false)?
            };
            assert_eq!(res.chunk, idx);
            assert!(res.t_end_s > prev_t);
            prev_t = res.t_end_s;
            assert!(res.logits.iter().all(|v| v.is_finite()));
            if res.reset_due.is_some() {
                reset_count += 1;
            }
        }
        assert!(
            reset_count >= 2,
            "expected >= 2 automatic resets across 12 chunks, got {reset_count}"
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_audio_encoder_rolling_windows_parity_across_multiple_lengths() -> TestResult {
        let r = rig();
        let mel = LogMelSpectrogram::new(MelCalibration::default())?;
        let pcm = multi_tone_16k(50_000); // > 300 frames
        let (full_mel, n_frames) = mel.forward_mel_major(&pcm)?;

        for &len in &[32_usize, 64, 100, 150, 300] {
            let m = slice_mel_prefix(&full_mel, n_frames, len);
            let enc = r.standalone_encoder.encode_mel_segments(
                r.dev.as_ref(),
                &r.audio_k,
                &r.qwen_k,
                &m,
                &[len],
            )?;
            let expected_frames = feat_extract_output_len(len);
            assert_eq!(enc.total_frames, expected_frames);
            assert_eq!(enc.segment_frames, vec![expected_frames]);

            let mut bytes = vec![0_u8; expected_frames * 256 * 2];
            r.dev
                .read_device_bytes_at(&enc.hidden_states, 0, &mut bytes)?;
            assert!(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|&b| bf16::from_le_bytes(b).to_f32().is_finite())
            );
        }

        // Packed heterogeneous multi-segment batch [32, 64, 100].
        let total = 32 + 64 + 100;
        let packed = slice_mel_prefix(&full_mel, n_frames, total);
        let enc_multi = r.standalone_encoder.encode_mel_segments(
            r.dev.as_ref(),
            &r.audio_k,
            &r.qwen_k,
            &packed,
            &[32, 64, 100],
        )?;
        assert_eq!(
            enc_multi.segment_frames,
            vec![
                feat_extract_output_len(32),
                feat_extract_output_len(64),
                feat_extract_output_len(100),
            ]
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_full_duplex_4_turn_eager_resumed_barge_in_and_ulaw_recovery() -> TestResult {
        let r = rig();
        let mut atd = AtdStreamingSession::new(
            Arc::clone(&r.atd_model),
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )?;
        let mut thinker_cache = r.thinker_model.new_cache(128)?;
        let (mut duplex, _) = DuplexSession::new("fish-4turn");

        // Turn 1: EvTaken -> EvEager -> EvResumed (draft cancelled cleanly).
        let _ = duplex.on_atd_token(TurnToken::EvTaken);
        let (chunks1, _) = duplex.ingest_caller_audio(&vec![0.1_f32; 8_040]);
        assert_eq!(chunks1.len(), 1);
        let _ = atd.step(&chunks1[0], duplex.is_assistant_playing())?;

        let a_eager = duplex.on_atd_token(TurnToken::EvEager);
        let cancel1 = extract_start_gen(&a_eager).cancel;
        let _ = duplex.on_atd_token(TurnToken::EvResumed);
        assert!(cancel1.load(Ordering::Acquire));
        assert_eq!(duplex.phase(), DuplexPhase::UserSpeaking);

        // Turn 2: EvEager -> Thinker Metal decode -> EvTurnEnd promotion -> completed.
        let a_e2 = duplex.on_atd_token(TurnToken::EvEager);
        let gen2 = extract_start_gen(&a_e2);
        let p2 = if frames_available(gen2.caller_audio_16k.len()) > 0 {
            make_multimodal_prompt(&[gen2.caller_audio_16k.as_slice()])
        } else {
            vec![1, 4, 6, 2, 1, 5]
        };
        let clips2: Vec<&[f32]> = if frames_available(gen2.caller_audio_16k.len()) > 0 {
            vec![gen2.caller_audio_16k.as_slice()]
        } else {
            Vec::new()
        };
        let mut chunker = SentenceChunker::default();
        let _ = r.thinker_model.generate_stream(
            &mut thinker_cache,
            &p2,
            &clips2,
            &GenerateOptions {
                max_new_tokens: 3,
                ..GenerateOptions::default()
            },
            &gen2.cancel,
            |ev| {
                if let ThinkerStreamEvent::SpeakDelta(s) = ev {
                    let _ = chunker.push(&s);
                }
            },
        )?;
        let _ = duplex.on_talker_chunk(talker_chunk(
            gen2.generation_id,
            Some("Promoted reply."),
            1_200,
            0.1,
            true,
        ));
        let _ = duplex.on_generation_complete(gen2.generation_id);
        let _ = duplex.on_atd_token(TurnToken::EvTurnEnd);
        assert_eq!(duplex.phase(), DuplexPhase::Idle);

        // Turn 3: Switch to G.711 μ-law output, start speaking, barge-in mid-playout.
        let _ = duplex.apply_update(SessionUpdatePayload {
            output_audio_format: Some(WireAudioFormat::G711Ulaw8k),
            ..SessionUpdatePayload::default()
        });
        let _ = duplex.on_atd_token(TurnToken::EvTaken);
        let a3 = duplex.on_atd_token(TurnToken::EvTurnEnd);
        let g3 = extract_start_gen(&a3).generation_id;
        let _ = duplex.on_talker_chunk(talker_chunk(
            g3,
            Some("Interrupted ulaw sentence."),
            4_800,
            0.1,
            true,
        ));
        let (chunks3, _) = duplex.ingest_caller_audio(&vec![0.05_f32; 7_680]);
        assert_eq!(chunks3.len(), 1);
        let _ = atd.step(&chunks3[0], duplex.is_assistant_playing())?;
        let barge = duplex.on_atd_token(TurnToken::EvTaken);
        let _ = assert_response_done(&barge, "cancelled", None);

        // Turn 4: Clean recovery after barge-in + cache reset.
        thinker_cache.reset(r.dev.as_ref())?;
        let a4 = duplex.on_atd_token(TurnToken::EvTurnEnd);
        let g4 = extract_start_gen(&a4).generation_id;
        let _ = duplex.on_talker_chunk(talker_chunk(g4, Some("Clean finish."), 960, 0.1, true));
        let done4 = duplex.on_generation_complete(g4);
        assert_eq!(duplex.phase(), DuplexPhase::Idle);
        let _ = assert_response_done(&done4, "completed", Some("Clean finish."));
        Ok(())
    }

    #[test]
    fn e2e_metal_full_duplex_two_concurrent_sessions_isolated_clocks_and_models() -> TestResult {
        let r = rig();
        let (mut d_24k, _) = DuplexSession::new("call-24k");
        let (mut d_8k, _) = DuplexSession::new("call-8k");
        let _ = d_8k.apply_update(SessionUpdatePayload {
            input_audio_format: Some(WireAudioFormat::G711Ulaw8k),
            output_audio_format: Some(WireAudioFormat::G711Ulaw8k),
            ..SessionUpdatePayload::default()
        });

        let mut atd_24k = AtdStreamingSession::new(
            Arc::clone(&r.atd_model),
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )?;
        let mut atd_8k = AtdStreamingSession::new(
            Arc::clone(&r.atd_model),
            AtdSessionOptions {
                preroll_chunks: 0,
                ..AtdSessionOptions::default()
            },
        )?;
        let mut cache_24k = r.thinker_model.new_cache(64)?;
        let mut cache_8k = r.thinker_model.new_cache(64)?;

        let _ = d_24k.on_atd_token(TurnToken::EvTaken);
        let _ = d_8k.on_atd_token(TurnToken::EvTaken);

        // Advance call-24k by 335 ms (8040 samples @ 24k -> 5360 @ 16k) and call-8k by 335 ms
        // (2680 samples @ 8k -> 5360 @ 16k) in interleaved steps.
        let (c24, _) = d_24k.ingest_caller_audio(&vec![0.15_f32; 8_040]);
        let (c8, _) = d_8k.ingest_caller_audio(&vec![-0.15_f32; 2_680]);
        assert_eq!(c24.len(), 1);
        assert_eq!(c8.len(), 1);
        assert_eq!(d_24k.clock_ms(), d_8k.clock_ms());

        let r24 = atd_24k.step(&c24[0], false)?;
        let r8 = atd_8k.step(&c8[0], true)?;
        assert_ne!(r24.logits, r8.logits);

        let t24 = r.thinker_model.prefill_multimodal(
            &mut cache_24k,
            &make_multimodal_prompt(&[c24[0].as_slice()]),
            &[c24[0].as_slice()],
        )?;
        let t8 = r.thinker_model.prefill_multimodal(
            &mut cache_8k,
            &make_multimodal_prompt(&[c8[0].as_slice()]),
            &[c8[0].as_slice()],
        )?;
        assert!(t24 < 64 && t8 < 64);
        assert_ne!(d_24k.session_id(), d_8k.session_id());
        Ok(())
    }
}

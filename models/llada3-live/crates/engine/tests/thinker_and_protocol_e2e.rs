//! Phase 2 E2E tests for `tensa-llada3-live` (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`):
//! - Duplex protocol state machine, cross-chunk `<delegation>` parsing, and `SpeechPolicy`.
//! - Whisper 128-bin Log-Mel + AuT Left-8 streaming encoder on GPU.
//! - Hybrid KDA+MLA+MoE Thinker (BF16 & MixedQ4Q8): exact greedy parity between `DecodeMode::Ar`
//!   and `DecodeMode::SelfSpec` (BiKDA preview + causal verify + atomic GPU snapshot commit).
//! - Lifecycle safety: path traversal rejection, context capacity enforcement, and poison guard.
#![forbid(unsafe_code)]
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{path::Path, sync::Arc};

use tensa_llada3_live::{
    AuTLeft8State, AudioEncoder, AudioEncoderWeights, DUPLEX_CHUNK_SAMPLES, DecodeMode,
    DuplexProtocol, DuplexState, Llada3Backend, Llada3Error, Llada3ThinkerRootConfig, SpeechPolicy,
    ThinkerEngine, ThinkerWeights, WeightPrecision, safe_join_relative,
};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type TestBackend = tensa_metal::MetalContext;

fn make_backend() -> Arc<TestBackend> {
    #[cfg(feature = "cuda")]
    {
        Arc::new(TestBackend::with_ordinal(0).expect("cuda"))
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        Arc::new(TestBackend::new().expect("metal"))
    }
}

#[test]
fn duplex_protocol_delegation_streaming_and_speech_policy() {
    let root = Llada3ThinkerRootConfig::synthetic_tiny();
    let ids = root.duplex.protocol.ids;
    let mut proto = DuplexProtocol::new(&root.duplex.protocol, root.audio_token_id);
    let mut policy = SpeechPolicy::new(ids, 1.25, 16).unwrap();

    // Chunk 1: spoken text + partial "<dele" tag prefix
    let c1 = proto
        .parse_tokens(&[202, 10, 11, 198], |_| "好的我帮你查<dele".to_owned())
        .unwrap();
    assert_eq!(c1.state, DuplexState::Response);
    assert_eq!(c1.spoken_text, "好的我帮你查");
    assert!(c1.delegations.is_empty());
    assert!(c1.protocol_errors.is_empty());
    policy.observe_chunk(&c1);

    // Repetition penalty affects token 10 but not control token 202
    let mut logits = vec![2.0_f32; 256];
    logits[11] = -2.0;
    policy.apply_to_logits(&mut logits);
    assert!((logits[10] - 1.6).abs() < 1e-5);
    assert!((logits[11] - (-2.5)).abs() < 1e-5);
    assert!((logits[202] - 2.0).abs() < 1e-5);

    // Chunk 2: finishes "<delegation>weather Hangzhou</delegation>"
    let c2 = proto
        .parse_tokens(&[202, 12, 205, 198], |_| {
            "gation>weather Hangzhou</delegation>".to_owned()
        })
        .unwrap();
    assert!(c2.turn_eos);
    assert_eq!(c2.delegations, vec!["weather Hangzhou".to_owned()]);
    policy.observe_chunk(&c2);

    // Barge-in <listen> resets state cleanly
    let c3 = proto.parse_tokens(&[204, 198], |_| String::new()).unwrap();
    assert_eq!(c3.state, DuplexState::Listen);
    assert!(c3.protocol_errors.is_empty());

    // Path traversal defense
    assert!(safe_join_relative(Path::new("/tmp/model"), "thinker/").is_ok());
    assert!(safe_join_relative(Path::new("/tmp/model"), "../etc/passwd").is_err());
    assert!(safe_join_relative(Path::new("/tmp/model"), "/etc/passwd").is_err());
}

#[test]
fn aut_left8_audio_encoder_streams_10_chunks_and_rejects_bad_input() {
    let dev = make_backend();
    let ops = Arc::new(dev.load_llada3_ops().expect("ops"));
    let cfg = Llada3ThinkerRootConfig::synthetic_tiny()
        .thinker_config
        .audio_config;
    let weights =
        AudioEncoderWeights::synthetic(dev.as_ref(), cfg.clone(), WeightPrecision::MixedQ4Q8, 42)
            .expect("audio weights");
    let mut enc = AudioEncoder::new(Arc::clone(&dev), ops, weights, 8).expect("AudioEncoder");
    let mut state = AuTLeft8State::new(8);

    // Reject wrong length and NaN
    assert!(enc.encode_chunk_400ms(&[0.0; 100], &mut state).is_err());
    let mut bad = vec![0.0_f32; DUPLEX_CHUNK_SAMPLES];
    bad[10] = f32::NAN;
    assert!(enc.encode_chunk_400ms(&bad, &mut state).is_err());

    // Stream 10 consecutive 400ms chunks (exercises Left-8 ring buffer wrap-around)
    for chunk_idx in 0..10 {
        let pcm: Vec<f32> = (0..DUPLEX_CHUNK_SAMPLES)
            .map(|i| ((i as f32 + chunk_idx as f32 * 13.0) * 0.05).sin() * 0.25)
            .collect();
        let embeds = enc.encode_chunk_400ms(&pcm, &mut state).expect("encode");
        assert_eq!(embeds.len(), 5 * cfg.adapter_output_dim * 2);
        // Verify all BF16 outputs are finite
        for b in embeds.as_chunks::<2>().0 {
            let v = half::bf16::from_le_bytes(*b).to_f32();
            assert!(
                v.is_finite(),
                "non-finite audio embedding at chunk {chunk_idx}"
            );
        }
    }
    assert_eq!(state.seen_chunks(), 10);
}

#[test]
fn thinker_ar_and_bikda_self_spec_produce_identical_greedy_tokens() {
    let dev = make_backend();
    let ops = Arc::new(dev.load_llada3_ops().expect("ops"));
    let cfg = Llada3ThinkerRootConfig::synthetic_tiny()
        .thinker_config
        .text_config;

    for precision in [WeightPrecision::Bf16, WeightPrecision::MixedQ4Q8] {
        let weights = ThinkerWeights::synthetic(dev.as_ref(), cfg.clone(), precision, 777)
            .expect("thinker weights");
        let mut engine =
            ThinkerEngine::new(Arc::clone(&dev), Arc::clone(&ops), weights, 32).expect("engine");

        let prompt_ids = [1u32, 7, 15, 23, 42];
        let prompt_embeds = engine.embed_tokens(&prompt_ids).expect("embed");

        let mut cache_ar = engine.new_cache(64).expect("cache_ar");
        let res_ar = engine
            .generate_from_embeds(
                &mut cache_ar,
                &prompt_embeds,
                prompt_ids.len(),
                7,
                &[198],
                DecodeMode::Ar,
            )
            .expect("AR generate");

        let mut cache_spec = engine.new_cache(64).expect("cache_spec");
        let res_spec = engine
            .generate_from_embeds(
                &mut cache_spec,
                &prompt_embeds,
                prompt_ids.len(),
                7,
                &[198],
                DecodeMode::SelfSpec,
            )
            .expect("SelfSpec generate");

        assert_eq!(
            res_ar.tokens, res_spec.tokens,
            "AR vs BiKDA SelfSpec greedy mismatch under {precision:?}"
        );
        assert_eq!(cache_ar.len(), cache_spec.len());
        assert_eq!(cache_ar.len(), prompt_ids.len() + res_ar.tokens.len());

        // Turn 2 multi-turn continuity check (verifies P0-4 start_len prefix accounting!)
        let turn2_ids = [11u32, 22, 33, 44];
        let turn2_embeds = engine.embed_tokens(&turn2_ids).expect("turn2 embeds");
        let res_ar2 = engine
            .generate_from_embeds(
                &mut cache_ar,
                &turn2_embeds,
                turn2_ids.len(),
                7,
                &[198],
                DecodeMode::Ar,
            )
            .expect("AR turn 2");
        let res_spec2 = engine
            .generate_from_embeds(
                &mut cache_spec,
                &turn2_embeds,
                turn2_ids.len(),
                7,
                &[198],
                DecodeMode::SelfSpec,
            )
            .expect("SelfSpec turn 2");
        assert_eq!(
            res_ar2.tokens, res_spec2.tokens,
            "AR vs BiKDA SelfSpec greedy mismatch on turn 2 under {precision:?}"
        );
        assert_eq!(cache_ar.len(), cache_spec.len());

        // Verify ContextExhausted & Poisoned lifecycle invariants
        let mut tiny_cache = engine.new_cache(4).expect("tiny cache");
        let err = engine
            .prefill_embeds(&mut tiny_cache, &prompt_embeds, prompt_ids.len())
            .unwrap_err();
        assert!(matches!(err, Llada3Error::ContextExhausted { .. }));
        tiny_cache.poison();
        let p_err = engine.decode_ar_step(&mut tiny_cache, 1).unwrap_err();
        assert!(matches!(p_err, Llada3Error::Poisoned(_)));
    }
}

#[test]
fn aut_oihw_to_ohwi_conv2d_transpose_matches_reference() {
    use tensa_llada3_live::audio_enc::transpose_oihw_to_ohwi_bf16;

    let (c_out, c_in, kh, kw) = (4usize, 3usize, 3usize, 3usize);
    let mut oihw = Vec::with_capacity(c_out * c_in * kh * kw * 2);
    for co in 0..c_out {
        for ci in 0..c_in {
            for r in 0..kh {
                for c in 0..kw {
                    let v = (co * 32 + ci * 9 + r * 3 + c) as f32;
                    oihw.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                }
            }
        }
    }
    let ohwi = transpose_oihw_to_ohwi_bf16(&oihw, c_out, c_in, kh, kw);
    for co in 0..c_out {
        for r in 0..kh {
            for c in 0..kw {
                for ci in 0..c_in {
                    let dst = (((co * kh + r) * kw + c) * c_in + ci) * 2;
                    let got = half::bf16::from_le_bytes([ohwi[dst], ohwi[dst + 1]]).to_f32();
                    let expected = (co * 32 + ci * 9 + r * 3 + c) as f32;
                    assert_eq!(got, expected);
                }
            }
        }
    }
}

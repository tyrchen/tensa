//! Phase 3 end-to-end GPU tests for `ThinkerToTalkerRouter`, `TalkerEngine` (28L Backbone +
//! 19L Temporal MTP + FeedbackRouter + Scheme-2 FP32 RoPE Delta KV Reindex), and `Code2WavDecoder`
//! (streaming 1-frame vs batch exact parity `< 1e-4`) (`clade:RFC-175`, `clade:PLAN-147`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::sync::Arc;

use half::bf16;
use tensa_llada3_live::{
    Code2WavDecoder, Code2WavWeights, Llada3Backend, Llada3TalkerRootConfig, TalkerEngine,
    TalkerFrameResult, TalkerSamplingConfig, TalkerWeights, ThinkerToTalkerRouter, WeightPrecision,
    make_talker_rng,
};

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn make_backend() -> Arc<tensa_metal::MetalContext> {
    Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"))
}

#[cfg(all(feature = "cuda", not(any(target_os = "macos", target_os = "ios"))))]
fn make_backend() -> Arc<tensa_cuda::CudaContext> {
    tensa_cuda::CudaContext::new(0).expect("CudaContext")
}

#[test]
fn router_prosody_normalization_trailing_space_carry_and_token_mapping() {
    let mut router = ThinkerToTalkerRouter::synthetic(256, 128);
    assert_eq!(router.map_token_id(5), Some(5));
    assert_eq!(router.map_token_id(133), Some(5));

    // Prosody markers #3/#4 and trailing-space carry across streaming deltas
    assert_eq!(router.push_text_delta("hello "), "hello");
    assert_eq!(router.push_text_delta("world#3 "), " world，");
    assert_eq!(router.push_text_delta("ok#4 "), " ok。");
    assert_eq!(router.flush(), " ");

    // pad_after = 4 inserts tts_pad_token_id after the 4th emitted token
    let mapped = router.map_token_ids_with_pad(&[1, 2, 3, 4, 5], 999);
    assert_eq!(mapped, vec![1, 2, 3, 4, 999, 5]);
}

#[test]
fn talker_mtp_streaming_and_rope_delta_kv_reindex_parity() {
    let dev = make_backend();
    let ops = Arc::new(dev.load_llada3_ops().expect("ops"));
    let cfg = Llada3TalkerRootConfig::synthetic_tiny();

    for precision in [WeightPrecision::Bf16, WeightPrecision::MixedQ4Q8] {
        let weights = TalkerWeights::synthetic(dev.as_ref(), cfg.clone(), precision, 42)
            .expect("talker weights");
        let mut engine =
            TalkerEngine::new(Arc::clone(&dev), Arc::clone(&ops), weights, 32).expect("engine");
        let mut cache = engine.create_cache(64).expect("cache");

        // Prefill 4-token header
        engine
            .prefill_prefix(&[1, 2, 3, 4], &mut cache)
            .expect("prefill");
        assert_eq!(cache.kv_len(), 4);
        assert_eq!(cache.mtp_kv_len(), 4);

        // Decode 14 frames greedily (zero-sync single-CommandList MTP path)
        let greedy = TalkerSamplingConfig::greedy();
        let mut rng = make_talker_rng(7);
        for step in 0..14u32 {
            let res = engine
                .decode_frame(10 + step, false, false, &greedy, &mut rng, &mut cache)
                .expect("decode_frame");
            match res {
                TalkerFrameResult::Codes(codes) => {
                    assert_eq!(codes.len(), cfg.mtp_config.num_codebooks);
                    for &c in &codes {
                        assert!((c as usize) < cfg.mtp_config.vocab_size);
                    }
                }
                other => panic!("unexpected EOS {other:?} when allow_eos=false"),
            }
        }
        assert_eq!(cache.kv_len(), 18);
        assert_eq!(cache.mtp_kv_len(), 18);

        // Also exercise stochastic sampling path for 2 frames
        let mut sampled = TalkerSamplingConfig::default();
        sampled.temperature = 0.7;
        sampled.top_k = 16;
        sampled.top_p = 0.9;
        sampled.mtp_top_k = 16;
        sampled.repetition_penalty = 1.05;
        sampled.sliding_seen = 8;
        sampled.seed = 99;
        for step in 0..2u32 {
            let res = engine
                .decode_frame(30 + step, false, false, &sampled, &mut rng, &mut cache)
                .expect("sampled frame");
            assert!(matches!(res, TalkerFrameResult::Codes(_)));
        }
        assert_eq!(cache.kv_len(), 20);

        // Snapshot pre-reindex Backbone & MTP K cache at layer 0 to verify exact FP32 RoPE delta
        let anchor_end = 6usize;
        cache.set_anchor_end(anchor_end);
        let pre_bb_k = cache
            .read_backbone_k_bf16(dev.as_ref(), 0)
            .expect("read bb k");
        let pre_mtp_k = cache.read_mtp_k_bf16(dev.as_ref(), 0).expect("read mtp k");

        let keep_recent = 6usize;
        let mtp_keep_recent = 4usize;
        let evicted = cache
            .apply_kv_reindex(
                dev.as_ref(),
                ops.as_ref(),
                anchor_end,
                keep_recent,
                mtp_keep_recent,
            )
            .expect("kv reindex");
        assert!(evicted);
        assert_eq!(cache.evictions(), 1);
        assert_eq!(cache.kv_len(), anchor_end + keep_recent);
        assert_eq!(cache.mtp_kv_len(), 4 + mtp_keep_recent);

        // Verify Backbone K rotation matches CPU FP32 reference (`delta = -(14 - 6) = -8`)
        let post_bb_k = cache
            .read_backbone_k_bf16(dev.as_ref(), 0)
            .expect("post bb k");
        let tc = &cfg.talker_config;
        let bb_row = tc.num_key_value_heads * tc.head_dim;
        let mut max_bb_err = 0.0_f32;
        for r in 0..keep_recent {
            let src_row = 14 + r;
            let dst_row = anchor_end + r;
            let expected = rotate_row_cpu(
                &pre_bb_k[src_row * bb_row * 2..(src_row + 1) * bb_row * 2],
                tc.num_key_value_heads,
                tc.head_dim,
                -8,
                false,
                tc.rope_theta,
            );
            let actual =
                bf16_bytes_to_f32(&post_bb_k[dst_row * bb_row * 2..(dst_row + 1) * bb_row * 2]);
            for (a, e) in actual.iter().zip(expected.iter()) {
                max_bb_err = max_bb_err.max((a - e).abs());
            }
        }
        assert!(
            max_bb_err < 2e-2,
            "Backbone KV Reindex RoPE error too high ({precision:?}): {max_bb_err}"
        );

        // Verify MTP K interleaved rotation matches CPU FP32 reference (`delta = -(16 - 4) = -12`)
        let post_mtp_k = cache.read_mtp_k_bf16(dev.as_ref(), 0).expect("post mtp k");
        let mc = &cfg.mtp_config;
        let mtp_row = mc.num_kv_heads * mc.head_dim;
        let mut max_mtp_err = 0.0_f32;
        for r in 0..mtp_keep_recent {
            let src_row = 16 + r;
            let dst_row = 4 + r;
            let expected = rotate_row_cpu(
                &pre_mtp_k[src_row * mtp_row * 2..(src_row + 1) * mtp_row * 2],
                mc.num_kv_heads,
                mc.head_dim,
                -12,
                true,
                mc.rope_theta,
            );
            let actual =
                bf16_bytes_to_f32(&post_mtp_k[dst_row * mtp_row * 2..(dst_row + 1) * mtp_row * 2]);
            for (a, e) in actual.iter().zip(expected.iter()) {
                max_mtp_err = max_mtp_err.max((a - e).abs());
            }
        }
        assert!(
            max_mtp_err < 2e-2,
            "MTP KV Reindex interleaved RoPE error too high ({precision:?}): {max_mtp_err}"
        );

        // Decode one more frame after KV Reindex to confirm cache continuity
        let post = engine
            .decode_frame(50, false, false, &greedy, &mut rng, &mut cache)
            .expect("post-reindex frame");
        assert!(matches!(post, TalkerFrameResult::Codes(_)));
    }
}

#[test]
fn code2wav_streaming_1_frame_matches_batch_6_frames_within_1e4() {
    let dev = make_backend();
    let ops = Arc::new(dev.load_llada3_ops().expect("ops"));
    let cfg = Llada3TalkerRootConfig::synthetic_tiny().decoder_config;

    let weights = Code2WavWeights::synthetic(dev.as_ref(), cfg.clone(), 2026).expect("c2w weights");
    let mut decoder = Code2WavDecoder::new(dev, ops, weights, 8).expect("c2w decoder");

    let num_frames = 6usize;
    let nq = cfg.num_quantizers;
    let codes: Vec<u32> = (0..num_frames * nq)
        .map(|i| ((i * 17 + 3) % cfg.codebook_size) as u32)
        .collect();

    // 1. One-shot batch decode (`T = 6`)
    let mut batch_state = decoder.create_state().expect("batch state");
    let wav_batch = decoder
        .decode_step(&codes, num_frames, &mut batch_state)
        .expect("batch decode");
    assert_eq!(wav_batch.len(), num_frames * cfg.total_upsample());
    assert!(
        wav_batch
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );

    // 2. Causal frame-by-frame streaming decode (`6 x T = 1`)
    let mut stream_state = decoder.create_state().expect("stream state");
    let mut wav_stream = Vec::with_capacity(wav_batch.len());
    for f in 0..num_frames {
        let frame_codes = &codes[f * nq..(f + 1) * nq];
        let pcm = decoder
            .decode_step(frame_codes, 1, &mut stream_state)
            .expect("stream decode");
        assert_eq!(pcm.len(), cfg.total_upsample());
        wav_stream.extend_from_slice(&pcm);
    }

    assert_eq!(wav_stream.len(), wav_batch.len());
    let max_abs_diff = wav_stream
        .iter()
        .zip(wav_batch.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_abs_diff < 1e-4,
        "Code2Wav streaming vs batch mismatch: max_abs_diff = {max_abs_diff}"
    );
}

fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b).to_f32())
        .collect()
}

fn rotate_row_cpu(
    raw: &[u8],
    n_kv: usize,
    head_dim: usize,
    delta: i32,
    interleaved: bool,
    theta: f32,
) -> Vec<f32> {
    let vals = bf16_bytes_to_f32(raw);
    let mut out = vec![0.0_f32; vals.len()];
    let half = head_dim / 2;
    for h in 0..n_kv {
        let base = h * head_dim;
        for i in 0..half {
            let freq = theta.powf(-((2 * i) as f32) / (head_dim as f32));
            let ang = (delta as f32) * freq;
            let (s, c) = ang.sin_cos();
            if interleaved {
                let a = vals[base + 2 * i];
                let b = vals[base + 2 * i + 1];
                out[base + 2 * i] = a * c - b * s;
                out[base + 2 * i + 1] = b * c + a * s;
            } else {
                let a = vals[base + i];
                let b = vals[base + half + i];
                out[base + i] = a * c - b * s;
                out[base + half + i] = b * c + a * s;
            }
        }
    }
    out
}

//! Orthogonal Inference P2 E2E tests for `tensa-gemma4-backbone`:
//! 1. Greedy speculative decoding (`verify_speculative_step`) produces bit-for-bit identical token
//!    sequences to 1-token autoregressive `decode_step` on BOTH non-KV-shared (12B/31B layout) and
//!    KV-shared (E2B/E4B layout) models, across full-accept, partial-accept, and zero-accept
//!    rejected drafts with exact O(1) KV rollback and zero ghost state.
//! 2. Stochastic speculative verification with deterministic `SpeculativeRng` seed is bit-exact
//!    reproducible and maintains exact KV length invariants after partial/zero acceptance.
//! 3. Immutable GPU prefix KV snapshot/restore (`snapshot_kv_prefix` + `restore_kv_snapshot`) skips
//!    redundant prefill and produces bit-for-bit identical outputs vs cold prefill while isolating
//!    diverging prompts with zero cross-request leakage.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::unwrap_used
)]

mod common;

use std::sync::Arc;

use common::write_synthetic_gemma4_dir;
#[cfg(feature = "cuda")]
use tensa_cuda::CudaContext as TestBackend;
use tensa_gemma4_backbone::{
    CacheToken, Gemma4Backbone, LoadOptions, SamplingParams, SpeculativeRng,
    SpeculativeSamplingMode,
};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_metal::MetalContext as TestBackend;

fn try_test_ctx() -> Option<Arc<TestBackend>> {
    #[cfg(feature = "cuda")]
    {
        match TestBackend::with_ordinal(0) {
            Ok(c) => Some(Arc::new(c)),
            Err(tensa_core::BackendError::NoDevice) => None,
            Err(err) => panic!("unexpected CUDA init error: {err}"),
        }
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        Some(Arc::new(TestBackend::new().expect("metal context")))
    }
}

fn cache_tokens(ids: &[u32]) -> Vec<CacheToken> {
    ids.iter().copied().map(CacheToken::Text).collect()
}

fn verify_greedy_equivalence_for_layout(num_layers: usize, num_kv_shared: usize) {
    let Some(dev) = try_test_ctx() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let _cfg = write_synthetic_gemma4_dir(tmp.path(), num_layers, num_kv_shared, 16);
    let backbone =
        Gemma4Backbone::load(dev, tmp.path(), LoadOptions::default()).expect("load backbone");

    let prompt = [2u32, 7, 13, 19, 23, 29, 31, 37];
    let p_cache = cache_tokens(&prompt);

    // 1. Reference 1-token autoregressive greedy sequence (10 tokens).
    let mut ref_kv = backbone.allocate_kv_cache(64, 256).expect("ref kv");
    backbone
        .prefill_tokens(&mut ref_kv, &prompt, &[], &p_cache)
        .expect("prefill ref");
    let t0 = backbone
        .sample_from_last_hidden(SamplingParams::greedy())
        .expect("t0");
    let mut ref_seq = vec![t0];
    let mut cur = t0;
    for _ in 0..9 {
        let next = backbone
            .decode_step(&mut ref_kv, cur, SamplingParams::greedy())
            .expect("ref decode");
        ref_seq.push(next);
        cur = next;
    }

    // 2. Speculative verify driving ALL three rollback branches in sequence: (a) partial accept (1
    //    match + 2 wrong drafts -> rollback to +2) (b) zero accept (3 wrong drafts -> rollback to
    //    +1) (c) full accept (3 exact drafts -> bonus token, 0 rollback) (d) trailing 1-token
    //    decode_step verifying zero ghost KV state!
    let mut spec_kv = backbone.allocate_kv_cache(64, 256).expect("spec kv");
    backbone
        .prefill_tokens(&mut spec_kv, &prompt, &[], &p_cache)
        .expect("prefill spec");
    let s0 = backbone
        .sample_from_last_hidden(SamplingParams::greedy())
        .expect("s0");
    assert_eq!(s0, ref_seq[0]);

    let mut rng = SpeculativeRng::new(42);
    let mut spec_seq = vec![s0];
    let wrong = |tok: u32| (tok + 17) % 128;

    // (a) Partial accept: ref_seq[1] matches, ref_seq[2] wrong -> emits [ref_seq[1], ref_seq[2]]
    let out_a = backbone
        .verify_speculative_step(
            &mut spec_kv,
            s0,
            &[ref_seq[1], wrong(ref_seq[2]), wrong(ref_seq[3])],
            SpeculativeSamplingMode::Greedy,
            &mut rng,
        )
        .expect("partial verify");
    assert_eq!(out_a.accepted_drafts, 1);
    assert_eq!(out_a.emitted_tokens, vec![ref_seq[1], ref_seq[2]]);
    assert_eq!(spec_kv.seq_len(), prompt.len() + 2);
    spec_seq.extend_from_slice(&out_a.emitted_tokens);

    // (b) Zero accept: all drafts wrong -> emits [ref_seq[3]], rolls back 3 rejected positions!
    let out_b = backbone
        .verify_speculative_step(
            &mut spec_kv,
            *spec_seq.last().expect("last"),
            &[wrong(ref_seq[3]), wrong(ref_seq[4]), wrong(ref_seq[5])],
            SpeculativeSamplingMode::Greedy,
            &mut rng,
        )
        .expect("zero verify");
    assert_eq!(out_b.accepted_drafts, 0);
    assert_eq!(out_b.emitted_tokens, vec![ref_seq[3]]);
    assert_eq!(spec_kv.seq_len(), prompt.len() + 3);
    spec_seq.extend_from_slice(&out_b.emitted_tokens);

    // (c) Full accept: 3 exact drafts -> emits [ref_seq[4], ref_seq[5], ref_seq[6], ref_seq[7]]
    let out_c = backbone
        .verify_speculative_step(
            &mut spec_kv,
            *spec_seq.last().expect("last"),
            &[ref_seq[4], ref_seq[5], ref_seq[6]],
            SpeculativeSamplingMode::Greedy,
            &mut rng,
        )
        .expect("full verify");
    assert_eq!(out_c.accepted_drafts, 3);
    assert_eq!(
        out_c.emitted_tokens,
        vec![ref_seq[4], ref_seq[5], ref_seq[6], ref_seq[7]]
    );
    assert_eq!(spec_kv.seq_len(), prompt.len() + 7);
    spec_seq.extend_from_slice(&out_c.emitted_tokens);

    // (d) Post-rollback 1-token autoregressive continuation MUST remain bit-exact!
    while spec_seq.len() < ref_seq.len() {
        let next = backbone
            .decode_step(
                &mut spec_kv,
                *spec_seq.last().expect("last"),
                SamplingParams::greedy(),
            )
            .expect("post-rollback decode");
        spec_seq.push(next);
    }

    assert_eq!(
        spec_seq, ref_seq,
        "Gemma 4 greedy speculative sequence diverged (layers={num_layers}, \
         shared={num_kv_shared})"
    );
}

#[test]
fn gemma4_greedy_speculative_bit_exact_non_shared_and_kv_shared() {
    verify_greedy_equivalence_for_layout(2, 0);
    verify_greedy_equivalence_for_layout(4, 2);
}

#[test]
fn gemma4_stochastic_speculative_is_seed_reproducible_and_rolls_back() {
    let Some(dev) = try_test_ctx() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let _cfg = write_synthetic_gemma4_dir(tmp.path(), 4, 2, 16);
    let backbone =
        Gemma4Backbone::load(dev, tmp.path(), LoadOptions::default()).expect("load backbone");

    let prompt = [3u32, 11, 17, 25, 41];
    let p_cache = cache_tokens(&prompt);
    let mode = SpeculativeSamplingMode::Stochastic {
        temperature: 0.85,
        top_p: 0.92,
        top_k: 16,
    };

    let run_once = |seed: u64| -> (Vec<u32>, usize) {
        let mut kv = backbone.allocate_kv_cache(64, 256).expect("kv");
        backbone
            .prefill_tokens(&mut kv, &prompt, &[], &p_cache)
            .expect("prefill");
        let t0 = backbone
            .sample_from_last_hidden(SamplingParams::greedy())
            .expect("t0");
        let mut rng = SpeculativeRng::new(seed);
        let out = backbone
            .verify_speculative_step(&mut kv, t0, &[5, 6, 7], mode, &mut rng)
            .expect("stoch verify");
        (out.emitted_tokens, kv.seq_len())
    };

    let (seq_a, len_a) = run_once(0x570C_2026);
    let (seq_b, len_b) = run_once(0x570C_2026);
    assert_eq!(seq_a, seq_b);
    assert_eq!(len_a, len_b);
    assert_eq!(len_a, prompt.len() + seq_a.len());
}

#[test]
fn gemma4_prefix_kv_snapshot_restore_matches_cold_prefill_and_isolates_suffixes() {
    let Some(dev) = try_test_ctx() else {
        return;
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let _cfg = write_synthetic_gemma4_dir(tmp.path(), 4, 2, 16);
    let backbone =
        Gemma4Backbone::load(dev, tmp.path(), LoadOptions::default()).expect("load backbone");

    let shared_prefix = [2u32, 10, 20, 30, 40, 50, 60, 70, 80, 90];
    let suffix_a = [11u32, 12, 13, 14];
    let suffix_b = [99u32, 88, 77, 66, 55];

    let cold_decode = |suffix: &[u32]| -> Vec<u32> {
        let mut full = shared_prefix.to_vec();
        full.extend_from_slice(suffix);
        let mut kv = backbone.allocate_kv_cache(64, 256).expect("cold kv");
        backbone
            .prefill_tokens(&mut kv, &full, &[], &cache_tokens(&full))
            .expect("cold prefill");
        let mut out = vec![
            backbone
                .sample_from_last_hidden(SamplingParams::greedy())
                .expect("t0"),
        ];
        for _ in 0..6 {
            let next = backbone
                .decode_step(&mut kv, *out.last().expect("l"), SamplingParams::greedy())
                .expect("decode");
            out.push(next);
        }
        out
    };

    let cold_a = cold_decode(&suffix_a);
    let cold_b = cold_decode(&suffix_b);

    // Capture immutable GPU KV snapshot at `shared_prefix`.
    let mut seed_kv = backbone.allocate_kv_cache(64, 256).expect("seed kv");
    backbone
        .prefill_tokens(
            &mut seed_kv,
            &shared_prefix,
            &[],
            &cache_tokens(&shared_prefix),
        )
        .expect("seed prefill");
    let snap = backbone
        .snapshot_kv_prefix(&seed_kv, shared_prefix.len())
        .expect("snapshot");
    assert_eq!(snap.seq_len(), shared_prefix.len());
    assert!(snap.memory_bytes() > 0);
    // Destroy seed_kv to prove snapshot owns independent GPU memory.
    drop(seed_kv);

    let warm_decode = |suffix: &[u32]| -> Vec<u32> {
        let mut kv = backbone.allocate_kv_cache(64, 256).expect("warm kv");
        backbone
            .restore_kv_snapshot(&mut kv, &snap)
            .expect("restore");
        assert_eq!(kv.seq_len(), shared_prefix.len());
        backbone
            .prefill_tokens(&mut kv, suffix, &[], &cache_tokens(suffix))
            .expect("suffix prefill");
        let mut out = vec![
            backbone
                .sample_from_last_hidden(SamplingParams::greedy())
                .expect("t0"),
        ];
        for _ in 0..6 {
            let next = backbone
                .decode_step(&mut kv, *out.last().expect("l"), SamplingParams::greedy())
                .expect("decode");
            out.push(next);
        }
        out
    };

    let warm_a = warm_decode(&suffix_a);
    let warm_b = warm_decode(&suffix_b);
    let warm_a_again = warm_decode(&suffix_a);

    assert_eq!(warm_a, cold_a, "warm prefix restore diverged on suffix A");
    assert_eq!(warm_b, cold_b, "warm prefix restore diverged on suffix B");
    assert_eq!(
        warm_a_again, cold_a,
        "snapshot mutated across diverging suffix B (cross-request leakage!)"
    );
}

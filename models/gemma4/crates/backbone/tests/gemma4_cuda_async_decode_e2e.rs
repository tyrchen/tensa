//! Real-GPU CUDA async solo-decode E2E parity & zero-ghost-state verification for
//! `tensa-gemma4-backbone` (`decode_step_async_from_id` + `finish_decode_async_slot`).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::unwrap_used
)]

mod common;

use std::sync::Arc;

use common::write_tiny_backbone_dir;
use tensa_gemma4_backbone::{CacheToken, Gemma4Backbone, LoadOptions, SamplingParams};

fn try_cuda_ctx() -> Option<Arc<tensa_cuda::CudaContext>> {
    match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Some(Arc::new(c)),
        Err(tensa_core::BackendError::NoDevice) => None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    }
}

#[test]
fn gemma4_cuda_async_decode_from_id_parity_and_cancel_zero_ghost_state() {
    let Some(cuda) = try_cuda_ctx() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let _cfg = write_tiny_backbone_dir(dir.path());
    let backbone =
        Gemma4Backbone::load(cuda, dir.path(), LoadOptions::default()).expect("load backbone");

    let mut kv_sync = backbone.allocate_kv_cache(64, 256).expect("kv_sync");
    let mut kv_async = backbone.allocate_kv_cache(64, 256).expect("kv_async");

    let prompt = [2u32, 5, 9, 13, 17];
    let cache_toks: Vec<CacheToken> = prompt.iter().copied().map(CacheToken::Text).collect();
    backbone
        .prefill_tokens_cancellable(&mut kv_sync, &prompt, &[], &cache_toks, None)
        .expect("prefill sync");
    let mut tok_sync = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample sync");

    backbone
        .prefill_tokens_cancellable(&mut kv_async, &prompt, &[], &cache_toks, None)
        .expect("prefill async");
    let mut tok_async = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample async");
    assert_eq!(tok_async, tok_sync);

    // 10 consecutive decode steps across sliding_window=8 boundary comparing
    // `decode_step_async_from_id` + `finish_decode_async_slot` vs synchronous `decode_step`.
    for step in 0..10usize {
        let next_sync = backbone
            .decode_step(&mut kv_sync, tok_sync, SamplingParams::greedy())
            .expect("decode_step sync");
        let h_sync = backbone.last_hidden_vec().expect("hidden sync");

        let pos = kv_async.seq_len();
        backbone
            .ensure_decode_capacity(&mut kv_async, pos + 1)
            .expect("ensure_decode_capacity");
        let pending = backbone
            .decode_step_async_from_id(&kv_async, pos, tok_async, 0, SamplingParams::greedy())
            .expect("decode_step_async_from_id");
        let next_async = backbone
            .finish_decode_async_slot(pending, 0)
            .expect("finish_decode_async_slot");
        kv_async.commit_single_token(CacheToken::Text(tok_async));
        let h_async = backbone.last_hidden_vec().expect("hidden async");

        assert_eq!(
            next_async, next_sync,
            "step {step}: async decode_step_async_from_id diverged from sync decode_step"
        );
        let max_h_diff = h_sync
            .iter()
            .zip(h_async.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_h_diff <= 1e-3,
            "step {step}: hidden drift {max_h_diff} between async and sync decode"
        );

        tok_sync = next_sync;
        tok_async = next_async;
    }

    // Simulate Gemma4BatchActor mid-stream cancellation during overlapped solo decode:
    // GPU runs speculative step at `pos`, host cancels -> GPU handle is unconditionally drained
    // via `finish_decode_async_slot`, KV slot is NOT committed and is marked dirty (`truncate(0)`).
    let cancel_pos = kv_async.seq_len();
    backbone
        .ensure_decode_capacity(&mut kv_async, cancel_pos + 1)
        .expect("cap before cancel");
    let speculative = backbone
        .decode_step_async_from_id(
            &kv_async,
            cancel_pos,
            tok_async,
            0,
            SamplingParams::greedy(),
        )
        .expect("speculative submit");
    let _discarded = backbone
        .finish_decode_async_slot(speculative, 0)
        .expect("unconditional drain on cancel");
    let _ = kv_async.truncate(0);
    assert_eq!(kv_async.seq_len(), 0);

    // Follow-up request reusing the recycled `kv_async` must match a brand-new `kv_fresh`
    // bit-for-bit across 8 decode steps (zero ghost state in full or sliding-ring KV layers).
    let mut kv_fresh = backbone.allocate_kv_cache(64, 256).expect("kv_fresh");
    let followup = [3u32, 7, 11, 19];
    let followup_cache: Vec<CacheToken> = followup.iter().copied().map(CacheToken::Text).collect();

    backbone
        .prefill_tokens_cancellable(&mut kv_async, &followup, &[], &followup_cache, None)
        .expect("prefill recycled");
    let mut t_rec = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample recycled");

    backbone
        .prefill_tokens_cancellable(&mut kv_fresh, &followup, &[], &followup_cache, None)
        .expect("prefill fresh");
    let mut t_fresh = backbone
        .sample_from_last_hidden_into_slot(0, SamplingParams::greedy())
        .expect("sample fresh");
    assert_eq!(t_rec, t_fresh, "follow-up prefill token ghost state");

    for step in 0..8usize {
        let p = kv_async.seq_len();
        backbone
            .ensure_decode_capacity(&mut kv_async, p + 1)
            .expect("cap rec");
        let pend = backbone
            .decode_step_async_from_id(&kv_async, p, t_rec, 0, SamplingParams::greedy())
            .expect("rec async");
        let next_rec = backbone
            .finish_decode_async_slot(pend, 0)
            .expect("finish rec");
        kv_async.commit_single_token(CacheToken::Text(t_rec));

        let next_fresh = backbone
            .decode_step(&mut kv_fresh, t_fresh, SamplingParams::greedy())
            .expect("fresh sync");
        assert_eq!(
            next_rec, next_fresh,
            "follow-up step {step}: ghost state leaked after mid-stream cancel"
        );
        t_rec = next_rec;
        t_fresh = next_fresh;
    }
}

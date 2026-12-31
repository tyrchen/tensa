//! Real-GPU CUDA Graph E2E parity & `KvCache::id` invalidation verification for
//! `tensa-unlimited-svg` (`DeepseekDecoder::submit_decode_step_async` `run_or_capture_async`).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use tensa_unlimited_svg::{
    engine::llm::{BOS_TOKEN_ID, DecodeScratch, DeepseekDecoder, KvCache, make_rng},
    metal_runtime::MetalContext,
};

fn try_cuda_ctx() -> Option<Arc<MetalContext>> {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Arc::new(c),
        Err(tensa_core::BackendError::NoDevice) => return None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    };
    Some(Arc::new(
        MetalContext::from_shared(cuda).expect("unlimited-svg MetalContext::from_shared"),
    ))
}

#[test]
fn unlimited_svg_cuda_graph_async_decode_parity_and_kv_id_invalidation() {
    let Some(ctx) = try_cuda_ctx() else {
        return;
    };
    let llm = DeepseekDecoder::new_synthetic_for_test(&ctx).expect("synthetic decoder");

    let mut kv_eager = KvCache::alloc(&ctx, 64).expect("kv_eager");
    let mut scratch_eager = DecodeScratch::alloc(&ctx).expect("scratch_eager");
    scratch_eager.set_decode_graph_enabled(false);

    let mut kv_graphed = KvCache::alloc(&ctx, 64).expect("kv_graphed");
    let mut scratch_graphed = DecodeScratch::alloc(&ctx).expect("scratch_graphed");

    let mut rng_e = make_rng(Some(42));
    let mut rng_g = make_rng(Some(42));

    let mut tok_e = BOS_TOKEN_ID;
    let mut tok_g = BOS_TOKEN_ID;
    for step in 0..8usize {
        let pe = llm
            .submit_decode_step_async(
                &ctx,
                tok_e,
                &kv_eager,
                &mut scratch_eager,
                0.0,
                1.0,
                &mut rng_e,
            )
            .expect("submit eager");
        tok_e = llm
            .finish_decode_step(pe, &mut kv_eager, &scratch_eager)
            .expect("finish eager");

        let pg = llm
            .submit_decode_step_async(
                &ctx,
                tok_g,
                &kv_graphed,
                &mut scratch_graphed,
                0.0,
                1.0,
                &mut rng_g,
            )
            .expect("submit graphed");
        tok_g = llm
            .finish_decode_step(pg, &mut kv_graphed, &scratch_graphed)
            .expect("finish graphed");

        assert_eq!(
            tok_g, tok_e,
            "step {step}: graphed async decode token diverged from eager"
        );
    }

    let logits_e = llm
        .read_last_logits_f32(&ctx, &scratch_eager)
        .expect("logits eager");
    let logits_g = llm
        .read_last_logits_f32(&ctx, &scratch_graphed)
        .expect("logits graphed");
    let max_diff = logits_e
        .iter()
        .zip(logits_g.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-2,
        "final step graphed vs eager logit drift {max_diff}"
    );

    let stats1 = scratch_graphed.decode_graph_stats();
    assert_eq!(scratch_eager.decode_graph_stats().captures, 0);
    assert!(
        stats1.captures >= 1 && stats1.replays >= 1 && stats1.capture_fallbacks == 0,
        "expected async CUDA Graph capture+replay on unlimited-svg: {stats1:?}"
    );

    // Allocate a brand-new KvCache (new monotonic `KvCache::id`) and run 6 steps on the SAME
    // `scratch_graphed`: must automatically invalidate old graph, re-capture for the new KV
    // addresses, and match eager exactly with zero ghost state.
    let mut kv_eager_2 = KvCache::alloc(&ctx, 64).expect("kv_eager_2");
    let mut kv_graphed_2 = KvCache::alloc(&ctx, 64).expect("kv_graphed_2");
    let mut tok_e2 = 7u32;
    let mut tok_g2 = 7u32;
    for step in 0..6usize {
        tok_e2 = llm
            .decode_step(
                &ctx,
                tok_e2,
                &mut kv_eager_2,
                &mut scratch_eager,
                0.0,
                1.0,
                &mut rng_e,
            )
            .expect("eager 2");
        tok_g2 = llm
            .decode_step(
                &ctx,
                tok_g2,
                &mut kv_graphed_2,
                &mut scratch_graphed,
                0.0,
                1.0,
                &mut rng_g,
            )
            .expect("graphed 2");
        assert_eq!(
            tok_g2, tok_e2,
            "new KvCache step {step}: graphed token diverged from eager"
        );
    }

    let stats2 = scratch_graphed.decode_graph_stats();
    assert!(
        stats2.captures > stats1.captures && stats2.replays > stats1.replays,
        "expected new KvCache::id to trigger clean re-capture: s1={stats1:?} s2={stats2:?}"
    );
}

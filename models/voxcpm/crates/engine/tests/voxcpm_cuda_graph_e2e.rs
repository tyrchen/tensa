//! Real-GPU CUDA Graph E2E parity & `set_len` / fallback-guard verification for `tensa-voxcpm`
//! (`VoxCpm2Model` AR patch step zero-update graph capture + `MetalModelKvCache::set_len`).
//!
//! Gracefully skips when no NVIDIA CUDA device is present so GPU-less CI stays green.
#![cfg(feature = "cuda")]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod common;

use std::sync::Arc;

use common::ckpt::{tiny_synthesis_req, write_tiny_voxcpm2_checkpoint};
use tensa_voxcpm::core::model::{metal_layers::MetalModelKvCache, voxcpm2::VoxCpm2Model};

fn try_cuda_ctx() -> Option<Arc<tensa_cuda::CudaContext>> {
    match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(c) => Some(Arc::new(c)),
        Err(tensa_core::BackendError::NoDevice) => None,
        Err(err) => panic!("unexpected CUDA init error: {err}"),
    }
}

#[test]
fn voxcpm_cuda_graph_patch_step_parity_and_set_len_fallback_guard() {
    let Some(cuda) = try_cuda_ctx() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("tiny_voxcpm2_cuda");
    let (_, resolved) = write_tiny_voxcpm2_checkpoint(&model_dir).expect("tiny checkpoint");

    let model = VoxCpm2Model::from_resolved_files_on(Arc::clone(&cuda), &resolved)
        .expect("from_resolved_files_on");

    // Force 8 AR patch steps so zero-update graph captures on step 1 and replays steps 1..8.
    let req = tiny_synthesis_req(42, 8, 8);

    model.set_decode_graph_enabled(false);
    let (pcm_eager, stats_eager) = model.synthesize(&req).expect("eager synth");
    assert_eq!(stats_eager.audio_patches, 8);
    assert_eq!(model.last_decode_graph_stats().captures, 0);

    model.set_decode_graph_enabled(true);
    let (pcm_graphed, stats_graphed) = model.synthesize(&req).expect("graphed synth");
    assert_eq!(stats_graphed.audio_patches, 8);
    assert_eq!(pcm_graphed.len(), pcm_eager.len());
    assert!(pcm_graphed.iter().all(|v| v.is_finite()));
    let max_diff = pcm_graphed
        .iter()
        .zip(pcm_eager.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-3,
        "VoxCPM2 CUDA Graph vs eager PCM drift {max_diff}"
    );

    let gstats = model.last_decode_graph_stats();
    assert!(
        gstats.captures >= 1 && gstats.replays >= 1 && gstats.capture_fallbacks == 0,
        "expected CUDA Graph capture+replay on VoxCPM2 patch steps: {gstats:?}"
    );

    // Verify `MetalModelKvCache::set_len` idempotency guard used on graph replay & capture
    // fallback.
    let mctx = tensa_voxcpm::metal_runtime::MetalContext::from_shared(cuda).expect("mctx");
    let mut kv = MetalModelKvCache::new(&mctx, 1, 2, 8).expect("kv");
    kv.set_len(5);
    assert_eq!(kv.offset(), 5);
    kv.set_len(5);
    assert_eq!(kv.offset(), 5);
    kv.set_len(6);
    assert_eq!(kv.offset(), 6);
    kv.reset();
    assert_eq!(kv.offset(), 0);
}

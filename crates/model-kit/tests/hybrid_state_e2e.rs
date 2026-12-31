//! End-to-end tests for heterogeneous [`UnifiedStateCache<B>`] and [`HybridDecoderSession<B>`] /
//! [`HybridDecoderEngine<B, R>`] across `CpuContext` and real Apple Metal GPU (`clade:RFC-176`,
//! `clade:DES-603`).
//!
//! Verifies:
//! - Heterogeneous 5-layer cache (`FullKv`, `SlidingWindowKv`, `LatentMlaKv`, `RecurrentSsm`,
//!   `BlockSparseKv`) allocation, typed accessors, variant mismatch errors, and memory accounting
//! - Exact bit-for-bit `snapshot` / `restore` (host-staged AND single-batch GPU D2D via
//!   `SharedInferOps::copy`) across all 5 heterogeneous layer kinds
//! - Rollback semantics: $O(1)$ `truncate` on KV/MLA/BlockSparse/unwrapped-Sliding vs safe
//!   `SnapshotMismatch` error when `RecurrentSsm` or wrapped `SlidingWindowKv` requires snapshot
//!   restore
//! - End-to-end `HybridDecoderSession` / `HybridDecoderEngine` prefill, decode, stop-token
//!   handling, reset zeroing recurrent state, and deterministic prefix branching
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use tensa_core::Backend;
use tensa_cpu::CpuContext;
use tensa_model_kit::{
    HybridDecoderConfig, HybridDecoderEngine, HybridDecoderSession, HybridLayerKind, HybridStepFn,
    KvDType, ModelKitError, MoeLayerMetadata, SamplerConfig, StateCacheConfig, StateLayerLayout,
    UnifiedStateCache,
};
use tensa_ops::SharedInferOps;

fn heterogeneous_5_layouts() -> Vec<StateLayerLayout> {
    vec![
        StateLayerLayout::FullKv {
            num_kv_heads: 2,
            head_dim: 16,
        },
        StateLayerLayout::SlidingWindowKv {
            num_kv_heads: 2,
            head_dim: 16,
            window_size: 4,
        },
        StateLayerLayout::LatentMlaKv {
            kv_lora_rank: 24,
            rope_dim: 8,
        },
        StateLayerLayout::RecurrentSsm {
            conv_channels: 12,
            conv_kernel: 4,
            state_heads: 2,
            state_dim: 8,
            value_dim: 8,
        },
        StateLayerLayout::BlockSparseKv {
            num_kv_heads: 2,
            head_dim: 16,
            block_size: 4,
        },
    ]
}

fn fill_pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add(((i * 37) % 251) as u8))
        .collect()
}

fn write_all_5_layers<B: Backend>(
    dev: &B,
    cache: &mut UnifiedStateCache<B>,
    seq_len: usize,
    seed: u8,
) {
    // Layer 0: FullKv
    {
        let l0 = cache.kv_layer_mut(0).expect("layer 0 FullKv");
        let row_bytes = l0.num_kv_heads * l0.head_dim * l0.dtype.byte_size();
        let bytes = seq_len * row_bytes;
        dev.write_device_bytes_at(l0.k, 0, &fill_pattern(bytes, seed))
            .expect("write l0 k");
        dev.write_device_bytes_at(l0.v, 0, &fill_pattern(bytes, seed.wrapping_add(1)))
            .expect("write l0 v");
    }
    // Layer 1: SlidingWindowKv
    {
        let l1 = cache.kv_layer_mut(1).expect("layer 1 SlidingWindowKv");
        let row_bytes = l1.num_kv_heads * l1.head_dim * l1.dtype.byte_size();
        let active_rows = seq_len.min(l1.row_capacity);
        let bytes = active_rows * row_bytes;
        dev.write_device_bytes_at(l1.k, 0, &fill_pattern(bytes, seed.wrapping_add(2)))
            .expect("write l1 k");
        dev.write_device_bytes_at(l1.v, 0, &fill_pattern(bytes, seed.wrapping_add(3)))
            .expect("write l1 v");
    }
    // Layer 2: LatentMlaKv
    {
        let l2 = cache.mla_layer_mut(2).expect("layer 2 LatentMlaKv");
        let row_bytes = (l2.kv_lora_rank + l2.rope_dim) * l2.dtype.byte_size();
        let bytes = seq_len * row_bytes;
        dev.write_device_bytes_at(l2.kv_cache, 0, &fill_pattern(bytes, seed.wrapping_add(4)))
            .expect("write l2 mla");
    }
    // Layer 3: RecurrentSsm (fixed-size conv + state)
    {
        let l3 = cache.ssm_layer_mut(3).expect("layer 3 RecurrentSsm");
        let conv_bytes = l3.conv_bytes;
        let ssm_bytes = l3.ssm_bytes;
        dev.write_device_bytes_at(
            l3.conv_state,
            0,
            &fill_pattern(conv_bytes, seed.wrapping_add(5)),
        )
        .expect("write l3 conv");
        dev.write_device_bytes_at(
            l3.ssm_state,
            0,
            &fill_pattern(ssm_bytes, seed.wrapping_add(6)),
        )
        .expect("write l3 ssm");
    }
    // Layer 4: BlockSparseKv (K/V + block_keys)
    {
        let l4 = cache.sparse_kv_layer_mut(4).expect("layer 4 BlockSparseKv");
        let row_bytes = l4.num_kv_heads * l4.head_dim * l4.dtype.byte_size();
        let kv_bytes = seq_len * row_bytes;
        let blk_bytes = seq_len.div_ceil(l4.block_size) * row_bytes;
        dev.write_device_bytes_at(l4.k, 0, &fill_pattern(kv_bytes, seed.wrapping_add(7)))
            .expect("write l4 k");
        dev.write_device_bytes_at(l4.v, 0, &fill_pattern(kv_bytes, seed.wrapping_add(8)))
            .expect("write l4 v");
        dev.write_device_bytes_at(
            l4.block_keys,
            0,
            &fill_pattern(blk_bytes, seed.wrapping_add(9)),
        )
        .expect("write l4 block_keys");
    }
}

fn assert_all_5_layers<B: Backend>(
    dev: &B,
    cache: &UnifiedStateCache<B>,
    seq_len: usize,
    seed: u8,
) {
    assert_eq!(cache.seq_len(), seq_len);
    let mut buf = Vec::new();

    // Layer 0
    let l0 = cache.kv_layer(0).expect("l0");
    let n0 = seq_len * l0.row_bytes();
    buf.resize(n0, 0);
    dev.read_device_bytes_at(l0.k, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(n0, seed));
    dev.read_device_bytes_at(l0.v, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(n0, seed.wrapping_add(1)));

    // Layer 1
    let l1 = cache.kv_layer(1).expect("l1");
    let n1 = seq_len.min(l1.row_capacity) * l1.row_bytes();
    buf.resize(n1, 0);
    dev.read_device_bytes_at(l1.k, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(n1, seed.wrapping_add(2)));
    dev.read_device_bytes_at(l1.v, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(n1, seed.wrapping_add(3)));

    // Layer 2
    let l2 = cache.mla_layer(2).expect("l2");
    let n2 = seq_len * l2.row_bytes();
    buf.resize(n2, 0);
    dev.read_device_bytes_at(l2.kv_cache, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(n2, seed.wrapping_add(4)));

    // Layer 3
    let l3 = cache.ssm_layer(3).expect("l3");
    buf.resize(l3.conv_bytes, 0);
    dev.read_device_bytes_at(l3.conv_state, 0, &mut buf)
        .unwrap();
    assert_eq!(buf, fill_pattern(l3.conv_bytes, seed.wrapping_add(5)));
    buf.resize(l3.ssm_bytes, 0);
    dev.read_device_bytes_at(l3.ssm_state, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(l3.ssm_bytes, seed.wrapping_add(6)));

    // Layer 4
    let l4 = cache.sparse_kv_layer(4).expect("l4");
    let n4_kv = seq_len * l4.row_bytes();
    let n4_blk = l4.active_blocks(seq_len) * l4.row_bytes();
    buf.resize(n4_kv, 0);
    dev.read_device_bytes_at(l4.k, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(n4_kv, seed.wrapping_add(7)));
    dev.read_device_bytes_at(l4.v, 0, &mut buf).unwrap();
    assert_eq!(buf, fill_pattern(n4_kv, seed.wrapping_add(8)));
    buf.resize(n4_blk, 0);
    dev.read_device_bytes_at(l4.block_keys, 0, &mut buf)
        .unwrap();
    assert_eq!(buf, fill_pattern(n4_blk, seed.wrapping_add(9)));
}

fn run_heterogeneous_state_cache_suite<B: Backend>(dev: &B, d2d_ops: Option<&SharedInferOps<B>>) {
    let cfg = StateCacheConfig::new(heterogeneous_5_layouts(), 16);
    assert!(cfg.has_recurrent_layers());
    let mut cache = UnifiedStateCache::new(dev, cfg).expect("UnifiedStateCache::new");
    assert_eq!(cache.num_layers(), 5);
    assert_eq!(cache.max_seq_len(), 16);
    assert_eq!(cache.seq_len(), 0);
    assert!(cache.memory_bytes() > 0);

    // Typed accessor mismatch checks.
    assert!(matches!(
        cache.ssm_layer(0),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        cache.mla_layer(1),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        cache.kv_layer(2),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        cache.sparse_kv_layer(3),
        Err(ModelKitError::InvalidInput(_))
    ));
    assert!(matches!(
        cache.kv_layer(99),
        Err(ModelKitError::InvalidInput(_))
    ));

    // Advance to seq_len = 6 (past SlidingWindow size=4, creating 2 sparse blocks of size 4).
    assert_eq!(cache.advance(6).expect("advance"), 6);
    assert_eq!(cache.effective_kv_len(0).unwrap(), 6);
    assert_eq!(cache.effective_kv_len(1).unwrap(), 4);
    assert_eq!(cache.effective_kv_len(2).unwrap(), 6);
    assert_eq!(cache.effective_kv_len(3).unwrap(), 0);
    assert_eq!(cache.effective_kv_len(4).unwrap(), 6);
    write_all_5_layers(dev, &mut cache, 6, 0x11);

    // RecurrentSsm layer blocks O(1) truncate safely!
    assert!(!cache.can_truncate_o1(3));
    assert!(matches!(
        cache.truncate(3),
        Err(ModelKitError::SnapshotMismatch(_))
    ));
    // No-op truncate to current seq_len always succeeds.
    assert!(cache.can_truncate_o1(6));
    cache.truncate(6).expect("no-op truncate");

    // Host-staged snapshot -> mutate -> restore roundtrip.
    let snap = cache.snapshot(dev).expect("snapshot");
    assert_eq!(snap.seq_len(), 6);
    assert!(snap.memory_bytes() > 0);

    cache.advance(3).expect("advance +3");
    write_all_5_layers(dev, &mut cache, 9, 0xAA);
    assert_all_5_layers(dev, &cache, 9, 0xAA);

    cache.restore(dev, &snap).expect("restore");
    assert_all_5_layers(dev, &cache, 6, 0x11);

    // Single-batch GPU D2D snapshot/restore roundtrip across all 5 heterogeneous layers.
    if let Some(ops) = d2d_ops {
        let snap_d2d = cache.snapshot_d2d(dev, ops).expect("snapshot_d2d");
        assert_eq!(snap_d2d.seq_len(), 6);
        cache.advance(4).expect("advance +4");
        write_all_5_layers(dev, &mut cache, 10, 0x77);
        assert_all_5_layers(dev, &cache, 10, 0x77);

        cache.restore_d2d(dev, ops, &snap_d2d).expect("restore_d2d");
        assert_all_5_layers(dev, &cache, 6, 0x11);
    }

    // Reset must zero seq_len AND zero RecurrentSsm buffers.
    cache.reset(dev).expect("reset");
    assert_eq!(cache.seq_len(), 0);
    let l3 = cache.ssm_layer(3).unwrap();
    let mut conv_zero = vec![0xFF_u8; l3.conv_bytes];
    let mut ssm_zero = vec![0xFF_u8; l3.ssm_bytes];
    dev.read_device_bytes_at(l3.conv_state, 0, &mut conv_zero)
        .unwrap();
    dev.read_device_bytes_at(l3.ssm_state, 0, &mut ssm_zero)
        .unwrap();
    assert!(conv_zero.iter().all(|&b| b == 0));
    assert!(ssm_zero.iter().all(|&b| b == 0));

    // O(1) rollback succeeds on KV-only/MLA/BlockSparse/unwrapped-Sliding cache,
    // and rejects once SlidingWindow wraps past window_size.
    let kv_only_cfg = StateCacheConfig::new(
        vec![
            StateLayerLayout::FullKv {
                num_kv_heads: 2,
                head_dim: 8,
            },
            StateLayerLayout::SlidingWindowKv {
                num_kv_heads: 2,
                head_dim: 8,
                window_size: 4,
            },
            StateLayerLayout::LatentMlaKv {
                kv_lora_rank: 16,
                rope_dim: 8,
            },
            StateLayerLayout::BlockSparseKv {
                num_kv_heads: 2,
                head_dim: 8,
                block_size: 4,
            },
        ],
        12,
    );
    let mut kv_cache = UnifiedStateCache::new(dev, kv_only_cfg).expect("kv_only cache");
    kv_cache.advance(4).unwrap();
    assert!(kv_cache.can_truncate_o1(2));
    kv_cache.truncate(2).expect("O(1) truncate before wrap");
    assert_eq!(kv_cache.seq_len(), 2);

    kv_cache.advance(5).unwrap(); // seq_len = 7 > window_size = 4
    assert!(!kv_cache.can_truncate_o1(3));
    assert!(matches!(
        kv_cache.truncate(3),
        Err(ModelKitError::SnapshotMismatch(_))
    ));
    // Truncate to 0 is allowed on non-recurrent wrapped caches.
    kv_cache.truncate(0).expect("truncate to 0");
    assert_eq!(kv_cache.seq_len(), 0);

    // Overflow & invalid config guards.
    assert!(matches!(
        kv_cache.advance(13),
        Err(ModelKitError::CacheCapacityExceeded { .. })
    ));
    let bad_cfg = StateCacheConfig::new(
        vec![StateLayerLayout::FullKv {
            num_kv_heads: usize::MAX,
            head_dim: 64,
        }],
        16,
    );
    assert!(matches!(
        UnifiedStateCache::new(dev, bad_cfg),
        Err(ModelKitError::InvalidConfig(_))
    ));
}

fn run_hybrid_decoder_e2e<B: Backend>(dev: Arc<B>, d2d_ops: Option<&SharedInferOps<B>>) {
    let vocab_size = 32_usize;
    let eos_tok = 31_u32;
    let moe = MoeLayerMetadata {
        num_experts: 8,
        top_k: 2,
        num_shared_experts: 1,
        expert_intermediate_size: 64,
    };

    let cfg = HybridDecoderConfig::new(
        vec![
            HybridLayerKind::RecurrentSsm {
                conv_channels: 8,
                conv_kernel: 4,
                state_heads: 2,
                state_dim: 4,
                value_dim: 4,
                moe: Some(moe),
            },
            HybridLayerKind::BlockSparseKv {
                num_kv_heads: 2,
                head_dim: 16,
                block_size: 4,
                top_k_blocks: 2,
                moe: None,
            },
            HybridLayerKind::LatentMlaKv {
                kv_lora_rank: 16,
                rope_dim: 8,
                moe: Some(moe),
            },
            HybridLayerKind::SlidingWindowKv {
                num_kv_heads: 2,
                head_dim: 16,
                window_size: 6,
                moe: None,
            },
        ],
        vocab_size,
        32,
    )
    .with_stop_tokens(vec![eos_tok])
    .with_kv_dtype(KvDType::Bf16);

    assert!(cfg.has_moe_layers());
    assert!(cfg.has_recurrent_layers());

    // Stateful hybrid runner: accumulates token sum inside Layer 0's RecurrentSsm `ssm_state`
    // buffer on the device so prefix snapshot/restore MUST faithfully preserve GPU state to
    // produce identical continuations!
    let dev_for_runner = Arc::clone(&dev);
    let make_runner = |dev_ref: Arc<B>| {
        HybridStepFn::new(move |tokens: &[u32], cache: &mut UnifiedStateCache<B>| {
            let ssm = cache.ssm_layer_mut(0)?;
            let mut raw = [0_u8; 4];
            dev_ref.read_device_bytes_at(ssm.ssm_state, 0, &mut raw)?;
            let mut acc = u32::from_le_bytes(raw);
            for &t in tokens {
                acc = acc.wrapping_add(t.wrapping_mul(3).wrapping_add(1));
            }
            dev_ref.write_device_bytes_at(ssm.ssm_state, 0, &acc.to_le_bytes())?;

            let mut logits = vec![-5.0_f32; vocab_size];
            let step_idx = cache.seq_len() + tokens.len();
            let next_tok = if step_idx >= 8 {
                eos_tok
            } else {
                (acc % (vocab_size as u32 - 1)).max(1)
            };
            logits[next_tok as usize] = 10.0;
            Ok(logits)
        })
    };

    // 1. End-to-end HybridDecoderEngine generation with EOS stop-token handling.
    let mut engine = HybridDecoderEngine::new(
        Arc::clone(&dev),
        cfg.clone(),
        SamplerConfig::greedy(),
        make_runner(Arc::clone(&dev_for_runner)),
    )
    .expect("HybridDecoderEngine::new");

    let prompt = [2_u32, 5, 7];
    let outcome = engine.generate(&prompt, 16).expect("generate");
    assert!(outcome.stopped_by_eos);
    assert_eq!(outcome.stop_token, Some(eos_tok));
    assert_eq!(*outcome.generated_tokens.last().unwrap(), eos_tok);
    assert_eq!(outcome.generated_tokens.len(), 6); // prompt=3, prefill->step 3, then steps 4,5,6,7,8(EOS)
    assert_eq!(outcome.final_seq_len, 8);

    // Calling decode_step after stop token is rejected cleanly.
    assert!(matches!(
        engine.decode_step(),
        Err(ModelKitError::InvalidInput(_))
    ));

    // 2. Prefix snapshot & restore determinism (both host-staged and D2D when available).
    let mut session = HybridDecoderSession::new(Arc::clone(&dev), cfg, SamplerConfig::greedy())
        .expect("HybridDecoderSession::new");
    let mut runner = make_runner(Arc::clone(&dev_for_runner));

    let first = session.prefill(&prompt, &mut runner).expect("prefill");
    assert!(!first.is_stop);
    let second = session.decode_step(&mut runner).expect("decode_step 1");
    assert!(!second.is_stop);

    let snap = if let Some(ops) = d2d_ops {
        session
            .snapshot_prefix_d2d(ops)
            .expect("snapshot_prefix_d2d")
    } else {
        session.snapshot_prefix().expect("snapshot_prefix")
    };
    assert_eq!(snap.seq_len(), 4);

    let branch_a = session
        .continue_generate(10, &mut runner)
        .expect("branch A");
    assert!(branch_a.stopped_by_eos);

    // Rollback without snapshot fails safely due to RecurrentSsm layer.
    assert!(matches!(
        session.rollback_to(4),
        Err(ModelKitError::SnapshotMismatch(_))
    ));

    // Restoring prefix snapshot must reproduce branch A bit-for-bit identically!
    if let Some(ops) = d2d_ops {
        session
            .restore_prefix_d2d(ops, &snap)
            .expect("restore_prefix_d2d");
    } else {
        session.restore_prefix(&snap).expect("restore_prefix");
    }
    let branch_b = session
        .continue_generate(10, &mut runner)
        .expect("branch B");
    assert_eq!(branch_a, branch_b);
    assert_eq!(branch_a.generated_tokens, outcome.generated_tokens);
}

#[test]
fn hybrid_state_and_decoder_cpu_e2e() {
    let dev = Arc::new(CpuContext::new());
    run_heterogeneous_state_cache_suite(dev.as_ref(), None);
    run_hybrid_decoder_e2e(dev, None);
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn hybrid_state_and_decoder_metal_e2e() {
    use tensa_ops::ActivationDType;
    let ctx = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
    let lib =
        tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&ctx)).expect("metal SharedOpsLibrary");
    let infer_ops = SharedInferOps::<tensa_metal::MetalContext>::from_library(
        lib.library(),
        ActivationDType::Bf16,
    )
    .expect("SharedInferOps Metal");
    run_heterogeneous_state_cache_suite(ctx.as_ref(), Some(&infer_ops));
    run_hybrid_decoder_e2e(ctx, Some(&infer_ops));
}

#[cfg(feature = "cuda")]
#[test]
fn hybrid_state_and_decoder_cuda_e2e() {
    use tensa_ops::ActivationDType;
    let Ok(ctx) = tensa_cuda::CudaContext::with_ordinal(0) else {
        return;
    };
    let ctx = Arc::new(ctx);
    let lib =
        tensa_ops::cuda::SharedOpsLibrary::load(Arc::clone(&ctx)).expect("cuda SharedOpsLibrary");
    let infer_ops = SharedInferOps::<tensa_cuda::CudaContext>::from_library(
        lib.library(),
        ActivationDType::Bf16,
    )
    .expect("SharedInferOps CUDA");
    run_heterogeneous_state_cache_suite(ctx.as_ref(), Some(&infer_ops));
    run_hybrid_decoder_e2e(ctx, Some(&infer_ops));
}

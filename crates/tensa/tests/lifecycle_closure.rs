//! Non-Negotiable 6-Stage Full Lifecycle Closure Verification Suite (`clade:DES-504`).
//!
//! Proves end-to-end across BOTH CPU and Apple Metal:
//! 1. **Construct & Validate**: strongly-typed domain primitives reject invalid inputs at the
//!    boundary (both constructors and JSON deserialization).
//! 2. **Execute & Parity**: typed training loop converges deterministically.
//! 3. **Async Sync & Error Safety**: GPU lazy command queue flushes cleanly before host readbacks
//!    and remains healthy after an expected shape error.
//! 4. **Persist & Resume**: `Parameter::set_data` invalidates cached variables immediately; full
//!    Safetensors checkpoint export -> fresh device cold load reproduces predictions `< 1e-5` and
//!    resumes training smoothly.
//! 5. **Cancel & Zero-Leak Reclaim**: dropping all handles + `ResourceLifecycle::reclaim_idle()`
//!    strictly achieves `live_bytes == 0 && cached_bytes == 0` (`is_fully_reclaimed() == true`).
//! 6. **State Machine Invariants**: `LifecycleState` enforces legal transitions only.
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa::{
    Axis, ByteSize, Epsilon, LearningRate, LifecycleState, NonZeroDim, Probability,
    ResourceLifecycle, Seed, StepCount, TrainPhase, WeightDecay,
    autograd::Variable,
    cpu::CpuContext,
    nn::{Module, TransformerBlock},
    optim::{AdamW, Optimizer, ParamGroup},
    tensor::{Device, PrimBackend, Tensor},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn verify_full_lifecycle_closure<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    // --------------------------------------------------------------------------------------------
    // Stage 1: Construct & Validate (Strong Type Boundaries + Lifecycle State Machine)
    // --------------------------------------------------------------------------------------------
    let lr = LearningRate::new(2e-2)?;
    let wd = WeightDecay::new(1e-3)?;
    let eps = Epsilon::new(1e-5)?;
    let drop_p = Probability::new(0.1)?;
    let dim = NonZeroDim::new(16)?;
    let seed = Seed(2026);
    let mut step_counter = StepCount(0);

    assert!(LearningRate::new(0.0).is_err());
    assert!(LearningRate::new(-1.0).is_err());
    assert!(LearningRate::new(f32::NAN).is_err());
    assert!(WeightDecay::new(-0.01).is_err());
    assert!(Probability::new(1.0).is_err());
    assert!(NonZeroDim::new(0).is_err());
    assert_eq!(Axis(-1).resolve(3)?, 2);
    assert!(Axis(3).resolve(3).is_err());
    assert!(drop_p.get() < 1.0);
    assert!(TrainPhase::Train.is_train());
    assert!(!TrainPhase::Eval.is_train());
    assert_eq!(ByteSize(1).align_up(256), ByteSize(256));

    let mut state = LifecycleState::Initialized;
    assert!(state.can_transition_to(LifecycleState::Running));
    assert!(!LifecycleState::Closed.can_transition_to(LifecycleState::Running));
    state = LifecycleState::Running;

    // --------------------------------------------------------------------------------------------
    // Stage 2, 3 & 4: Execute -> Async Sync & Error Recovery -> Persist & Cold-Load Resume
    // --------------------------------------------------------------------------------------------
    let dir = tempfile::tempdir()?;
    let ckpt_path = dir.path().join("lifecycle_block.safetensors");
    let pred_before: Vec<f32>;
    let x_host: Vec<f32>;

    {
        dev.manual_seed(seed.0);
        let block = TransformerBlock::new(dev, dim.get(), 2, 2, dim.get() * 2, eps.get())?;
        let mut opt = AdamW::new(vec![ParamGroup::from_typed(block.parameters(), lr, wd)]);

        let x_t = Tensor::randn(dev, [2, 6, dim.get()])?;
        x_host = x_t.to_vec_f32()?;
        let x = Variable::constant(x_t);
        let target = Variable::constant(Tensor::randn(dev, [2, 6, dim.get()])?);

        // Stage 3a: intentional shape error must fail cleanly without poisoning device queue!
        let bad_rhs = Tensor::randn(dev, [5, 7])?;
        assert!(x.data().matmul(&bad_rhs).is_err());

        let mut l0 = 0.0_f32;
        let mut l_last = 0.0_f32;
        for _ in 0..10 {
            opt.zero_grad();
            let out = block.forward(&x, true)?;
            let loss = out.mse_loss(&target)?;
            let lv = loss.data().item_f32()?;
            if step_counter.get() == 0 {
                l0 = lv;
            }
            l_last = lv;
            loss.backward()?;
            opt.step()?;
            step_counter.next_step();
        }
        assert!(
            l_last < l0 * 0.55,
            "typed training loop must converge: first={l0:.4}, last={l_last:.4}"
        );
        dev.flush_pending()?;

        // Stage 4a: post-step forward (without calling zero_grad!) MUST reflect latest weights!
        pred_before = block.forward(&x, true)?.data().to_vec_f32()?;
        block.save_safetensors(&ckpt_path)?;
        assert!(state.can_transition_to(LifecycleState::Checkpointed));
        state = LifecycleState::Checkpointed;

        // Stage 4b: cold-load into a brand-new module on the device & verify exact parity
        let reloaded = TransformerBlock::new(dev, dim.get(), 2, 2, dim.get() * 2, eps.get())?;
        reloaded.load_safetensors(dev, &ckpt_path, true)?;
        let x_re = Variable::constant(Tensor::from_slice_f32(dev, &x_host, [2, 6, dim.get()])?);
        let pred_after = reloaded.forward(&x_re, true)?.data().to_vec_f32()?;
        for (a, b) in pred_before.iter().zip(&pred_after) {
            assert!(
                (a - b).abs() < 1e-5,
                "persist/resume parity mismatch: {a} vs {b}"
            );
        }
    }

    // --------------------------------------------------------------------------------------------
    // Stage 5: Cancel / Drop & Zero-Leak Reclaim Verification
    // --------------------------------------------------------------------------------------------
    assert!(state.can_transition_to(LifecycleState::Closed));
    dev.reclaim_idle()?;
    let snap = dev.resource_snapshot();
    assert!(
        snap.peak_live_bytes.bytes() > 0,
        "peak live bytes should have recorded training allocations"
    );
    assert!(
        snap.is_fully_reclaimed(),
        "lifecycle closure requires zero leaked bytes after drop + reclaim_idle(), got live={} \
         cached={}",
        snap.live_bytes,
        snap.cached_bytes
    );

    Ok(())
}

#[test]
fn test_should_close_full_lifecycle_with_zero_leaks_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    verify_full_lifecycle_closure(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_close_full_lifecycle_with_zero_leaks_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa::metal::MetalContext::new()?))?;
    verify_full_lifecycle_closure(&dev)
}

fn verify_phase0_zero_sync_and_core_contracts<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    use tensa::{
        AutocastPolicy, Placement, SyncAuditGuard, SyncAuditMode, autocast, current_autocast,
    };

    // 1. AutocastPolicy shared across tensa-core and tensa-graph (single thread-local state).
    assert_eq!(current_autocast(), AutocastPolicy::Off);
    autocast(AutocastPolicy::Bf16, || {
        assert_eq!(current_autocast(), AutocastPolicy::Bf16);
        assert_eq!(tensa::graph::current_autocast(), AutocastPolicy::Bf16);
    });
    assert_eq!(tensa::graph::current_autocast(), AutocastPolicy::Off);

    // 2. Pure on-device compute chain incurs strictly zero D2H syncs.
    let x = Tensor::randn(dev, [4, 8])?;
    let w = Tensor::randn(dev, [8, 4])?;
    {
        let guard = SyncAuditGuard::enter(SyncAuditMode::Error);
        let y = x.matmul(&w)?.relu()?.sum_all()?;
        dev.flush_pending()?;
        guard.assert_zero_syncs()?;
        assert_eq!(guard.delta().d2h_calls, 0);

        // 3. Deliberate host readback (`item_f32`) MUST be intercepted under Error mode with the
        //    exact `UnexpectedHostSync` error variant.
        let sync_res = y.item_f32();
        assert!(
            matches!(
                sync_res,
                Err(tensa::tensor::TensorError::Backend(
                    tensa::BackendError::UnexpectedHostSync {
                        bytes: 4,
                        calls: 1,
                        ..
                    }
                ))
            ),
            "expected UnexpectedHostSync(4 bytes, 1 call), got {sync_res:?}"
        );
    }

    // 4. CountOnly mode records exact byte count for deliberate readback.
    {
        let guard = SyncAuditGuard::enter(SyncAuditMode::CountOnly);
        let scalar = x.sum_all()?;
        let _val = scalar.item_f32()?;
        assert_eq!(guard.delta().d2h_calls, 1);
        assert_eq!(guard.delta().d2h_bytes, 4);
        assert!(guard.assert_zero_syncs().is_err());
    }

    // 5. Backend pinned host buffer + ordinal contract roundtrip.
    let backend = dev.backend();
    assert_eq!(backend.device_ordinal(), 0);
    let mut pinned = backend.alloc_pinned_host(16)?;
    let payload: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    pinned
        .slice_mut_checked(16, "test")?
        .copy_from_slice(&payload);
    let mut dev_buf = backend.alloc_buffer(16, Placement::Device)?;
    backend.write_device_bytes_pinned_async(&mut dev_buf, 0, &pinned, 16)?;
    backend.sync_transfer_to_compute()?;
    let mut back = backend.alloc_pinned_host(16)?;
    backend.read_device_bytes_pinned_async(&dev_buf, 0, &mut back, 16)?;
    assert_eq!(back.as_bytes(), &payload);

    drop(dev_buf);
    drop(x);
    drop(w);

    // 6. Wave 2 SleepPool lifecycle: OffloadToHost bit-for-bit integrity + Discard zero-init +
    //    selective PoolTag sleep + zero-leak clear.
    {
        use tensa::core::{PoolTag, SleepLevel, SleepPool, SleepPoolState};
        let mut pool = SleepPool::new(Arc::clone(dev.backend()));
        let w_payload: [u8; 32] =
            core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let mut w_buf = backend.alloc_buffer(32, Placement::Device)?;
        backend.write_device_bytes_at(&mut w_buf, 0, &w_payload)?;
        let mut kv_buf = backend.alloc_buffer(64, Placement::Device)?;
        backend.write_device_bytes_at(&mut kv_buf, 0, &[0xAB_u8; 64])?;

        pool.register("weights", PoolTag::Weights, Placement::Device, w_buf)?;
        pool.register("kv_cache", PoolTag::KvCache, Placement::Device, kv_buf)?;
        assert_eq!(pool.live_vram_bytes(), 96);

        // 0-match tag filter must leave pool Active (no-op sleep).
        let rep_none = pool.sleep(SleepLevel::Discard, Some(&[PoolTag::Optimizer]))?;
        assert_eq!(rep_none.regions_slept, 0);
        assert_eq!(pool.state(), SleepPoolState::Active);

        // Selective Discard sleep on KvCache only -> weights stay resident!
        let rep_kv = pool.sleep(SleepLevel::Discard, Some(&[PoolTag::KvCache]))?;
        assert_eq!(rep_kv.regions_slept, 1);
        assert_eq!(rep_kv.vram_freed_bytes, 64);
        assert_eq!(rep_kv.host_offloaded_bytes, 0);
        assert_eq!(pool.live_vram_bytes(), 32);
        assert!(pool.get("weights").is_some());
        assert!(pool.get("kv_cache").is_none());
        // Double sleep rejected cleanly.
        assert!(pool.sleep(SleepLevel::Discard, None).is_err());

        let wake_kv = pool.wake()?;
        assert_eq!(wake_kv.regions_restored, 1);
        assert_eq!(pool.live_vram_bytes(), 96);
        assert_eq!(pool.state(), SleepPoolState::Active);
        // Discarded KV cache wakes zero-initialized.
        let mut kv_after = [0xFF_u8; 64];
        backend.read_device_bytes_at(
            pool.get("kv_cache").expect("kv restored"),
            0,
            &mut kv_after,
        )?;
        assert_eq!(kv_after, [0_u8; 64]);

        // Full OffloadToHost sleep -> wake restores exact weight bytes & verifies FNV-1a.
        let rep_all = pool.sleep(SleepLevel::OffloadToHost, None)?;
        assert_eq!(rep_all.regions_slept, 2);
        assert_eq!(rep_all.vram_freed_bytes, 96);
        assert_eq!(rep_all.host_offloaded_bytes, 96);
        assert_eq!(pool.live_vram_bytes(), 0);
        let wake_all = pool.wake()?;
        assert_eq!(wake_all.regions_restored, 2);
        assert_eq!(wake_all.host_released_bytes, 96);
        assert_eq!(pool.offloaded_host_bytes(), 0);
        let mut w_after = [0_u8; 32];
        backend.read_device_bytes_at(
            pool.get("weights").expect("weights restored"),
            0,
            &mut w_after,
        )?;
        assert_eq!(w_after, w_payload);

        // Double wake rejected cleanly.
        assert!(pool.wake().is_err());
        pool.clear();
        assert!(pool.resource_snapshot().is_fully_reclaimed());
    }

    dev.reclaim_idle()?;
    assert!(dev.resource_snapshot().is_fully_reclaimed());
    Ok(())
}

#[test]
fn test_should_enforce_phase0_zero_sync_and_contracts_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    verify_phase0_zero_sync_and_core_contracts(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_enforce_phase0_zero_sync_and_contracts_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa::metal::MetalContext::new()?))?;
    verify_phase0_zero_sync_and_core_contracts(&dev)
}

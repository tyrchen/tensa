//! Unit tests for two-tier host/device buffer coherence and dirty-mirror tracking.

use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use tensa_core::Placement;

use super::coherence::{
    AllocationTier, CoherenceState, DirtyRegistry, PINNED_HOST_MAP_THRESHOLD_BYTES, ReadSource,
};

/// Pure-Rust simulation of a Tier 2 HBM + lazy pinned host mirror buffer exercising the real
/// [`CoherenceState`] transitions without requiring a physical NVIDIA GPU.
struct SimTier2Buffer {
    hbm: RefCell<Vec<u8>>,
    mirror: RefCell<Option<Vec<u8>>>,
    coherence: CoherenceState,
    dtoh_count: AtomicUsize,
    htod_count: AtomicUsize,
    mirror_allocs: AtomicUsize,
}

impl SimTier2Buffer {
    fn new(len: usize) -> Self {
        Self {
            hbm: RefCell::new(vec![0; len]),
            mirror: RefCell::new(None),
            coherence: CoherenceState::new(),
            dtoh_count: AtomicUsize::new(0),
            htod_count: AtomicUsize::new(0),
            mirror_allocs: AtomicUsize::new(0),
        }
    }

    fn ensure_mirror(&self) -> Result<(), &'static str> {
        let mut m = self.mirror.borrow_mut();
        if m.is_none() {
            *m = Some(vec![0xCC; self.hbm.borrow().len()]);
            self.mirror_allocs.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn copy_dtoh(&self) -> Result<(), &'static str> {
        self.ensure_mirror()?;
        if let Some(m) = self.mirror.borrow_mut().as_mut() {
            m.copy_from_slice(&self.hbm.borrow());
        }
        self.dtoh_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn copy_htod(&self) -> Result<(), &'static str> {
        if let Some(m) = self.mirror.borrow().as_ref() {
            self.hbm.borrow_mut().copy_from_slice(m);
            self.htod_count.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn host_write_range(&self, offset: usize, data: &[u8]) -> Result<bool, &'static str> {
        let full = offset == 0 && data.len() == self.hbm.borrow().len();
        let newly_dirty = self.coherence.prepare_host_write(
            full,
            || self.ensure_mirror(),
            || self.copy_dtoh(),
        )?;
        if let Some(m) = self.mirror.borrow_mut().as_mut() {
            m[offset..offset + data.len()].copy_from_slice(data);
        }
        Ok(newly_dirty)
    }

    fn host_read_all(&self) -> Result<Vec<u8>, &'static str> {
        self.coherence.prepare_host_read(
            || self.mirror.borrow().is_some(),
            || self.ensure_mirror(),
            || self.copy_dtoh(),
        )?;
        Ok(self.mirror.borrow().as_ref().cloned().unwrap_or_default())
    }

    fn gpu_execute_add_one(&self) -> Result<bool, &'static str> {
        let flushed = self.coherence.flush_host_to_device(|| self.copy_htod())?;
        for b in self.hbm.borrow_mut().iter_mut() {
            *b = b.wrapping_add(1);
        }
        self.coherence.mark_device_dirty_after_flush();
        Ok(flushed)
    }

    fn device_write_range(&self, offset: usize, data: &[u8]) -> Result<(), &'static str> {
        let full = offset == 0 && data.len() == self.hbm.borrow().len();
        self.coherence.prepare_device_write(
            full,
            || self.copy_htod(),
            || {
                self.hbm.borrow_mut()[offset..offset + data.len()].copy_from_slice(data);
                Ok(())
            },
        )
    }

    fn read_device_bytes_at(&self, offset: usize, len: usize) -> Result<Vec<u8>, &'static str> {
        let mut out = vec![0; len];
        self.coherence.with_read_source(
            || self.mirror.borrow().is_some(),
            |source| match source {
                ReadSource::HostMirror => {
                    if let Some(m) = self.mirror.borrow().as_ref() {
                        out.copy_from_slice(&m[offset..offset + len]);
                    }
                    Ok(())
                }
                ReadSource::DeviceHbm => {
                    out.copy_from_slice(&self.hbm.borrow()[offset..offset + len]);
                    self.dtoh_count.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                }
            },
        )?;
        Ok(out)
    }
}

#[test]
fn test_should_classify_allocation_tiers_at_64_byte_boundary() {
    assert_eq!(PINNED_HOST_MAP_THRESHOLD_BYTES, 64);
    assert_eq!(
        AllocationTier::classify(Placement::Host, 1),
        AllocationTier::PinnedMappedHost
    );
    assert_eq!(
        AllocationTier::classify(Placement::Host, 64),
        AllocationTier::PinnedMappedHost
    );
    assert_eq!(
        AllocationTier::classify(Placement::Host, 65),
        AllocationTier::DeviceWithHostMirror
    );
    assert_eq!(
        AllocationTier::classify(Placement::Host, 4096),
        AllocationTier::DeviceWithHostMirror
    );
    assert_eq!(
        AllocationTier::classify(Placement::Host, 1 << 20),
        AllocationTier::DeviceWithHostMirror
    );
    assert_eq!(
        AllocationTier::classify(Placement::Device, 4),
        AllocationTier::DeviceOnly
    );
    assert_eq!(
        AllocationTier::classify(Placement::DeviceUntracked, 64),
        AllocationTier::DeviceOnly
    );
}

#[test]
fn test_should_preserve_coherence_across_write_flush_gpu_mutate_and_read() {
    let buf = SimTier2Buffer::new(8);

    // Initial full host write skips DtoH and marks host_dirty.
    assert_eq!(
        buf.host_write_range(0, &[10, 20, 30, 40, 50, 60, 70, 80]),
        Ok(true)
    );
    assert!(buf.coherence.is_host_dirty());
    assert!(!buf.coherence.is_dev_dirty());
    assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 0);
    assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 1);

    // Second consecutive host write reports already-dirty (no duplicate registration).
    assert_eq!(buf.host_write_range(0, &[11]), Ok(false));
    assert!(buf.coherence.is_host_dirty());
    assert!(!buf.coherence.is_dev_dirty());

    // GPU dispatch flushes once via HtoD, mutates HBM, and sets dev_dirty.
    assert_eq!(buf.gpu_execute_add_one(), Ok(true));
    assert_eq!(buf.htod_count.load(Ordering::Relaxed), 1);
    assert!(!buf.coherence.is_host_dirty());
    assert!(buf.coherence.is_dev_dirty());

    // Second GPU dispatch performs zero HtoD copies.
    assert_eq!(buf.gpu_execute_add_one(), Ok(false));
    assert_eq!(buf.htod_count.load(Ordering::Relaxed), 1);

    // First host read pulls HBM via DtoH and clears dev_dirty.
    assert_eq!(
        buf.host_read_all(),
        Ok(vec![13, 22, 32, 42, 52, 62, 72, 82])
    );
    assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
    assert!(!buf.coherence.is_dev_dirty());

    // Second consecutive host read hits lock-free fast path with zero DtoH copies.
    assert_eq!(
        buf.host_read_all(),
        Ok(vec![13, 22, 32, 42, 52, 62, 72, 82])
    );
    assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
}

#[test]
fn test_should_preserve_untouched_bytes_on_partial_host_and_device_writes() {
    let buf = SimTier2Buffer::new(8);

    // Device initializes full buffer directly (simulating alloc_zeroed / buffer_from_slice).
    assert_eq!(buf.device_write_range(0, &[1, 2, 3, 4, 5, 6, 7, 8]), Ok(()));
    assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 0);
    assert!(buf.coherence.is_dev_dirty());

    // Partial host write must pull HBM first to preserve untouched bytes [0..2] and [4..8].
    assert_eq!(buf.host_write_range(2, &[99, 100]), Ok(true));
    assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
    assert!(buf.coherence.is_host_dirty());
    assert!(!buf.coherence.is_dev_dirty());
    assert_eq!(buf.host_read_all(), Ok(vec![1, 2, 99, 100, 5, 6, 7, 8]));

    // Partial device write while host_dirty must flush host edits to HBM first!
    assert_eq!(buf.device_write_range(6, &[77, 88]), Ok(()));
    assert_eq!(buf.htod_count.load(Ordering::Relaxed), 1);
    assert!(!buf.coherence.is_host_dirty());
    assert!(buf.coherence.is_dev_dirty());
    assert_eq!(buf.host_read_all(), Ok(vec![1, 2, 99, 100, 5, 6, 77, 88]));
}

#[test]
fn test_should_avoid_eager_mirror_allocation_on_device_init_and_direct_slice_read() {
    let buf = SimTier2Buffer::new(16);
    assert_eq!(buf.device_write_range(0, &[42; 16]), Ok(()));
    assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 0);

    // `read_device_bytes_at` reads HBM directly without allocating the host mirror.
    assert_eq!(buf.read_device_bytes_at(4, 4), Ok(vec![42, 42, 42, 42]));
    assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 0);
    assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);

    // Full host overwrite after device-dirty skips DtoH completely.
    assert_eq!(buf.host_write_range(0, &[7; 16]), Ok(true));
    assert_eq!(buf.mirror_allocs.load(Ordering::Relaxed), 1);
    assert_eq!(buf.dtoh_count.load(Ordering::Relaxed), 1);
    assert_eq!(buf.read_device_bytes_at(0, 4), Ok(vec![7, 7, 7, 7]));
}

#[test]
fn test_should_keep_dirty_bits_intact_on_transfer_errors() {
    let state = CoherenceState::new();
    assert_eq!(
        state.prepare_host_write(true, || Ok::<(), &'static str>(()), || Ok(())),
        Ok(true)
    );
    assert!(state.is_host_dirty());

    // Failed HtoD flush must leave host_dirty set.
    assert_eq!(
        state.flush_host_to_device(|| Err::<(), &'static str>("dma failed")),
        Err("dma failed")
    );
    assert!(state.is_host_dirty());

    // Failed full device overwrite must leave host_dirty set.
    assert_eq!(
        state.prepare_device_write(true, || Ok(()), || Err::<(), &'static str>("memset failed")),
        Err("memset failed")
    );
    assert!(state.is_host_dirty());

    // Succeeding flush clears host_dirty, then GPU marks dev_dirty.
    assert_eq!(
        state.flush_host_to_device(|| Ok::<(), &'static str>(())),
        Ok(true)
    );
    assert!(!state.is_host_dirty());
    state.mark_device_dirty_after_flush();
    assert!(state.is_dev_dirty());

    // Failed DtoH read must leave dev_dirty set.
    assert_eq!(
        state.prepare_host_read(
            || false,
            || Ok(()),
            || Err::<(), &'static str>("dtoh failed")
        ),
        Err("dtoh failed")
    );
    assert!(state.is_dev_dirty());
}

#[test]
fn test_should_drain_dirty_registry_skip_dropped_and_requeue_on_error() {
    let reg: DirtyRegistry<AtomicUsize> = DirtyRegistry::new();
    let a = Arc::new(AtomicUsize::new(1));
    let b = Arc::new(AtomicUsize::new(2));
    let c = Arc::new(AtomicUsize::new(3));
    {
        let dropped = Arc::new(AtomicUsize::new(99));
        reg.register(&a);
        reg.register(&dropped);
        reg.register(&b);
        reg.register(&c);
    }

    // Fail on `b` (value 2): `a` succeeds, `dropped` is skipped, `b` & `c` are re-queued.
    let mut seen = Vec::new();
    let err = reg.flush_with(|item| {
        let v = item.load(Ordering::Relaxed);
        if v == 2 {
            return Err("boom");
        }
        seen.push(v);
        Ok(())
    });
    assert_eq!(err, Err("boom"));
    assert_eq!(seen, vec![1]);

    // Retry flushes the remaining `b` and `c`.
    let mut retry_seen = Vec::new();
    assert_eq!(
        reg.flush_with(|item| {
            retry_seen.push(item.load(Ordering::Relaxed));
            Ok::<(), &'static str>(())
        }),
        Ok(())
    );
    assert_eq!(retry_seen, vec![2, 3]);

    // Empty registry hits lock-free fast path without invoking callback.
    let mut called = false;
    assert_eq!(
        reg.flush_with(|_| {
            called = true;
            Ok::<(), &'static str>(())
        }),
        Ok(())
    );
    assert!(!called);
}

//! Integration tests for configurable [`CachingAllocator`] cache caps and fused Half-Split
//! (NeoX) RoPE across CPU and Metal (`clade:IDEA-666`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use anyhow::Result;
use tensa_core::{DType, DeviceKind, Placement};
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, MAX_CACHE_MB_ENV, Tensor, default_max_cached_bytes, size_class_bytes};

fn naive_rope_half_split_ref(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    shape: [usize; 4],
    backward: bool,
) -> Vec<f32> {
    let [b, s, h, d] = shape;
    let half = d / 2;
    let sign = if backward { -1.0_f32 } else { 1.0_f32 };
    let mut out = vec![0.0_f32; b * s * h * d];
    for bi in 0..b {
        for si in 0..s {
            for hi in 0..h {
                let base = ((bi * s + si) * h + hi) * d;
                for k in 0..half {
                    let x0 = x[base + k];
                    let x1 = x[base + half + k];
                    let c = cos[si * half + k];
                    let sv = sin[si * half + k] * sign;
                    out[base + k] = x0 * c - x1 * sv;
                    out[base + half + k] = x1 * c + x0 * sv;
                }
            }
        }
    }
    out
}

fn check_rope_half_split_backend<B: tensa_tensor::PrimBackend>(dev: &Device<B>) -> Result<()> {
    let (b, s, h, d) = (2, 13, 5, 16);
    let half = d / 2;
    let x_vals: Vec<f32> = (0..(b * s * h * d))
        .map(|i| ((i as f32) * 0.17 - 0.3).sin())
        .collect();
    let mut cos_v = Vec::with_capacity(s * half);
    let mut sin_v = Vec::with_capacity(s * half);
    for pos in 0..s {
        for k in 0..half {
            let ang = (pos as f32) * (k as f32 + 1.0) * 0.19;
            cos_v.push(ang.cos());
            sin_v.push(ang.sin());
        }
    }

    let x = Tensor::from_slice_f32(dev, &x_vals, [b, s, h, d])?;
    let cos = Tensor::from_slice_f32(dev, &cos_v, [s, half])?;
    let sin = Tensor::from_slice_f32(dev, &sin_v, [s, half])?;

    let y_fwd = x.rope_half_split_bshd(&cos, &sin, false)?.to_vec_f32()?;
    let ref_fwd = naive_rope_half_split_ref(&x_vals, &cos_v, &sin_v, [b, s, h, d], false);
    for (i, (&got, &exp)) in y_fwd.iter().zip(&ref_fwd).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "fwd mismatch at {i}: got={got}, exp={exp}"
        );
    }

    // Inverse rotation (backward = true) must exactly invert forward rotation.
    let x_rec = Tensor::from_slice_f32(dev, &y_fwd, [b, s, h, d])?
        .rope_half_split_bshd(&cos, &sin, true)?
        .to_vec_f32()?;
    for (i, (&got, &exp)) in x_rec.iter().zip(&x_vals).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "inverse roundtrip mismatch at {i}: got={got}, exp={exp}"
        );
    }

    // BF16 upcast path must work cleanly and stay close to F32 reference.
    let x_bf16 = x.to_dtype(DType::BF16)?;
    let y_bf16 = x_bf16
        .rope_half_split_bshd(&cos, &sin, false)?
        .to_vec_f32()?;
    for (i, (&got, &exp)) in y_bf16.iter().zip(&ref_fwd).enumerate() {
        assert!(
            (got - exp).abs() < 2e-2,
            "bf16 fwd mismatch at {i}: got={got}, exp={exp}"
        );
    }

    // Reject odd head dim and mismatched cos/sin shapes.
    let x_odd = Tensor::zeros(dev, [1, 2, 1, 7], DType::F32)?;
    assert!(x_odd.rope_half_split_bshd(&cos, &sin, false).is_err());
    let bad_cos = Tensor::zeros(dev, [s + 1, half], DType::F32)?;
    assert!(x.rope_half_split_bshd(&bad_cos, &sin, false).is_err());
    Ok(())
}

#[test]
fn test_should_match_half_split_rope_reference_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_rope_half_split_backend(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_half_split_rope_reference_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_rope_half_split_backend(&dev)
}

fn check_allocator_cap_backend<B: tensa_tensor::PrimBackend>(
    dev: &Device<B>,
    kind: DeviceKind,
) -> Result<()> {
    if std::env::var(MAX_CACHE_MB_ENV).is_err() {
        assert_eq!(dev.max_cached_bytes(), default_max_cached_bytes(kind));
    }
    // Simulate variable-length sequence buffer churn across 6 distinct buckets.
    let sizes = [
        256 * 1024,
        384 * 1024,
        512 * 1024,
        640 * 1024,
        768 * 1024,
        1024 * 1024,
    ];
    let total_buckets: usize = sizes.iter().map(|&sz| size_class_bytes(sz)).sum();

    // Tight cap (1 MiB) forces evictions and misses across variable-length cycles.
    dev.trim_cache();
    dev.set_max_cached_bytes(1024 * 1024);
    let misses_before_tight = dev.allocator_stats().cache_misses;
    for _ in 0..3 {
        let mut live = Vec::new();
        for &sz in &sizes {
            live.push(dev.allocator().alloc(sz, Placement::Host)?);
        }
        drop(live);
    }
    let tight_misses = dev.allocator_stats().cache_misses - misses_before_tight;
    assert!(
        tight_misses > sizes.len() as u64,
        "tight cap should miss across rounds, got {tight_misses}"
    );

    // Spacious cap retains all 6 buckets: warm round misses once, subsequent rounds hit 100%.
    dev.trim_cache();
    dev.set_max_cached_bytes(total_buckets * 2);
    let mut warm = Vec::new();
    for &sz in &sizes {
        warm.push(dev.allocator().alloc(sz, Placement::Host)?);
    }
    drop(warm);
    let hits_before = dev.allocator_stats().cache_hits;
    let misses_before = dev.allocator_stats().cache_misses;
    for _ in 0..3 {
        let mut live = Vec::new();
        for &sz in &sizes {
            live.push(dev.allocator().alloc(sz, Placement::Host)?);
        }
        drop(live);
    }
    let stats_after = dev.allocator_stats();
    assert_eq!(stats_after.cache_misses, misses_before);
    assert_eq!(
        stats_after.cache_hits,
        hits_before + (sizes.len() * 3) as u64
    );

    // Lowering cap evicts immediately and leaves zero live leaks.
    dev.set_max_cached_bytes(0);
    let final_stats = dev.allocator_stats();
    assert_eq!(final_stats.cached_bytes, 0);
    assert_eq!(final_stats.live_bytes, 0);
    Ok(())
}

#[test]
fn test_should_use_default_and_dynamic_cap_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    check_allocator_cap_backend(&dev, DeviceKind::Cpu)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_use_4gib_default_and_dynamic_cap_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    check_allocator_cap_backend(&dev, DeviceKind::Metal)
}

#[test]
fn test_should_invoke_oom_flush_hook_and_propagate_retry_error() {
    use std::{
        marker::PhantomData,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use tensa_core::{
        Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceCaps, DeviceView,
        KernelEncoder, KernelLibrary, PendingWork, PodElement, ResidencySet,
    };
    use tensa_tensor::CachingAllocator;

    #[derive(Debug)]
    struct MockOomBackend {
        calls: AtomicUsize,
        succeed_on_retry: bool,
    }
    #[derive(Debug)]
    struct MockBuf(usize, Placement);
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct MockView<'a>(usize, PhantomData<&'a ()>);
    #[derive(Debug)]
    struct MockBatch;
    #[derive(Debug)]
    struct MockPending;
    #[derive(Debug)]
    struct MockKernel;
    #[derive(Debug)]
    struct MockLib;
    #[derive(Debug)]
    struct MockRes;

    impl DeviceView for MockView<'_> {
        fn len_bytes(&self) -> usize {
            self.0
        }
        fn subslice(&self, _rel_offset: usize, len_bytes: usize) -> tensa_core::Result<Self> {
            Ok(Self(len_bytes, PhantomData))
        }
    }
    impl PendingWork for MockPending {
        fn wait(self) -> tensa_core::Result<()> {
            Ok(())
        }
    }
    impl CommandList for MockBatch {
        type Pending = MockPending;
        fn barrier(&mut self) -> tensa_core::Result<()> {
            Ok(())
        }
        fn dispatch_count(&self) -> usize {
            0
        }
        fn commit_async(self) -> Self::Pending {
            MockPending
        }
        fn commit_and_wait(self) -> tensa_core::Result<()> {
            Ok(())
        }
    }
    impl KernelEncoder<MockOomBackend> for MockBatch {
        fn set_kernel(&mut self, _kernel: &MockKernel) -> tensa_core::Result<()> {
            Ok(())
        }
        fn set_buffer(&mut self, _index: usize, _view: MockView<'_>) -> tensa_core::Result<()> {
            Ok(())
        }
        fn set_bytes<T: Copy>(&mut self, _index: usize, _value: &T) -> tensa_core::Result<()> {
            Ok(())
        }
        fn dispatch_threads(
            &mut self,
            _grid: (usize, usize, usize),
            _threadgroup: (usize, usize, usize),
        ) -> tensa_core::Result<()> {
            Ok(())
        }
        fn dispatch_threadgroups(
            &mut self,
            _threadgroups: (usize, usize, usize),
            _threadgroup: (usize, usize, usize),
        ) -> tensa_core::Result<()> {
            Ok(())
        }
    }
    impl KernelLibrary<MockOomBackend> for MockLib {
        fn kernel(&self, _name: &str) -> tensa_core::Result<MockKernel> {
            Ok(MockKernel)
        }
        fn library_bytes(&self) -> usize {
            0
        }
    }
    impl ResidencySet for MockRes {
        fn allocated_bytes(&self) -> u64 {
            0
        }
        fn buffer_count(&self) -> usize {
            0
        }
    }
    impl DeviceBuffer<MockOomBackend> for MockBuf {
        fn len_bytes(&self) -> usize {
            self.0
        }
        fn placement(&self) -> Placement {
            self.1
        }
        fn view(&self) -> MockView<'_> {
            MockView(self.0, PhantomData)
        }
        fn slice(&self, _offset: usize, len_bytes: usize) -> tensa_core::Result<MockView<'_>> {
            Ok(MockView(len_bytes, PhantomData))
        }
        fn slice_owned(&self, _offset: usize, len_bytes: usize) -> tensa_core::Result<Self> {
            Ok(Self(len_bytes, self.1))
        }
        fn as_bytes(&self) -> tensa_core::Result<&[u8]> {
            Ok(&[])
        }
        fn as_mut_bytes(&mut self) -> tensa_core::Result<&mut [u8]> {
            Ok(&mut [])
        }
        fn to_vec<T: Copy + Default>(&self) -> tensa_core::Result<Vec<T>> {
            Ok(Vec::new())
        }
        fn write_slice<T: Copy>(&mut self, _data: &[T]) -> tensa_core::Result<()> {
            Ok(())
        }
        fn read_scalar<T: Copy + Default>(&self, _index: usize) -> tensa_core::Result<T> {
            Ok(T::default())
        }
        fn as_typed_slice<T: PodElement>(&self, _count: usize) -> tensa_core::Result<&[T]> {
            Ok(&[])
        }
        fn read_into<T: Copy>(&self, _dst: &mut [T]) -> tensa_core::Result<()> {
            Ok(())
        }
    }
    impl Backend for MockOomBackend {
        type Buffer = MockBuf;
        type View<'a> = MockView<'a>;
        type Batch = MockBatch;
        type Kernel = MockKernel;
        type Library = MockLib;
        type Residency = MockRes;

        const NAME: &'static str = "MockOom";

        fn open() -> tensa_core::Result<Self> {
            Ok(Self {
                calls: AtomicUsize::new(0),
                succeed_on_retry: false,
            })
        }
        fn device_name(&self) -> &str {
            "mock-oom"
        }
        fn caps(&self) -> DeviceCaps {
            DeviceCaps {
                kind: DeviceKind::Cuda,
                metal_tier: None,
                has_matrix_units: false,
                has_native_bf16: false,
                is_wide_gpu: false,
                compute_units: 1,
                compute_capability: None,
            }
        }
        fn current_allocated_bytes(&self) -> usize {
            0
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            0
        }
        fn alloc_buffer(
            &self,
            len_bytes: usize,
            placement: Placement,
        ) -> tensa_core::Result<Self::Buffer> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return Err(BackendError::Allocation("pre-trim stale OOM".to_owned()));
            }
            if self.succeed_on_retry {
                Ok(MockBuf(len_bytes, placement))
            } else {
                Err(BackendError::Allocation("post-trim retry OOM".to_owned()))
            }
        }
        fn alloc_zeroed_buffer(
            &self,
            len_bytes: usize,
            placement: Placement,
        ) -> tensa_core::Result<Self::Buffer> {
            self.alloc_buffer(len_bytes, placement)
        }
        fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> tensa_core::Result<Self::Buffer> {
            self.alloc_buffer(std::mem::size_of_val(data), Placement::Host)
        }
        fn begin(&self, _opts: BatchOptions) -> tensa_core::Result<Self::Batch> {
            Ok(MockBatch)
        }
        fn wire_buffers(&self, _buffers: &[&Self::Buffer]) -> tensa_core::Result<Self::Residency> {
            Ok(MockRes)
        }
        fn reborrow<'short, 'long: 'short>(view: Self::View<'long>) -> Self::View<'short> {
            MockView(view.0, PhantomData)
        }
    }

    // Case 1: retry fails -> flush hook runs AND retry error (not stale first_err) is returned.
    let flushes = Arc::new(AtomicUsize::new(0));
    let flushes_c = Arc::clone(&flushes);
    let alloc = CachingAllocator::new(Arc::new(MockOomBackend {
        calls: AtomicUsize::new(0),
        succeed_on_retry: false,
    }));
    alloc.set_oom_flush_hook(Arc::new(move || {
        flushes_c.fetch_add(1, Ordering::SeqCst);
    }));
    let err = alloc
        .alloc(1024, Placement::Device)
        .expect_err("expected retry OOM error");
    assert_eq!(flushes.load(Ordering::SeqCst), 1);
    assert!(
        err.to_string().contains("post-trim retry OOM"),
        "must propagate post-trim retry error, got: {err}"
    );

    // Case 2: retry succeeds after flush hook runs.
    let flushes2 = Arc::new(AtomicUsize::new(0));
    let flushes2_c = Arc::clone(&flushes2);
    let alloc2 = CachingAllocator::new(Arc::new(MockOomBackend {
        calls: AtomicUsize::new(0),
        succeed_on_retry: true,
    }));
    alloc2.set_oom_flush_hook(Arc::new(move || {
        flushes2_c.fetch_add(1, Ordering::SeqCst);
    }));
    let pb = alloc2
        .alloc(1024, Placement::Device)
        .expect("retry after flush should succeed");
    assert_eq!(flushes2.load(Ordering::SeqCst), 1);
    drop(pb);
}

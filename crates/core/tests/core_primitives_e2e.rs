//! End-to-end tests for `tensa-core` backend-neutral primitives (`clade:VP-50`, Domain D24):
//! `UnifiedArenaBuilder`, `QuantWeight` / MLX affine quantize & dequantize, OCP FP8 E4M3FN &
//! `DType`, `SafetensorsRepo` direct-`pread`, `ScratchArena`, `ModelRuntime` / `AtomicScratchArena`
//! / `SharedBuffer` / `BufferSlice` / `ResidencyBuilder` / `ScopedBatch`, domain newtypes,
//! `MetalTier` / `TieredMetallib` / `CudaSourceBundle`, `ResourceLifecycle` / `LifecycleState`, and
//! `BackendError`.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::HashMap,
    error::Error,
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tempfile::TempDir;
use tensa_core::{
    ARENA_ALIGN, ArenaWeightSpan, AtomicScratchArena, Axis, Backend, BackendError, BatchOptions,
    BufferSlice, ByteSize, CommandList, CudaSourceBundle, DType, DeviceBuffer, DeviceCaps,
    DeviceKind, DeviceView, DomainValidationError, Epsilon, F8E4M3_MAX, F8E4M3_MIN_SUBNORMAL,
    Fp8ScaleGranularity, Fp8Weight, KernelEncoder, KernelLibrary, LearningRate, LifecycleState,
    LiveResourceSnapshot, MetalTier, ModelRuntime, NonZeroDim, PendingWork, Placement, PodElement,
    Probability, QuantView, QuantWeight, ResidencySet, ResourceLifecycle, Result as CoreResult,
    SafetensorsRepo, ScratchArena, Seed, SharedBuffer, StepCount, TieredMetallib, TrainPhase,
    UnifiedArenaBuilder, WeightDecay, dequantize_f8e4m3_to_f32, dequantize_mlx_affine_f32,
    f8e4m3_to_bf16, f8e4m3_to_f32, f32_to_f8e4m3, quantize_bf16_mlx_affine,
    quantize_f32_to_f8e4m3_per_tensor,
};

// ---------------------------------------------------------------------------
// Minimal zero-unsafe HostMockBackend for testing Backend-generic core APIs
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct HostMockBackend {
    live_bytes: Arc<AtomicUsize>,
    fail_next_alloc: AtomicBool,
}

impl HostMockBackend {
    fn new() -> Self {
        Self {
            live_bytes: Arc::new(AtomicUsize::new(0)),
            fail_next_alloc: AtomicBool::new(false),
        }
    }

    fn arm_alloc_failure(&self) {
        self.fail_next_alloc.store(true, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct HostMockBuffer {
    data: Vec<u8>,
    placement: Placement,
    live_bytes: Arc<AtomicUsize>,
    tracked: usize,
}

impl Drop for HostMockBuffer {
    fn drop(&mut self) {
        if self.tracked > 0 {
            self.live_bytes.fetch_sub(self.tracked, Ordering::SeqCst);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HostMockView {
    id: usize,
    offset: usize,
    len_bytes: usize,
}

impl DeviceView for HostMockView {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = rel_offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "HostMockView::subslice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "HostMockView::subslice",
                reason: "out of bounds".to_owned(),
            });
        }
        Ok(Self {
            id: self.id,
            offset: self.offset + rel_offset,
            len_bytes,
        })
    }
}

impl DeviceBuffer<HostMockBackend> for HostMockBuffer {
    fn len_bytes(&self) -> usize {
        self.data.len()
    }

    fn placement(&self) -> Placement {
        self.placement
    }

    fn view(&self) -> HostMockView {
        HostMockView {
            id: self.data.as_ptr() as usize,
            offset: 0,
            len_bytes: self.data.len(),
        }
    }

    fn slice(&self, offset: usize, len_bytes: usize) -> CoreResult<HostMockView> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "HostMockBuffer::slice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.data.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "HostMockBuffer::slice",
                reason: format!("range {offset}..{end} > {}", self.data.len()),
            });
        }
        Ok(HostMockView {
            id: self.data.as_ptr() as usize,
            offset,
            len_bytes,
        })
    }

    fn slice_owned(&self, offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "HostMockBuffer::slice_owned",
                reason: "overflow".to_owned(),
            })?;
        let slice = self
            .data
            .get(offset..end)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "HostMockBuffer::slice_owned",
                reason: "out of bounds".to_owned(),
            })?;
        Ok(Self {
            data: slice.to_vec(),
            placement: self.placement,
            live_bytes: Arc::clone(&self.live_bytes),
            tracked: 0,
        })
    }

    fn as_bytes(&self) -> CoreResult<&[u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "HostMockBuffer::as_bytes",
                reason: "host access requires Placement::Host".to_owned(),
            });
        }
        Ok(&self.data)
    }

    fn as_mut_bytes(&mut self) -> CoreResult<&mut [u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "HostMockBuffer::as_mut_bytes",
                reason: "host access requires Placement::Host".to_owned(),
            });
        }
        Ok(&mut self.data)
    }

    fn to_vec<T: Copy + Default>(&self) -> CoreResult<Vec<T>> {
        Err(BackendError::InvalidArgs {
            kernel: "HostMockBuffer::to_vec",
            reason: "typed copy unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn write_slice<T: Copy>(&mut self, _data: &[T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "HostMockBuffer::write_slice",
            reason: "typed write unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn read_scalar<T: Copy + Default>(&self, _index: usize) -> CoreResult<T> {
        Err(BackendError::InvalidArgs {
            kernel: "HostMockBuffer::read_scalar",
            reason: "typed scalar unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn as_typed_slice<T: PodElement>(&self, _count: usize) -> CoreResult<&[T]> {
        Err(BackendError::InvalidArgs {
            kernel: "HostMockBuffer::as_typed_slice",
            reason: "typed slice unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn read_into<T: Copy>(&self, _dst: &mut [T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "HostMockBuffer::read_into",
            reason: "typed read_into unsupported in zero-unsafe mock".to_owned(),
        })
    }
}

#[derive(Debug)]
struct HostMockPending;

impl PendingWork for HostMockPending {
    fn wait(self) -> CoreResult<()> {
        Ok(())
    }
}

#[derive(Debug)]
struct HostMockBatch {
    dispatches: usize,
    barriers: usize,
}

impl CommandList for HostMockBatch {
    type Pending = HostMockPending;

    fn barrier(&mut self) -> CoreResult<()> {
        self.barriers += 1;
        Ok(())
    }

    fn dispatch_count(&self) -> usize {
        self.dispatches
    }

    fn commit_async(self) -> Self::Pending {
        HostMockPending
    }

    fn commit_and_wait(self) -> CoreResult<()> {
        Ok(())
    }
}

impl KernelEncoder<HostMockBackend> for HostMockBatch {
    fn set_kernel(&mut self, _kernel: &String) -> CoreResult<()> {
        Ok(())
    }

    fn set_buffer(&mut self, _index: usize, _view: HostMockView) -> CoreResult<()> {
        Ok(())
    }

    fn set_bytes<T: Copy>(&mut self, _index: usize, _value: &T) -> CoreResult<()> {
        Ok(())
    }

    fn dispatch_threads(
        &mut self,
        _grid: (usize, usize, usize),
        _threadgroup: (usize, usize, usize),
    ) -> CoreResult<()> {
        self.dispatches += 1;
        Ok(())
    }

    fn dispatch_threadgroups(
        &mut self,
        _threadgroups: (usize, usize, usize),
        _threadgroup: (usize, usize, usize),
    ) -> CoreResult<()> {
        self.dispatches += 1;
        Ok(())
    }
}

#[derive(Debug)]
struct HostMockLibrary {
    bytes: usize,
}

impl KernelLibrary<HostMockBackend> for HostMockLibrary {
    fn kernel(&self, name: &str) -> CoreResult<String> {
        if name == "missing" {
            return Err(BackendError::Pipeline {
                name: name.to_owned(),
                reason: "not found".to_owned(),
            });
        }
        Ok(name.to_owned())
    }

    fn library_bytes(&self) -> usize {
        self.bytes
    }
}

#[derive(Debug)]
struct HostMockResidency {
    bytes: u64,
    count: usize,
}

impl ResidencySet for HostMockResidency {
    fn allocated_bytes(&self) -> u64 {
        self.bytes
    }

    fn buffer_count(&self) -> usize {
        self.count
    }
}

impl Backend for HostMockBackend {
    type Buffer = HostMockBuffer;
    type View<'a> = HostMockView;
    type Batch = HostMockBatch;
    type Kernel = String;
    type Library = HostMockLibrary;
    type Residency = HostMockResidency;

    const NAME: &'static str = "HostMock";

    fn open() -> CoreResult<Self> {
        Ok(Self::new())
    }

    fn device_name(&self) -> &str {
        "HostMock-CPU"
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            kind: DeviceKind::Cpu,
            metal_tier: None,
            has_matrix_units: false,
            has_native_bf16: true,
            is_wide_gpu: false,
            compute_units: 8,
            compute_capability: None,
        }
    }

    fn current_allocated_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::SeqCst)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        512 * 1024 * 1024
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> CoreResult<HostMockBuffer> {
        if self.fail_next_alloc.swap(false, Ordering::SeqCst) {
            return Err(BackendError::Allocation(
                "injected alloc failure".to_owned(),
            ));
        }
        self.live_bytes.fetch_add(len_bytes, Ordering::SeqCst);
        Ok(HostMockBuffer {
            data: vec![0xCC_u8; len_bytes],
            placement,
            live_bytes: Arc::clone(&self.live_bytes),
            tracked: len_bytes,
        })
    }

    fn alloc_zeroed_buffer(
        &self,
        len_bytes: usize,
        placement: Placement,
    ) -> CoreResult<HostMockBuffer> {
        let mut buf = self.alloc_buffer(len_bytes, placement)?;
        buf.data.fill(0);
        Ok(buf)
    }

    fn buffer_from_slice<T: Copy>(&self, _data: &[T]) -> CoreResult<HostMockBuffer> {
        Err(BackendError::InvalidArgs {
            kernel: "HostMockBackend::buffer_from_slice",
            reason: "typed copy unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn begin(&self, _opts: BatchOptions) -> CoreResult<HostMockBatch> {
        Ok(HostMockBatch {
            dispatches: 0,
            barriers: 0,
        })
    }

    fn wire_buffers(&self, buffers: &[&HostMockBuffer]) -> CoreResult<HostMockResidency> {
        let bytes = buffers.iter().map(|b| b.len_bytes() as u64).sum();
        Ok(HostMockResidency {
            bytes,
            count: buffers.len(),
        })
    }

    fn reborrow<'short, 'long: 'short>(view: HostMockView) -> HostMockView {
        view
    }
}

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

fn write_safetensors_file(
    path: &Path,
    tensors: &[(&str, StDtype, Vec<usize>, Vec<u8>)],
    metadata: Option<HashMap<String, String>>,
) -> Result<(), Box<dyn Error>> {
    let mut views: HashMap<&str, TensorView<'_>> = HashMap::new();
    for (name, dt, shape, bytes) in tensors {
        views.insert(*name, TensorView::new(*dt, shape.clone(), bytes)?);
    }
    let data = safetensors::serialize(&views, metadata)?;
    fs::write(path, data)?;
    Ok(())
}

fn bf16_matrix_bytes(rows: usize, cols: usize, seed: u64) -> (Vec<f32>, Vec<u8>) {
    let mut f32s = Vec::with_capacity(rows * cols);
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    let mut state = seed;
    for _ in 0..(rows * cols) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as f32) / ((1_u32 << 24) as f32) * 2.0 - 1.0;
        let b = bf16::from_f32(u * 1.5);
        f32s.push(b.to_f32());
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    (f32s, bytes)
}

fn rmse_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum_sq: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    (sum_sq / (a.len() as f64)).sqrt()
}

fn make_mock_quant_weight(
    dev: &HostMockBackend,
    out_dim: u32,
    in_dim: u32,
    bits: u32,
    group_size: u32,
    tag_base: u8,
) -> CoreResult<QuantWeight<HostMockBackend>> {
    let w_row_bytes = (in_dim as usize * bits as usize) / 8;
    let groups = (in_dim / group_size) as usize;
    let sb_row_bytes = groups * 2;

    let mut w_q = dev.alloc_buffer(out_dim as usize * w_row_bytes, Placement::Host)?;
    let mut scales = dev.alloc_buffer(out_dim as usize * sb_row_bytes, Placement::Host)?;
    let mut biases = dev.alloc_buffer(out_dim as usize * sb_row_bytes, Placement::Host)?;

    for r in 0..(out_dim as usize) {
        let w_val = tag_base.wrapping_add(r as u8);
        w_q.as_mut_bytes()?[r * w_row_bytes..(r + 1) * w_row_bytes].fill(w_val);
        scales.as_mut_bytes()?[r * sb_row_bytes..(r + 1) * sb_row_bytes]
            .fill(w_val.wrapping_add(0x40));
        biases.as_mut_bytes()?[r * sb_row_bytes..(r + 1) * sb_row_bytes]
            .fill(w_val.wrapping_add(0x80));
    }
    Ok(QuantWeight {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

// ===========================================================================
// Section A: UnifiedArenaBuilder & ArenaWeightSpan (12 tests)
// ===========================================================================

#[test]
fn arena_builder_empty_has_zero_bytes_and_min_16b_device_alloc() -> Result<(), Box<dyn Error>> {
    let builder = UnifiedArenaBuilder::new();
    assert_eq!(builder.total_bytes(), 0);
    let vec_out = builder.build_into_vec(None)?;
    assert!(vec_out.is_empty());

    let dev = HostMockBackend::new();
    let (buf, logical_bytes) = UnifiedArenaBuilder::new().build(&dev, None)?;
    assert_eq!(logical_bytes, 0);
    assert_eq!(buf.len_bytes(), 16);
    Ok(())
}

#[test]
fn arena_builder_aligns_every_entry_to_256_bytes_with_varied_sizes() -> Result<(), Box<dyn Error>> {
    let sizes = [1_usize, 17, 255, 256, 257, 512];
    let mut builder = UnifiedArenaBuilder::new();
    let mut spans = Vec::new();
    for (idx, &sz) in sizes.iter().enumerate() {
        let fill = (idx as u8) + 1;
        spans.push((fill, builder.push_owned_bytes(vec![fill; sz])?));
    }

    let expected_offsets = [0, 256, 512, 768, 1024, 1536];
    for ((_, span), &exp_off) in spans.iter().zip(&expected_offsets) {
        assert_eq!(span.offset, exp_off);
        assert_eq!(span.offset % ARENA_ALIGN, 0);
    }
    assert_eq!(builder.total_bytes(), 1536 + 512);

    let packed = builder.build_into_vec(None)?;
    assert_eq!(packed.len(), 1536 + 512);
    for (fill, span) in spans {
        assert!(
            packed[span.offset..span.offset + span.len_bytes]
                .iter()
                .all(|&b| b == fill)
        );
    }
    // Padding gap between entry 0 (1 byte at offset 0) and entry 1 (at offset 256) is zeroed.
    assert!(packed[1..256].iter().all(|&b| b == 0));
    Ok(())
}

#[test]
fn arena_builder_handles_zero_byte_owned_and_empty_tensor_list() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st_path = tmp.path().join("single.safetensors");
    write_safetensors_file(
        &st_path,
        &[("w", StDtype::U8, vec![4], vec![1, 2, 3, 4])],
        None,
    )?;
    let repo = SafetensorsRepo::open_file(&st_path)?;

    let mut builder = UnifiedArenaBuilder::new();
    let s0 = builder.push_owned_bytes(Vec::new())?;
    let s1 = builder.push_raw_tensors(&repo, &[])?;
    let s2 = builder.push_owned_bytes(vec![0xAB; 5])?;

    assert_eq!(
        s0,
        ArenaWeightSpan {
            offset: 0,
            len_bytes: 0
        }
    );
    assert_eq!(
        s1,
        ArenaWeightSpan {
            offset: 256,
            len_bytes: 0
        }
    );
    assert_eq!(
        s2,
        ArenaWeightSpan {
            offset: 512,
            len_bytes: 5
        }
    );

    let packed = builder.build_into_vec(Some(&repo))?;
    assert_eq!(&packed[512..517], &[0xAB; 5]);
    Ok(())
}

#[test]
fn arena_builder_packs_multi_shard_raw_tensors_and_concatenates() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let s0 = tmp.path().join("shard0.safetensors");
    let s1 = tmp.path().join("shard1.safetensors");
    write_safetensors_file(
        &s0,
        &[("a", StDtype::U8, vec![6], vec![10, 11, 12, 13, 14, 15])],
        None,
    )?;
    write_safetensors_file(
        &s1,
        &[("b", StDtype::U8, vec![4], vec![20, 21, 22, 23])],
        None,
    )?;
    let repo = SafetensorsRepo::open_files(&[s0, s1])?;

    let mut builder = UnifiedArenaBuilder::new();
    let span = builder.push_raw_tensors(&repo, &["a", "b"])?;
    assert_eq!(span.offset, 0);
    assert_eq!(span.len_bytes, 10);

    let packed = builder.build_into_vec(Some(&repo))?;
    assert_eq!(&packed[0..10], &[10, 11, 12, 13, 14, 15, 20, 21, 22, 23]);
    Ok(())
}

#[test]
fn arena_builder_converts_f16_bf16_f32_to_f16_accurately() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st = tmp.path().join("floats.safetensors");
    let f16_b: Vec<u8> = [f16::from_f32(1.25), f16::from_f32(-0.5)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bf16_b: Vec<u8> = [bf16::from_f32(3.5), bf16::from_f32(-7.0)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f32_b: Vec<u8> = [0.25_f32, -16.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    write_safetensors_file(
        &st,
        &[
            ("t_f16", StDtype::F16, vec![2], f16_b),
            ("t_bf16", StDtype::BF16, vec![2], bf16_b),
            ("t_f32", StDtype::F32, vec![2], f32_b),
        ],
        None,
    )?;
    let repo = SafetensorsRepo::open_file(&st)?;

    let mut builder = UnifiedArenaBuilder::new();
    let span = builder.push_tensors_as_f16(&repo, &["t_f16", "t_bf16", "t_f32"])?;
    assert_eq!(span.len_bytes, 6 * 2);

    let packed = builder.build_into_vec(Some(&repo))?;
    let vals: Vec<f32> = packed[span.offset..span.offset + span.len_bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f16::from_le_bytes(b).to_f32())
        .collect();
    assert_eq!(vals, vec![1.25, -0.5, 3.5, -7.0, 0.25, -16.0]);
    Ok(())
}

#[test]
fn arena_builder_rejects_f16_overflow_inf_and_nan() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st = tmp.path().join("bad_f16.safetensors");
    write_safetensors_file(
        &st,
        &[
            (
                "f32_overflow",
                StDtype::F32,
                vec![1],
                70_000.0_f32.to_le_bytes().to_vec(),
            ),
            (
                "f32_inf",
                StDtype::F32,
                vec![1],
                f32::INFINITY.to_le_bytes().to_vec(),
            ),
            (
                "f32_nan",
                StDtype::F32,
                vec![1],
                f32::NAN.to_le_bytes().to_vec(),
            ),
            (
                "bf16_overflow",
                StDtype::BF16,
                vec![1],
                bf16::from_f32(1.0e6).to_le_bytes().to_vec(),
            ),
        ],
        None,
    )?;
    let repo = SafetensorsRepo::open_file(&st)?;

    for name in ["f32_overflow", "f32_inf", "f32_nan", "bf16_overflow"] {
        let mut builder = UnifiedArenaBuilder::new();
        let _ = builder.push_tensors_as_f16(&repo, &[name])?;
        let res = builder.build_into_vec(Some(&repo));
        assert!(
            matches!(res, Err(BackendError::InvalidArgs { .. })),
            "expected FP16 overflow/NaN rejection for {name}, got {res:?}"
        );
    }
    Ok(())
}

#[test]
fn arena_builder_converts_bf16_f16_f32_f8e4m3_to_bf16() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st = tmp.path().join("to_bf16.safetensors");
    let bf16_b = bf16::from_f32(2.0).to_le_bytes().to_vec();
    let f16_b = f16::from_f32(-1.5).to_le_bytes().to_vec();
    let f32_b = 4.25_f32.to_le_bytes().to_vec();
    let fp8_b = vec![f32_to_f8e4m3(1.5), f32_to_f8e4m3(-2.0)]; // 2 bytes -> expands to 4 BF16 bytes
    write_safetensors_file(
        &st,
        &[
            ("b", StDtype::BF16, vec![1], bf16_b),
            ("h", StDtype::F16, vec![1], f16_b),
            ("f", StDtype::F32, vec![1], f32_b),
            ("q", StDtype::F8_E4M3, vec![2], fp8_b),
        ],
        None,
    )?;
    let repo = SafetensorsRepo::open_file(&st)?;

    let mut builder = UnifiedArenaBuilder::new();
    let span = builder.push_tensors_as_bf16(&repo, &["b", "h", "f", "q"])?;
    assert_eq!(span.len_bytes, 5 * 2);

    let packed = builder.build_into_vec(Some(&repo))?;
    let vals: Vec<f32> = packed[span.offset..span.offset + span.len_bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| bf16::from_le_bytes(pair).to_f32())
        .collect();
    assert_eq!(vals, vec![2.0, -1.5, 4.25, 1.5, -2.0]);
    Ok(())
}

#[test]
fn arena_builder_rejects_unsupported_dtypes_for_f16_and_bf16() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st = tmp.path().join("ints.safetensors");
    write_safetensors_file(
        &st,
        &[
            ("i32", StDtype::I32, vec![1], 7_i32.to_le_bytes().to_vec()),
            ("u8", StDtype::U8, vec![2], vec![1, 2]),
            ("fp8", StDtype::F8_E4M3, vec![1], vec![0x38]),
        ],
        None,
    )?;
    let repo = SafetensorsRepo::open_file(&st)?;

    let mut builder = UnifiedArenaBuilder::new();
    assert!(matches!(
        builder.push_tensors_as_f16(&repo, &["i32"]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        builder.push_tensors_as_f16(&repo, &["fp8"]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        builder.push_tensors_as_bf16(&repo, &["i32"]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        builder.push_tensors_as_bf16(&repo, &["u8"]),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn arena_builder_rejects_missing_tensor_name_in_all_push_methods() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st = tmp.path().join("one.safetensors");
    write_safetensors_file(&st, &[("present", StDtype::F32, vec![1], vec![0; 4])], None)?;
    let repo = SafetensorsRepo::open_file(&st)?;

    let mut builder = UnifiedArenaBuilder::new();
    assert!(matches!(
        builder.push_raw_tensors(&repo, &["absent"]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        builder.push_tensors_as_f16(&repo, &["absent"]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        builder.push_tensors_as_bf16(&repo, &["absent"]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert_eq!(builder.total_bytes(), 0);
    Ok(())
}

#[test]
fn arena_builder_rejects_missing_repo_when_pread_entries_exist() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st = tmp.path().join("one.safetensors");
    write_safetensors_file(&st, &[("w", StDtype::U8, vec![4], vec![1, 2, 3, 4])], None)?;
    let repo = SafetensorsRepo::open_file(&st)?;

    let mut builder = UnifiedArenaBuilder::new();
    let _ = builder.push_raw_tensors(&repo, &["w"])?;
    assert!(matches!(
        builder.build_into_vec(None),
        Err(BackendError::InvalidArgs { .. })
    ));

    let dev = HostMockBackend::new();
    let mut builder2 = UnifiedArenaBuilder::new();
    let _ = builder2.push_raw_tensors(&repo, &["w"])?;
    assert!(matches!(
        builder2.build(&dev, None),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn arena_builder_build_onto_device_buffer_and_span_view_bounds() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let mut builder = UnifiedArenaBuilder::new();
    let s0 = builder.push_owned_bytes(vec![0x11; 32])?;
    let s1 = builder.push_owned_bytes(vec![0x22; 48])?;

    let (buf, total) = builder.build(&dev, None)?;
    assert_eq!(total, 256 + 48);
    assert_eq!(buf.len_bytes(), total);

    let v0 = s0.view::<HostMockBackend>(&buf)?;
    let v1 = s1.view::<HostMockBackend>(&buf)?;
    assert_eq!(v0.len_bytes(), 32);
    assert_eq!(v1.len_bytes(), 48);

    let oob = ArenaWeightSpan {
        offset: total,
        len_bytes: 16,
    };
    assert!(matches!(
        oob.view::<HostMockBackend>(&buf),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn arena_builder_propagates_device_allocation_failure() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let mut builder = UnifiedArenaBuilder::new();
    let _ = builder.push_owned_bytes(vec![0xAA; 64])?;
    dev.arm_alloc_failure();
    assert!(matches!(
        builder.build(&dev, None),
        Err(BackendError::Allocation(_))
    ));
    Ok(())
}

// ===========================================================================
// Section B: QuantWeight, QuantView, MLX Affine Quantize/Dequantize (9 tests)
// ===========================================================================

#[test]
fn quant_affine_q4_and_q8_all_group_sizes_32_64_128_roundtrip() -> Result<(), Box<dyn Error>> {
    // 73 rows exercises the multi-threaded chunking path (out_dim > 64) and odd row counts.
    let shapes = [(1_usize, 128_usize), (5, 128), (73, 256)];
    for (out_dim, in_dim) in shapes {
        let (src_f32, src_bytes) = bf16_matrix_bytes(out_dim, in_dim, 0xCAFE_BABE_0001);
        for bits in [4_u32, 8] {
            for group_size in [32_u32, 64, 128] {
                let (packed, scales, biases) =
                    quantize_bf16_mlx_affine(&src_bytes, out_dim, in_dim, bits, group_size)?;
                assert_eq!(packed.len(), out_dim * in_dim * bits as usize / 8);
                assert_eq!(scales.len(), out_dim * (in_dim / group_size as usize));
                assert_eq!(biases.len(), out_dim * (in_dim / group_size as usize));

                let deq = dequantize_mlx_affine_f32(
                    &packed, &scales, &biases, out_dim, in_dim, bits, group_size,
                )?;
                let err = rmse_f32(&deq, &src_f32);
                let bound = if bits == 8 { 0.015 } else { 0.12 };
                assert!(
                    err < bound,
                    "shape=[{out_dim},{in_dim}] bits={bits} gs={group_size} rmse={err}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn quant_affine_rmse_strictly_monotonic_q8_better_than_q4_and_smaller_group()
-> Result<(), Box<dyn Error>> {
    let (out_dim, in_dim) = (32, 256);
    let (src_f32, src_bytes) = bf16_matrix_bytes(out_dim, in_dim, 0x9E37_79B9_7F4A_7C15);

    let run = |bits: u32, gs: u32| -> CoreResult<f64> {
        let (p, s, b) = quantize_bf16_mlx_affine(&src_bytes, out_dim, in_dim, bits, gs)?;
        let dq = dequantize_mlx_affine_f32(&p, &s, &b, out_dim, in_dim, bits, gs)?;
        Ok(rmse_f32(&dq, &src_f32))
    };

    let rmse_q4_gs128 = run(4, 128)?;
    let rmse_q4_gs64 = run(4, 64)?;
    let rmse_q4_gs32 = run(4, 32)?;
    let rmse_q8_gs64 = run(8, 64)?;

    assert!(rmse_q8_gs64 < rmse_q4_gs32, "Q8 should beat Q4");
    assert!(
        rmse_q4_gs32 < rmse_q4_gs64,
        "smaller group_size 32 should beat 64"
    );
    assert!(
        rmse_q4_gs64 <= rmse_q4_gs128,
        "group_size 64 should beat or match 128"
    );
    Ok(())
}

#[test]
fn quant_affine_constant_and_all_zero_groups_remain_finite() -> Result<(), Box<dyn Error>> {
    let in_dim = 32;
    let rows = [0.0_f32, 3.5, -2.25];
    let mut bytes = Vec::with_capacity(rows.len() * in_dim * 2);
    let mut expected = Vec::with_capacity(rows.len() * in_dim);
    for &val in &rows {
        let b = bf16::from_f32(val);
        for _ in 0..in_dim {
            expected.push(b.to_f32());
            bytes.extend_from_slice(&b.to_le_bytes());
        }
    }
    for bits in [4_u32, 8] {
        let (p, s, b) = quantize_bf16_mlx_affine(&bytes, rows.len(), in_dim, bits, 32)?;
        assert!(s.iter().all(|v| v.to_f32().is_finite()));
        assert!(b.iter().all(|v| v.to_f32().is_finite()));
        let dq = dequantize_mlx_affine_f32(&p, &s, &b, rows.len(), in_dim, bits, 32)?;
        for (&got, &want) in dq.iter().zip(&expected) {
            assert!(
                (got - want).abs() < 1e-2,
                "bits={bits} got={got} want={want}"
            );
        }
    }
    Ok(())
}

#[test]
fn quant_affine_rejects_unsupported_bits_2_3_5_6_and_invalid_group_sizes() {
    let dummy_bf16 = vec![0_u8; 64 * 2];
    for bad_bits in [0_u32, 1, 2, 3, 5, 6, 7, 16] {
        assert!(matches!(
            quantize_bf16_mlx_affine(&dummy_bf16, 1, 64, bad_bits, 32),
            Err(BackendError::InvalidArgs { .. })
        ));
        assert!(matches!(
            dequantize_mlx_affine_f32(&[], &[], &[], 1, 64, bad_bits, 32),
            Err(BackendError::InvalidArgs { .. })
        ));
    }
    for bad_gs in [0_u32, 16, 48, 96, 256] {
        assert!(matches!(
            quantize_bf16_mlx_affine(&dummy_bf16, 1, 64, 4, bad_gs),
            Err(BackendError::InvalidArgs { .. })
        ));
        assert!(matches!(
            dequantize_mlx_affine_f32(&[], &[], &[], 1, 64, 4, bad_gs),
            Err(BackendError::InvalidArgs { .. })
        ));
    }
}

#[test]
fn quant_affine_rejects_invalid_shapes_and_buffer_length_mismatches() {
    let valid_row = [0_u8; 64 * 2];
    assert!(matches!(
        quantize_bf16_mlx_affine(&[], 0, 64, 4, 32),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        quantize_bf16_mlx_affine(&[], 4, 0, 4, 32),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        quantize_bf16_mlx_affine(&[0_u8; 40 * 2], 1, 40, 4, 32),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        quantize_bf16_mlx_affine(&valid_row[..120], 1, 64, 4, 32),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Dequantize length mismatches on packed, scales, and biases independently.
    let packed = vec![0_u8; 32]; // 1 row * 64 cols * 4 bits / 8 = 32
    let scales = vec![bf16::ONE; 2];
    let biases = vec![bf16::ZERO; 2];
    assert!(matches!(
        dequantize_mlx_affine_f32(&packed[..31], &scales, &biases, 1, 64, 4, 32),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        dequantize_mlx_affine_f32(&packed, &scales[..1], &biases, 1, 64, 4, 32),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        dequantize_mlx_affine_f32(&packed, &scales, &biases[..1], 1, 64, 4, 32),
        Err(BackendError::InvalidArgs { .. })
    ));
}

#[test]
fn quant_weight_slice_rows_view_supports_2_3_4_5_6_8_bits_and_rejects_oob()
-> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    for bits in [2_u32, 3, 4, 5, 6, 8] {
        let qw = make_mock_quant_weight(&dev, 6, 64, bits, 32, 1)?;
        let expected_w_bytes = 6 * (64 * bits as usize) / 8;
        let expected_sb_bytes = 6 * 2 * 2;
        assert_eq!(qw.memory_bytes(), expected_w_bytes + expected_sb_bytes * 2);

        let full = qw.as_view();
        assert_eq!(full.out_dim, 6);
        assert_eq!(full.bits, bits);

        let sub = qw.slice_rows_view(3)?;
        assert_eq!(sub.out_dim, 3);
        assert_eq!(sub.w_q.len_bytes(), 3 * (64 * bits as usize) / 8);
        assert_eq!(sub.scales.len_bytes(), 3 * 4);
        assert_eq!(sub.biases.len_bytes(), 3 * 4);

        assert!(matches!(
            qw.slice_rows_view(0),
            Err(BackendError::InvalidArgs { .. })
        ));
        assert!(matches!(
            qw.slice_rows_view(7),
            Err(BackendError::InvalidArgs { .. })
        ));
    }

    // group_size == 0 must error cleanly instead of dividing by zero.
    let mut bad = make_mock_quant_weight(&dev, 2, 64, 4, 32, 0)?;
    bad.group_size = 0;
    assert!(matches!(
        bad.slice_rows_view(1),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn quant_weight_concat_rows_fuses_parts_and_rejects_mismatched_specs() -> Result<(), Box<dyn Error>>
{
    let dev = HostMockBackend::new();
    let p0 = make_mock_quant_weight(&dev, 2, 64, 4, 32, 0x10)?;
    let p1 = make_mock_quant_weight(&dev, 3, 64, 4, 32, 0x20)?;
    let p2 = make_mock_quant_weight(&dev, 1, 64, 4, 32, 0x30)?;

    let fused = QuantWeight::concat_rows(&dev, &[&p0, &p1, &p2])?;
    assert_eq!(fused.out_dim, 6);
    assert_eq!(fused.in_dim, 64);
    assert_eq!(fused.bits, 4);
    assert_eq!(fused.group_size, 32);
    assert_eq!(
        fused.memory_bytes(),
        p0.memory_bytes() + p1.memory_bytes() + p2.memory_bytes()
    );
    let w_bytes = fused.w_q.as_bytes()?;
    assert_eq!(w_bytes[0], 0x10);
    assert_eq!(w_bytes[2 * 32], 0x20);
    assert_eq!(w_bytes[5 * 32], 0x30);

    // Error paths: empty parts, mismatched in_dim, bits, group_size.
    assert!(matches!(
        QuantWeight::concat_rows(&dev, &[]),
        Err(BackendError::InvalidArgs { .. })
    ));
    let diff_in = make_mock_quant_weight(&dev, 2, 128, 4, 32, 0)?;
    let diff_bits = make_mock_quant_weight(&dev, 2, 64, 8, 32, 0)?;
    let diff_gs = make_mock_quant_weight(&dev, 2, 64, 4, 64, 0)?;
    for other in [&diff_in, &diff_bits, &diff_gs] {
        assert!(matches!(
            QuantWeight::concat_rows(&dev, &[&p0, other]),
            Err(BackendError::InvalidArgs { .. })
        ));
    }
    Ok(())
}

#[test]
fn quant_weight_compact_rows_reorders_duplicates_and_rejects_oob() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let qw = make_mock_quant_weight(&dev, 4, 64, 4, 32, 0x01)?;
    let compacted = qw.compact_rows(&dev, &[3, 0, 3, 1])?;
    assert_eq!(compacted.out_dim, 4);
    let w_row = 32_usize;
    let sb_row = 4_usize;
    let expected_tags = [0x04_u8, 0x01, 0x04, 0x02];
    for (idx, &tag) in expected_tags.iter().enumerate() {
        assert!(
            compacted.w_q.as_bytes()?[idx * w_row..(idx + 1) * w_row]
                .iter()
                .all(|&b| b == tag)
        );
        assert!(
            compacted.scales.as_bytes()?[idx * sb_row..(idx + 1) * sb_row]
                .iter()
                .all(|&b| b == tag.wrapping_add(0x40))
        );
        assert!(
            compacted.biases.as_bytes()?[idx * sb_row..(idx + 1) * sb_row]
                .iter()
                .all(|&b| b == tag.wrapping_add(0x80))
        );
    }

    assert!(matches!(
        qw.compact_rows(&dev, &[]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        qw.compact_rows(&dev, &[4]),
        Err(BackendError::InvalidArgs { .. })
    ));
    let mut bad_gs = make_mock_quant_weight(&dev, 2, 64, 4, 32, 0)?;
    bad_gs.group_size = 0;
    assert!(matches!(
        bad_gs.compact_rows(&dev, &[0]),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn quant_view_copy_clone_and_debug_preserve_metadata() -> Result<(), Box<dyn Error>> {
    fn assert_copy_clone<T: Copy + Clone>(v: T) -> T {
        v
    }
    let dev = HostMockBackend::new();
    let qw = make_mock_quant_weight(&dev, 3, 64, 6, 32, 0)?;
    let v1: QuantView<'_, HostMockBackend> = qw.as_view();
    let v2 = v1;
    let v3 = assert_copy_clone(v1);
    assert_eq!(v2.out_dim, 3);
    assert_eq!(v3.in_dim, 64);
    assert_eq!(v3.bits, 6);
    assert_eq!(v3.group_size, 32);
    let dbg_str = format!("{v1:?}");
    assert!(
        dbg_str.contains("QuantView") && dbg_str.contains("bits: 6"),
        "{dbg_str}"
    );
    Ok(())
}

// ===========================================================================
// Section C: OCP FP8 E4M3FN, Fp8Weight & DType (7 tests)
// ===========================================================================

#[test]
fn fp8_e4m3_subnormals_normals_boundary_and_signed_zero() {
    assert_eq!(f8e4m3_to_f32(0x00).to_bits(), 0.0_f32.to_bits());
    assert_eq!(f8e4m3_to_f32(0x80).to_bits(), (-0.0_f32).to_bits());
    assert_eq!(F8E4M3_MIN_SUBNORMAL, 1.0 / 512.0);
    assert_eq!(F8E4M3_MAX, 448.0);

    // All 7 positive and negative subnormals: m * 2^-9
    for m in 1_u8..=7 {
        let expected = f32::from(m) / 512.0;
        assert_eq!(f8e4m3_to_f32(m), expected);
        assert_eq!(f8e4m3_to_f32(0x80 | m), -expected);
        assert_eq!(f32_to_f8e4m3(expected), m);
        assert_eq!(f32_to_f8e4m3(-expected), 0x80 | m);
    }
    // Smallest normal 2^-6 = 0x08 and extremes ±448.0
    assert_eq!(f8e4m3_to_f32(0x08), 1.0 / 64.0);
    assert_eq!(f8e4m3_to_f32(0x7E), 448.0);
    assert_eq!(f8e4m3_to_f32(0xFE), -448.0);
    assert_eq!(f8e4m3_to_bf16(0x3C), bf16::from_f32(1.5));
    assert_eq!(f8e4m3_to_bf16(0xFE), bf16::from_f32(-448.0));
}

#[test]
fn fp8_e4m3_nan_infinity_and_saturation_semantics() {
    assert_eq!(f32_to_f8e4m3(f32::INFINITY), 0x7E);
    assert_eq!(f32_to_f8e4m3(f32::NEG_INFINITY), 0xFE);
    assert_eq!(f32_to_f8e4m3(448.0), 0x7E);
    assert_eq!(f32_to_f8e4m3(448.1), 0x7E);
    assert_eq!(f32_to_f8e4m3(1.0e20), 0x7E);
    assert_eq!(f32_to_f8e4m3(-448.0), 0xFE);
    assert_eq!(f32_to_f8e4m3(-1.0e20), 0xFE);

    // Near-max rounding must saturate at 0x7E and never overflow into 0x7F (NaN).
    assert_eq!(f32_to_f8e4m3(447.999), 0x7E);
    assert_eq!(f32_to_f8e4m3(-447.999), 0xFE);

    // Positive & negative NaN preserve sign bit into 0x7F / 0xFF.
    assert_eq!(f32_to_f8e4m3(f32::NAN), 0x7F);
    assert_eq!(f32_to_f8e4m3(-f32::NAN), 0xFF);
    assert!(f8e4m3_to_f32(0x7F).is_nan());
    assert!(f8e4m3_to_f32(0xFF).is_nan());
}

#[test]
fn fp8_e4m3_round_to_nearest_even_ties_and_subnormal_carry() {
    // Subnormal ties to even:
    // 0.5/512 -> ties to even 0 (0x00)
    assert_eq!(f32_to_f8e4m3(0.5 / 512.0), 0x00);
    // 1.5/512 -> ties to even 2 (0x02)
    assert_eq!(f32_to_f8e4m3(1.5 / 512.0), 0x02);
    // 2.5/512 -> ties to even 2 (0x02)
    assert_eq!(f32_to_f8e4m3(2.5 / 512.0), 0x02);
    // 3.5/512 -> ties to even 4 (0x04)
    assert_eq!(f32_to_f8e4m3(3.5 / 512.0), 0x04);
    // 7.5/512 -> carries cleanly into smallest normal 0x08 (8/512 = 2^-6)
    assert_eq!(f32_to_f8e4m3(7.5 / 512.0), 0x08);
    assert_eq!(f32_to_f8e4m3(-7.5 / 512.0), 0x88);

    // Normal ties to even between 2.0 (0x40), 2.25 (0x41), 2.5 (0x42):
    assert_eq!(f32_to_f8e4m3(2.125), 0x40);
    assert_eq!(f32_to_f8e4m3(2.375), 0x42);
}

#[test]
fn fp8_per_tensor_quantize_handles_empty_all_zero_and_non_finite_inputs() {
    let (q_empty, s_empty) = quantize_f32_to_f8e4m3_per_tensor(&[]);
    assert!(q_empty.is_empty());
    assert_eq!(s_empty, 1.0);
    assert!(dequantize_f8e4m3_to_f32(&q_empty, s_empty).is_empty());

    let (q_zero, s_zero) = quantize_f32_to_f8e4m3_per_tensor(&[0.0, -0.0, 0.0]);
    assert_eq!(q_zero, vec![0, 0, 0]);
    assert_eq!(s_zero, 1.0);

    // Non-finite elements are ignored when computing amax, so finite entries quantize cleanly.
    let mixed = [f32::NAN, f32::INFINITY, -2.0, 4.0];
    let (q_mix, s_mix) = quantize_f32_to_f8e4m3_per_tensor(&mixed);
    assert!(s_mix.is_finite() && s_mix > 0.0);
    let dq = dequantize_f8e4m3_to_f32(&q_mix, s_mix);
    assert!(dq[0].is_nan());
    assert!((dq[2] - (-2.0)).abs() < 0.05);
    assert!((dq[3] - 4.0).abs() < 0.05);
}

#[test]
fn fp8_weight_memory_bytes_with_and_without_bias_and_granularity() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let per_tensor = Fp8Weight::<HostMockBackend> {
        weight: dev.alloc_buffer(64 * 32, Placement::Device)?,
        weight_scale: dev.alloc_buffer(4, Placement::Device)?,
        weight_scale_scalar: Some(0.01),
        input_scale: Some(0.02),
        bias: None,
        out_features: 64,
        in_features: 32,
        granularity: Fp8ScaleGranularity::PerTensor,
    };
    assert_eq!(per_tensor.memory_bytes(), 64 * 32 + 4);
    assert_eq!(per_tensor.granularity, Fp8ScaleGranularity::PerTensor);

    let per_channel = Fp8Weight::<HostMockBackend> {
        weight: dev.alloc_buffer(64 * 32, Placement::Device)?,
        weight_scale: dev.alloc_buffer(64 * 4, Placement::Device)?,
        weight_scale_scalar: None,
        input_scale: None,
        bias: Some(dev.alloc_buffer(64 * 2, Placement::Device)?),
        out_features: 64,
        in_features: 32,
        granularity: Fp8ScaleGranularity::PerChannel,
    };
    assert_eq!(per_channel.memory_bytes(), 64 * 32 + 64 * 4 + 64 * 2);
    assert_ne!(per_tensor.granularity, per_channel.granularity);
    Ok(())
}

#[test]
fn dtype_byte_size_and_is_floating_exhaustive() {
    let table = [
        (DType::F32, 4_usize, true),
        (DType::F64, 8, true),
        (DType::BF16, 2, true),
        (DType::F16, 2, true),
        (DType::F8E4M3, 1, true),
        (DType::F8E5M2, 1, true),
        (DType::I8, 1, false),
        (DType::U8, 1, false),
        (DType::I32, 4, false),
        (DType::U32, 4, false),
        (DType::I64, 8, false),
        (DType::Bool, 1, false),
        (DType::Complex64, 8, false),
    ];
    for (dt, bytes, is_fp) in table {
        assert_eq!(dt.byte_size(), bytes, "{dt:?}");
        assert_eq!(dt.is_floating(), is_fp, "{dt:?}");
    }
}

#[test]
fn dtype_safetensors_bidirectional_roundtrip_and_unsupported_tags() {
    let representable = [
        DType::F32,
        DType::F64,
        DType::BF16,
        DType::F16,
        DType::F8E4M3,
        DType::F8E5M2,
        DType::I8,
        DType::U8,
        DType::I32,
        DType::U32,
        DType::I64,
        DType::Bool,
    ];
    for dt in representable {
        let Some(st) = dt.to_safetensors() else {
            panic!("expected safetensors mapping for {dt:?}");
        };
        assert_eq!(DType::from_safetensors(st), Some(dt));
    }
    assert_eq!(DType::Complex64.to_safetensors(), None);
    assert_eq!(DType::from_safetensors(StDtype::I16), None);
    assert_eq!(DType::from_safetensors(StDtype::U16), None);
    assert_eq!(DType::from_safetensors(StDtype::U64), None);
}

// ===========================================================================
// Section D: SafetensorsRepo & ShardTensorMeta (10 tests)
// ===========================================================================

#[test]
fn safetensors_repo_open_single_shard_dir_and_metadata() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let mut meta = HashMap::new();
    meta.insert("format".to_owned(), "pt".to_owned());
    meta.insert("model".to_owned(), "tensa-test".to_owned());
    write_safetensors_file(
        &tmp.path().join("model.safetensors"),
        &[
            (
                "w0",
                StDtype::F32,
                vec![2],
                [1.0_f32, -2.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            ("b0", StDtype::U8, vec![3], vec![7, 8, 9]),
        ],
        Some(meta),
    )?;

    let repo = SafetensorsRepo::open(tmp.path())?;
    assert_eq!(repo.len(), 2);
    assert!(!repo.is_empty());
    assert!(repo.contains("w0"));
    assert!(!repo.contains("nope"));
    assert_eq!(
        repo.metadata().get("format").and_then(|v| v.as_str()),
        Some("pt")
    );
    let Some(w0_meta) = repo.meta("w0") else {
        panic!("missing w0 meta");
    };
    assert_eq!(w0_meta.dtype_str(), "F32");
    assert_eq!(w0_meta.shape, vec![2]);
    assert_eq!(w0_meta.len_bytes, 8);

    let mut names: Vec<&str> = repo.tensor_names().collect();
    names.sort_unstable();
    assert_eq!(names, vec!["b0", "w0"]);

    let mut dst = [0_u8; 3];
    let b0_meta = repo.read_into("b0", &mut dst)?;
    assert_eq!(b0_meta.dtype_str(), "U8");
    assert_eq!(dst, [7, 8, 9]);
    Ok(())
}

#[test]
fn safetensors_repo_open_multi_shard_index_json_and_cross_shard_pread() -> Result<(), Box<dyn Error>>
{
    let tmp = TempDir::new()?;
    let mut m0 = HashMap::new();
    m0.insert("shard_a".to_owned(), "yes".to_owned());
    let mut m1 = HashMap::new();
    m1.insert("shard_b".to_owned(), "yes".to_owned());

    write_safetensors_file(
        &tmp.path().join("model-00001-of-00002.safetensors"),
        &[("layer.0.weight", StDtype::U8, vec![4], vec![1, 2, 3, 4])],
        Some(m0),
    )?;
    write_safetensors_file(
        &tmp.path().join("model-00002-of-00002.safetensors"),
        &[("layer.1.weight", StDtype::U8, vec![4], vec![5, 6, 7, 8])],
        Some(m1),
    )?;
    fs::write(
        tmp.path().join("model.safetensors.index.json"),
        r#"{
            "weight_map": {
                "layer.0.weight": "model-00001-of-00002.safetensors",
                "layer.1.weight": "model-00002-of-00002.safetensors"
            }
        }"#,
    )?;

    let repo = SafetensorsRepo::open(tmp.path())?;
    assert_eq!(repo.len(), 2);
    assert!(repo.metadata().contains_key("shard_a"));
    assert!(repo.metadata().contains_key("shard_b"));

    let (meta0, bytes0) = repo.read_vec("layer.0.weight")?;
    let (meta1, bytes1) = repo.read_vec("layer.1.weight")?;
    assert_ne!(meta0.shard_idx, meta1.shard_idx);
    assert_eq!(bytes0, vec![1, 2, 3, 4]);
    assert_eq!(bytes1, vec![5, 6, 7, 8]);

    // Direct `read_slice_at` sub-read inside shard 1.
    let mut mid = [0_u8; 2];
    repo.read_slice_at(meta1.shard_idx, (meta1.file_offset + 1) as u64, &mut mid)?;
    assert_eq!(mid, [6, 7]);
    Ok(())
}

#[test]
fn safetensors_repo_open_files_explicit_list_and_empty_rejection() -> Result<(), Box<dyn Error>> {
    assert!(matches!(
        SafetensorsRepo::open_files(&[]),
        Err(BackendError::InvalidArgs { .. })
    ));

    let tmp = TempDir::new()?;
    let p0 = tmp.path().join("a.safetensors");
    let p1 = tmp.path().join("b.safetensors");
    write_safetensors_file(
        &p0,
        &[("ta", StDtype::I64, vec![1], 99_i64.to_le_bytes().to_vec())],
        None,
    )?;
    write_safetensors_file(&p1, &[("tb", StDtype::BOOL, vec![2], vec![0, 1])], None)?;

    let repo = SafetensorsRepo::open_files(&[p0, p1])?;
    assert_eq!(repo.len(), 2);
    assert_eq!(repo.meta("ta").map(|m| m.dtype_str()), Some("I64"));
    assert_eq!(repo.meta("tb").map(|m| m.dtype_str()), Some("BOOL"));
    Ok(())
}

#[test]
fn safetensors_repo_load_f32_vec_and_scalar_across_all_float_dtypes() -> Result<(), Box<dyn Error>>
{
    let tmp = TempDir::new()?;
    let st = tmp.path().join("dtypes.safetensors");
    write_safetensors_file(
        &st,
        &[
            (
                "f32",
                StDtype::F32,
                vec![2],
                [1.25_f32, -2.5]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            (
                "bf16",
                StDtype::BF16,
                vec![2],
                [bf16::from_f32(3.0), bf16::from_f32(-4.0)]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            (
                "f16",
                StDtype::F16,
                vec![2],
                [f16::from_f32(0.5), f16::from_f32(-0.25)]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
            (
                "fp8",
                StDtype::F8_E4M3,
                vec![2],
                vec![f32_to_f8e4m3(1.5), f32_to_f8e4m3(-2.0)],
            ),
            (
                "scalar0d",
                StDtype::F32,
                vec![],
                0.125_f32.to_le_bytes().to_vec(),
            ),
            (
                "scalar1d",
                StDtype::F16,
                vec![1],
                f16::from_f32(2.5).to_le_bytes().to_vec(),
            ),
            (
                "int32",
                StDtype::I32,
                vec![1],
                42_i32.to_le_bytes().to_vec(),
            ),
        ],
        None,
    )?;
    let repo = SafetensorsRepo::open_file(&st)?;

    assert_eq!(repo.load_f32_vec("f32")?, vec![1.25, -2.5]);
    assert_eq!(repo.load_f32_vec("bf16")?, vec![3.0, -4.0]);
    assert_eq!(repo.load_f32_vec("f16")?, vec![0.5, -0.25]);
    assert_eq!(repo.load_f32_vec("fp8")?, vec![1.5, -2.0]);
    assert_eq!(repo.load_f32_scalar("scalar0d")?, 0.125);
    assert_eq!(repo.load_f32_scalar("scalar1d")?, 2.5);

    assert!(matches!(
        repo.load_f32_scalar("f32"),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        repo.load_f32_vec("int32"),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn safetensors_repo_load_buffer_and_concat_parallel_multi_thread() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let s0 = tmp.path().join("s0.safetensors");
    let s1 = tmp.path().join("s1.safetensors");

    let mut t0 = Vec::new();
    let mut t1 = Vec::new();
    let mut expected_concat = Vec::new();
    let mut names = Vec::new();
    for i in 0_u8..12 {
        let name = format!("t_{i:02}");
        let payload = vec![i + 1; 16];
        expected_concat.extend_from_slice(&payload);
        names.push(name);
        if i < 6 {
            t0.push((format!("t_{i:02}"), StDtype::U8, vec![16], payload));
        } else {
            t1.push((format!("t_{i:02}"), StDtype::U8, vec![16], payload));
        }
    }
    let refs0: Vec<(&str, StDtype, Vec<usize>, Vec<u8>)> = t0
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    let refs1: Vec<(&str, StDtype, Vec<usize>, Vec<u8>)> = t1
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_safetensors_file(&s0, &refs0, None)?;
    write_safetensors_file(&s1, &refs1, None)?;

    let repo = SafetensorsRepo::open_files(&[s0, s1])?;
    let dev = HostMockBackend::new();

    let (m, single_buf) = repo.load_buffer(&dev, "t_05")?;
    assert_eq!(m.len_bytes, 16);
    assert_eq!(single_buf.as_bytes()?, &[6_u8; 16]);

    // 12 tensors exercises the multi-threaded `std::thread::scope` path.
    let concat_buf = repo.load_concat_parallel(&dev, &names)?;
    assert_eq!(concat_buf.as_bytes()?, expected_concat.as_slice());

    // 1 tensor exercises the single-threaded fast path; 0 tensors yields empty buffer.
    let one_buf = repo.load_concat_parallel(&dev, &[names[0].clone()])?;
    assert_eq!(one_buf.as_bytes()?, &[1_u8; 16]);
    let empty_buf = repo.load_concat_parallel(&dev, &[])?;
    assert!(empty_buf.is_empty());
    Ok(())
}

#[test]
fn safetensors_repo_rejects_corrupt_header_len_zero_and_oversized() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;

    // Header length == 0
    let zero_hdr = tmp.path().join("zero.safetensors");
    fs::write(&zero_hdr, 0_u64.to_le_bytes())?;
    assert!(matches!(
        SafetensorsRepo::open_file(&zero_hdr),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Header length > 256 MiB cap
    let huge_hdr = tmp.path().join("huge.safetensors");
    fs::write(&huge_hdr, (300_u64 * 1024 * 1024).to_le_bytes())?;
    assert!(matches!(
        SafetensorsRepo::open_file(&huge_hdr),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Header length exceeds actual file length
    let past_eof = tmp.path().join("past_eof.safetensors");
    let mut bytes = 1024_u64.to_le_bytes().to_vec();
    bytes.extend_from_slice(b"{}");
    fs::write(&past_eof, bytes)?;
    assert!(matches!(
        SafetensorsRepo::open_file(&past_eof),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn safetensors_repo_rejects_truncated_payload_and_inverted_offsets() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;

    // Truncated payload: header claims [0, 100] but file has only 10 payload bytes.
    let trunc = tmp.path().join("truncated.safetensors");
    let hdr = br#"{"w":{"dtype":"U8","shape":[100],"data_offsets":[0,100]}}"#;
    let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(hdr);
    raw.extend_from_slice(&[0_u8; 10]);
    fs::write(&trunc, raw)?;
    assert!(matches!(
        SafetensorsRepo::open_file(&trunc),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Inverted data_offsets: end < start.
    let inv = tmp.path().join("inverted.safetensors");
    let hdr2 = br#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[8,4]}}"#;
    let mut raw2 = (hdr2.len() as u64).to_le_bytes().to_vec();
    raw2.extend_from_slice(hdr2);
    raw2.extend_from_slice(&[0_u8; 16]);
    fs::write(&inv, raw2)?;
    assert!(matches!(
        SafetensorsRepo::open_file(&inv),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn safetensors_repo_rejects_malformed_json_header_index_and_empty_dir() -> Result<(), Box<dyn Error>>
{
    let tmp = TempDir::new()?;

    // Empty directory (neither index.json nor model.safetensors)
    let empty_dir = tmp.path().join("empty");
    fs::create_dir_all(&empty_dir)?;
    assert!(matches!(
        SafetensorsRepo::open(&empty_dir),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Malformed index JSON
    let bad_idx_dir = tmp.path().join("bad_idx");
    fs::create_dir_all(&bad_idx_dir)?;
    fs::write(
        bad_idx_dir.join("model.safetensors.index.json"),
        "{not json",
    )?;
    assert!(matches!(
        SafetensorsRepo::open(&bad_idx_dir),
        Err(BackendError::InvalidArgs { .. })
    ));

    // Malformed tensor header JSON inside safetensors file
    let bad_hdr = tmp.path().join("bad_hdr.safetensors");
    let garbage = b"{not-valid-json";
    let mut raw = (garbage.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(garbage);
    fs::write(&bad_hdr, raw)?;
    assert!(matches!(
        SafetensorsRepo::open_file(&bad_hdr),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn safetensors_repo_rejects_missing_tensor_wrong_dst_len_and_bad_shard_idx()
-> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let st = tmp.path().join("valid.safetensors");
    write_safetensors_file(&st, &[("w", StDtype::U8, vec![4], vec![1, 2, 3, 4])], None)?;
    let repo = SafetensorsRepo::open_file(&st)?;
    let dev = HostMockBackend::new();

    let mut wrong_dst = [0_u8; 2];
    assert!(matches!(
        repo.read_into("w", &mut wrong_dst),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        repo.read_into("missing", &mut wrong_dst),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        repo.read_vec("missing"),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        repo.load_buffer(&dev, "missing"),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        repo.load_concat_parallel(&dev, &["missing".to_owned()]),
        Err(BackendError::InvalidArgs { .. })
    ));
    let mut slice_buf = [0_u8; 4];
    assert!(matches!(
        repo.read_slice_at(99, 0, &mut slice_buf),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn safetensors_repo_rejects_missing_traversal_shard_in_index() -> Result<(), Box<dyn Error>> {
    let tmp = TempDir::new()?;
    let model_dir = tmp.path().join("model");
    fs::create_dir_all(&model_dir)?;
    fs::write(
        model_dir.join("model.safetensors.index.json"),
        r#"{
            "weight_map": {
                "evil": "../../nonexistent_outside_shard.safetensors"
            }
        }"#,
    )?;
    assert!(matches!(
        SafetensorsRepo::open(&model_dir),
        Err(BackendError::InvalidArgs {
            kernel: "SafetensorsRepo::open",
            ..
        })
    ));
    Ok(())
}

// ===========================================================================
// Section E: ScratchArena, ModelRuntime, AtomicScratchArena, SharedBuffer (7 tests)
// ===========================================================================

#[test]
fn scratch_arena_alignment_checkpoint_rewind_reset_and_peak() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let mut arena = ScratchArena::new(&dev, 1024, Placement::DeviceUntracked)?;
    assert_eq!(arena.capacity_bytes(), 1024);
    assert_eq!(arena.used_bytes(), 0);

    let s0 = arena.reserve(1)?;
    assert_eq!(s0.offset, 0);
    assert_eq!(s0.len_bytes, 1);
    let mark = arena.checkpoint();
    assert_eq!(mark, ARENA_ALIGN);

    let s1 = arena.reserve(300)?;
    assert_eq!(s1.offset, ARENA_ALIGN);
    assert_eq!(arena.used_bytes(), ARENA_ALIGN * 3); // 256 + 512

    // Rewinding aliases memory while preserving peak watermark.
    arena.rewind_to(mark);
    assert_eq!(arena.used_bytes(), ARENA_ALIGN * 3);
    let s2 = arena.reserve(64)?;
    assert_eq!(s2.offset, s1.offset);
    let view = arena.view(s2)?;
    assert_eq!(view.len_bytes(), 64);

    // Reset zeroes both cursor and peak.
    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    let s3 = arena.reserve(32)?;
    assert_eq!(s3.offset, 0);
    assert_eq!(arena.buffer().len_bytes(), 1024);
    Ok(())
}

#[test]
fn scratch_arena_exhaustion_and_capacity_overflow() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    // Capacity < ARENA_ALIGN is rounded up to ARENA_ALIGN (256).
    let mut small = ScratchArena::new(&dev, 1, Placement::Device)?;
    assert_eq!(small.capacity_bytes(), ARENA_ALIGN);
    let _ = small.reserve(256)?;
    assert!(matches!(small.reserve(1), Err(BackendError::Allocation(_))));
    assert!(matches!(
        small.reserve(usize::MAX),
        Err(BackendError::Allocation(_))
    ));
    assert!(matches!(
        ScratchArena::new(&dev, usize::MAX, Placement::Device),
        Err(BackendError::Allocation(_))
    ));
    Ok(())
}

#[test]
fn atomic_scratch_arena_alloc_mark_restore_reset_and_overflow() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let arena = AtomicScratchArena::new_on_backend(&dev, 1024)?;
    assert_eq!(arena.capacity(), 1024);
    assert_eq!(arena.used_bytes(), 0);

    let s_f32 = arena.alloc_f32(16)?; // 64B at 0
    assert_eq!(s_f32.offset(), 0);
    assert_eq!(s_f32.len(), 64);

    let mark = arena.mark();
    let s_f16 = arena.alloc_f16(8)?; // 16B at 256
    assert_eq!(s_f16.offset(), 256);
    assert_eq!(s_f16.byte_len(), 16);

    let s_u64 = arena.alloc_elems::<u64>(4)?; // 32B at 512
    assert_eq!(s_u64.offset(), 512);
    assert_eq!(s_u64.len(), 32);

    arena.restore(mark);
    let aliased = arena.alloc_slice(48)?;
    assert_eq!(aliased.offset(), 256);

    // Overflow and oversized element counts fail cleanly.
    assert!(matches!(
        arena.alloc(2048),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        arena.alloc_f32(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        arena.alloc_f16(usize::MAX),
        Err(BackendError::InvalidArgs { .. })
    ));

    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    let manual = arena.slice(16, 32)?;
    assert_eq!(manual.offset(), 16);
    assert_eq!(manual.len(), 32);
    Ok(())
}

#[test]
fn shared_buffer_write_zero_copy_from_and_bounds_rejection() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let mut dst =
        SharedBuffer::<HostMockBackend>::from_inner(dev.alloc_zeroed_buffer(32, Placement::Host)?);
    let mut src =
        SharedBuffer::<HostMockBackend>::from_inner(dev.alloc_zeroed_buffer(16, Placement::Host)?);
    src.write_bytes(0, &[1, 2, 3, 4, 5, 6, 7, 8])?;

    dst.copy_from(4, &src, 2, 6)?;
    assert_eq!(&dst.inner().as_bytes()?[4..10], &[3, 4, 5, 6, 7, 8]);

    dst.zero_range(6, 2)?;
    assert_eq!(&dst.inner().as_bytes()?[4..10], &[3, 4, 0, 0, 7, 8]);

    let sub = dst.subslice(4, 6)?;
    assert_eq!(sub.offset(), 4);
    assert_eq!(sub.len(), 6);

    assert!(matches!(
        dst.write_bytes(30, &[1, 2, 3]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        dst.zero_range(usize::MAX, 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        dst.copy_from(0, &src, 12, 8),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn buffer_slice_from_offset_subslice_and_overflow_rejection() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let buf =
        SharedBuffer::<HostMockBackend>::from_inner(dev.alloc_zeroed_buffer(64, Placement::Host)?);
    let whole = BufferSlice::whole(&buf);
    assert_eq!(whole.offset(), 0);
    assert_eq!(whole.len(), 64);
    assert!(!whole.is_empty());

    let tail = BufferSlice::from_offset(&buf, 48)?;
    assert_eq!(tail.offset(), 48);
    assert_eq!(tail.len(), 16);

    let nested = tail.subslice(4, 8)?;
    assert_eq!(nested.offset(), 52);
    assert_eq!(nested.len(), 8);

    let empty = tail.subslice(16, 0)?;
    assert!(empty.is_empty());

    assert!(matches!(
        BufferSlice::new(&buf, 60, 8),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        BufferSlice::from_offset(&buf, 65),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        nested.subslice(usize::MAX, 1),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

#[test]
fn model_runtime_residency_builder_and_scoped_batch_lifecycle() -> Result<(), Box<dyn Error>> {
    let shared = Arc::new(HostMockBackend::new());
    let rt = ModelRuntime::new(Arc::clone(&shared), HostMockLibrary { bytes: 4096 });
    assert_eq!(rt.device_name(), "HostMock-CPU");
    assert_eq!(rt.recommended_max_working_set_mib(), 512);
    assert_eq!(rt.library_bytes(), 4096);

    let k = rt.pipeline("rmsnorm")?;
    assert_eq!(k, "rmsnorm");
    assert!(matches!(
        rt.pipeline("missing"),
        Err(BackendError::Pipeline { .. })
    ));

    let b_host = rt.buffer_from_bytes(&[1, 2, 3, 4])?;
    assert_eq!(b_host.byte_len(), 16); // min 16B
    let b_dev = rt.alloc_device_buffer(64)?;
    let b_zero = rt.alloc_zeroed_device_buffer(32)?;
    assert_eq!(b_dev.byte_len(), 64);
    assert_eq!(b_zero.byte_len(), 32);

    let mut res = rt.new_residency_set(4);
    res.add_buffer(&b_host);
    res.add_buffer(&b_dev);
    assert_eq!(res.total_bytes(), 80);
    assert_eq!(res.total_mib(), 0);
    res.commit();
    res.commit_and_request(); // idempotent
    res.end_residency();

    let batch = rt.begin_batch()?;
    batch.set_pipeline(&k);
    batch.set_buffer(0, &b_host, 0);
    batch.set_slice(1, b_host.as_slice());
    batch.set_bytes(2, &42_u32);
    batch.dispatch_threads((16, 1, 1), (8, 1, 1));
    batch.memory_barrier();
    batch.dispatch_threadgroups((2, 1, 1), (8, 1, 1));
    batch.commit_and_wait()?;

    let async_batch = rt.begin_unretained_batch()?;
    async_batch.commit_async().wait()?;
    Ok(())
}

#[test]
fn backend_default_byte_transfer_and_fill_helpers() -> Result<(), Box<dyn Error>> {
    let dev = HostMockBackend::new();
    let mut buf = dev.alloc_buffer(16, Placement::Host)?;

    dev.zero_buffer(&mut buf)?;
    assert_eq!(buf.as_bytes()?, &[0_u8; 16]);

    dev.fill_u32_buffer(&mut buf, 0x1122_3344)?;
    let expected_word = 0x1122_3344_u32.to_ne_bytes();
    assert_eq!(&buf.as_bytes()?[0..4], &expected_word);
    assert_eq!(&buf.as_bytes()?[12..16], &expected_word);

    dev.write_device_bytes_at(&mut buf, 4, &[0xAA, 0xBB, 0xCC, 0xDD])?;
    let mut out = [0_u8; 4];
    dev.read_device_bytes_at(&buf, 4, &mut out)?;
    assert_eq!(out, [0xAA, 0xBB, 0xCC, 0xDD]);

    // Empty transfer is a no-op; OOB and overflow return InvalidArgs.
    dev.write_device_bytes_at(&mut buf, 16, &[])?;
    dev.read_device_bytes_at(&buf, 16, &mut [])?;
    assert!(matches!(
        dev.write_device_bytes_at(&mut buf, 14, &[1, 2, 3]),
        Err(BackendError::InvalidArgs { .. })
    ));
    assert!(matches!(
        dev.read_device_bytes_at(&buf, usize::MAX, &mut out),
        Err(BackendError::InvalidArgs { .. })
    ));
    Ok(())
}

// ===========================================================================
// Section F: Domain Types, Tiers, Lifecycle & BackendError (10 tests)
// ===========================================================================

#[test]
fn domain_types_scalar_validation_and_serde_reject_invalid_values() -> Result<(), Box<dyn Error>> {
    // LearningRate: strictly positive finite
    assert_eq!(LearningRate::try_from(1e-4)?.get(), 1e-4);
    for bad in [
        0.0_f32,
        -0.0,
        -1e-6,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(matches!(
            LearningRate::new(bad),
            Err(DomainValidationError::OutOfRange {
                name: "LearningRate",
                ..
            })
        ));
    }

    // WeightDecay: finite >= 0.0
    assert_eq!(WeightDecay::ZERO.get(), 0.0);
    assert_eq!(WeightDecay::try_from(0.05)?.get(), 0.05);
    assert!(WeightDecay::new(-1e-9).is_err());
    assert!(WeightDecay::new(f32::INFINITY).is_err());

    // Epsilon: strictly positive finite
    assert_eq!(Epsilon::DEFAULT_NORM.get(), 1e-5);
    assert_eq!(Epsilon::DEFAULT_OPTIM.get(), 1e-8);
    assert!(Epsilon::new(0.0).is_err());
    assert!(Epsilon::new(f32::NAN).is_err());

    // Probability: half-open [0.0, 1.0)
    assert_eq!(Probability::ZERO.get(), 0.0);
    assert_eq!(Probability::new(0.5)?.get(), 0.5);
    assert!(Probability::new(1.0).is_err());
    assert!(Probability::new(-0.01).is_err());

    // Serde roundtrip + boundary rejection
    let eps_json = serde_json::to_string(&Epsilon::DEFAULT_NORM)?;
    let eps_back: Epsilon = serde_json::from_str(&eps_json)?;
    assert_eq!(eps_back, Epsilon::DEFAULT_NORM);
    assert!(serde_json::from_str::<Probability>("1.0").is_err());
    assert!(serde_json::from_str::<WeightDecay>("-0.5").is_err());
    assert!(serde_json::from_str::<Epsilon>("0.0").is_err());
    Ok(())
}

#[test]
fn domain_types_axis_nonzero_dim_step_count_seed_and_train_phase() -> Result<(), Box<dyn Error>> {
    assert_eq!(Axis::from(-1).resolve(3)?, 2);
    assert_eq!(Axis(-3).resolve(3)?, 0);
    assert_eq!(Axis(2).resolve(3)?, 2);
    assert!(Axis(3).resolve(3).is_err());
    assert!(Axis(-4).resolve(3).is_err());
    assert!(Axis(0).resolve(0).is_err());

    assert!(NonZeroDim::try_from(0).is_err());
    assert_eq!(NonZeroDim::try_from(64)?.get(), 64);

    let mut step = StepCount(0);
    assert_eq!(step.next_step(), StepCount(1));
    assert_eq!(step.get(), 1);
    let mut max_step = StepCount(u64::MAX);
    assert_eq!(max_step.next_step(), StepCount(u64::MAX));

    let seed = Seed(12345);
    assert_eq!(seed.0, 12345);

    assert!(TrainPhase::default().is_train());
    assert!(!TrainPhase::Eval.is_train());
    assert_eq!(serde_json::to_string(&TrainPhase::Train)?, "\"train\"");
    assert_eq!(serde_json::to_string(&TrainPhase::Eval)?, "\"eval\"");
    assert_eq!(
        serde_json::from_str::<TrainPhase>("\"eval\"")?,
        TrainPhase::Eval
    );
    Ok(())
}

#[test]
fn byte_size_units_alignment_and_display_formatting() {
    assert_eq!(ByteSize::ZERO.bytes(), 0);
    assert_eq!(ByteSize::from_mib(4).bytes(), 4 * 1024 * 1024);
    assert_eq!(ByteSize::from_gib(2).bytes(), 2 * 1024 * 1024 * 1024);
    assert_eq!(ByteSize::from_gib(usize::MAX), ByteSize(usize::MAX));

    assert_eq!(ByteSize(0).align_up(256), ByteSize(0));
    assert_eq!(ByteSize(1).align_up(256), ByteSize(256));
    assert_eq!(ByteSize(256).align_up(256), ByteSize(256));
    assert_eq!(ByteSize(13).align_up(0), ByteSize(13));
    assert_eq!(ByteSize(13).align_up(1), ByteSize(13));
    assert_eq!(ByteSize(10).align_up(7), ByteSize(14));

    assert_eq!(format!("{}", ByteSize(512)), "512 B");
    assert_eq!(format!("{}", ByteSize::from_mib(2)), "2.00 MiB");
    assert_eq!(format!("{}", ByteSize::from_gib(3)), "3.00 GiB");
}

#[test]
fn metal_tier_ordering_and_as_str_labels() {
    assert!(MetalTier::Metal2 < MetalTier::Metal3);
    assert!(MetalTier::Metal3 < MetalTier::Metal4);
    assert!(MetalTier::Metal4 < MetalTier::Metal41);

    assert_eq!(MetalTier::Metal2.as_str(), "metal2");
    assert_eq!(MetalTier::Metal3.as_str(), "metal3");
    assert_eq!(MetalTier::Metal4.as_str(), "metal4");
    assert_eq!(MetalTier::Metal41.as_str(), "metal4.1");
}

#[test]
fn tiered_metallib_single_and_multi_tier_resolution() {
    const BASE: &[u8] = b"MTLB-3";
    const M2: &[u8] = b"MTLB-2";
    const M4: &[u8] = b"MTLB-4";
    const M41: &[u8] = b"MTLB-41";

    let single = TieredMetallib::single("solo", BASE);
    assert_eq!(single.name, "solo");
    assert_eq!(single.metal2, None);
    assert_eq!(single.metal3, BASE);
    assert_eq!(single.metal4, None);
    assert_eq!(single.metal41, None);

    let full = TieredMetallib {
        name: "full",
        metal2: Some(M2),
        metal3: BASE,
        metal4: Some(M4),
        metal41: Some(M41),
    };
    let resolve = |tier: MetalTier| -> &'static [u8] {
        match tier {
            MetalTier::Metal41 => full.metal41.or(full.metal4).unwrap_or(full.metal3),
            MetalTier::Metal4 => full.metal4.unwrap_or(full.metal3),
            MetalTier::Metal3 => full.metal3,
            MetalTier::Metal2 => full.metal2.unwrap_or(full.metal3),
        }
    };
    assert_eq!(resolve(MetalTier::Metal2), M2);
    assert_eq!(resolve(MetalTier::Metal3), BASE);
    assert_eq!(resolve(MetalTier::Metal4), M4);
    assert_eq!(resolve(MetalTier::Metal41), M41);
}

#[test]
fn cuda_source_bundle_translation_unit_line_markers_and_empty_prelude() {
    const BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "core_test.cu",
        prelude_name: "hdr.cuh",
        prelude: "typedef int i32;\n",
        sources: &[
            (
                "one.cu",
                "  #include \"hdr.cuh\"  \n#include <stdint.h>\nint a;\n",
            ),
            ("two.cu", "#include \"hdr.cuh\"\nint b;\n"),
        ],
    };
    let tu = BUNDLE.translation_unit();
    assert!(!tu.contains("#include \"hdr.cuh\""));
    assert!(tu.contains("#include <stdint.h>"));
    assert!(tu.contains("#line 1 \"hdr.cuh\""));
    assert!(tu.contains("#line 1 \"one.cu\""));
    assert!(tu.contains("#line 1 \"two.cu\""));
    assert_eq!(
        BUNDLE.source_bytes(),
        BUNDLE.prelude.len() + BUNDLE.sources[0].1.len() + BUNDLE.sources[1].1.len()
    );
}

#[test]
fn live_resource_snapshot_reclaimed_and_hit_rate_pct() -> Result<(), Box<dyn Error>> {
    let empty = LiveResourceSnapshot::default();
    assert!(empty.is_fully_reclaimed());
    assert_eq!(empty.hit_rate_pct(), 0.0);

    let live_only = LiveResourceSnapshot {
        live_bytes: ByteSize(1024),
        peak_live_bytes: ByteSize(2048),
        cached_bytes: ByteSize::ZERO,
        cache_hits: 3,
        cache_misses: 1,
    };
    assert!(!live_only.is_fully_reclaimed());
    assert!((live_only.hit_rate_pct() - 75.0).abs() < 1e-12);

    let cached_only = LiveResourceSnapshot {
        live_bytes: ByteSize::ZERO,
        cached_bytes: ByteSize(512),
        cache_hits: u64::MAX,
        cache_misses: 10,
        ..Default::default()
    };
    assert!(!cached_only.is_fully_reclaimed());
    assert!((cached_only.hit_rate_pct() - 100.0).abs() < 1e-9);

    let json = serde_json::to_string(&live_only)?;
    assert!(
        json.contains("\"liveBytes\"") && json.contains("\"cacheHits\""),
        "{json}"
    );
    let decoded: LiveResourceSnapshot = serde_json::from_str(&json)?;
    assert_eq!(decoded, live_only);
    Ok(())
}

#[test]
fn lifecycle_state_transition_matrix_exhaustive() {
    use LifecycleState::{Cancelled, Checkpointed, Closed, Initialized, Running};

    let all = [Initialized, Running, Checkpointed, Cancelled, Closed];
    for from in all {
        for to in all {
            let expected = matches!(
                (from, to),
                (Initialized, Running | Cancelled | Closed)
                    | (Running, Checkpointed | Cancelled | Closed)
                    | (Checkpointed, Running | Cancelled | Closed)
                    | (Cancelled, Closed)
            );
            assert_eq!(
                from.can_transition_to(to),
                expected,
                "transition {from:?} -> {to:?}"
            );
        }
    }
}

#[test]
fn resource_lifecycle_trait_six_stage_closure_contract() -> Result<(), Box<dyn Error>> {
    #[derive(Debug)]
    struct DummyManager {
        pending: AtomicUsize,
        cached: AtomicUsize,
        live: AtomicUsize,
    }

    impl ResourceLifecycle for DummyManager {
        type Error = BackendError;

        fn flush_pending(&self) -> CoreResult<()> {
            self.pending.store(0, Ordering::SeqCst);
            Ok(())
        }

        fn reclaim_idle(&self) -> CoreResult<()> {
            self.flush_pending()?;
            self.cached.store(0, Ordering::SeqCst);
            Ok(())
        }

        fn resource_snapshot(&self) -> LiveResourceSnapshot {
            LiveResourceSnapshot {
                live_bytes: ByteSize(self.live.load(Ordering::SeqCst)),
                peak_live_bytes: ByteSize(4096),
                cached_bytes: ByteSize(self.cached.load(Ordering::SeqCst)),
                cache_hits: 5,
                cache_misses: 5,
            }
        }
    }

    let mgr = DummyManager {
        pending: AtomicUsize::new(3),
        cached: AtomicUsize::new(2048),
        live: AtomicUsize::new(1024),
    };
    assert!(!mgr.resource_snapshot().is_fully_reclaimed());
    mgr.live.store(0, Ordering::SeqCst);
    assert!(!mgr.resource_snapshot().is_fully_reclaimed());
    mgr.reclaim_idle()?;
    assert_eq!(mgr.pending.load(Ordering::SeqCst), 0);
    assert!(mgr.resource_snapshot().is_fully_reclaimed());
    Ok(())
}

#[test]
fn backend_error_display_matching_and_io_from_conversion() {
    let io_err: BackendError = std::io::Error::new(std::io::ErrorKind::NotFound, "gone").into();
    assert!(matches!(io_err, BackendError::Io(_)));
    assert!(io_err.to_string().contains("gone"));

    let cases = [
        (BackendError::NoDevice, "no GPU device"),
        (BackendError::CreationFailed("queue".into()), "queue"),
        (
            BackendError::Pipeline {
                name: "k_add".into(),
                reason: "missing".into(),
            },
            "k_add",
        ),
        (BackendError::Allocation("oom".into()), "oom"),
        (
            BackendError::InvalidArgs {
                kernel: "gemm",
                reason: "bad k".into(),
            },
            "gemm",
        ),
        (BackendError::Execution("timeout".into()), "timeout"),
    ];
    for (err, needle) in cases {
        let s = err.to_string();
        assert!(s.contains(needle), "expected '{needle}' in '{s}'");
        let _as_std_err: &dyn Error = &err;
    }
}

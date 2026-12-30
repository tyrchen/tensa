//! Managed Metal GPU buffers implementing [`DeviceBuffer`] and lightweight zero-allocation
//! [`BufferView`] slices implementing [`DeviceView`] (`clade:DES-398` Phase M0, `clade:DES-439`).

use std::{
    ffi::c_void,
    fmt,
    fs::File,
    marker::PhantomData,
    path::Path,
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use block2::RcBlock;
use memmap2::MmapOptions;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResource, MTLResourceOptions, MTLStorageMode};
use tensa_core::{
    BackendError, DeviceBuffer, DeviceView, MemoryPolicy, Placement, PodElement, Result,
};

use crate::{
    context::MetalContext,
    memory::{host_page_size, sample_macos_memory_telemetry},
    mtl4::{Mtl4ResidencyTracker, Mtl4TrackedAllocation},
};

/// Maps a backend-neutral [`Placement`] onto Metal resource options:
/// - [`Placement::Host`] -> `StorageModeShared` (unified CPU+GPU memory, zero-copy host access).
/// - [`Placement::Device`] -> `StorageModePrivate` (highest hardware compression and bandwidth).
/// - [`Placement::DeviceUntracked`] -> `StorageModePrivate | HazardTrackingModeUntracked`
///   (`clade:RFC-69`): disables Metal's coarse whole-buffer hazard tracking so independent
///   dispatches writing disjoint arena slots overlap inside a `MTLDispatchType::Concurrent` encoder
///   ordered by explicit `memoryBarrierWithScope(Buffers)`.
const fn mtl_options(placement: Placement) -> MTLResourceOptions {
    match placement {
        Placement::Host => MTLResourceOptions::StorageModeShared,
        Placement::Device => MTLResourceOptions::StorageModePrivate,
        Placement::DeviceUntracked => MTLResourceOptions::StorageModePrivate
            .union(MTLResourceOptions::HazardTrackingModeUntracked),
    }
}

/// Owned Metal GPU memory buffer.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    base_offset: usize,
    len_bytes: usize,
    placement: Placement,
    read_only: bool,
    mtl4_tracked: Option<Arc<Mtl4TrackedAllocation>>,
}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("base_offset", &self.base_offset)
            .field("len_bytes", &self.len_bytes)
            .field("placement", &self.placement)
            .field("read_only", &self.read_only)
            .finish()
    }
}

// SAFETY: `MTLBuffer` on Apple Silicon is thread-safe for concurrent GPU reads; mutable host
// slices require `&mut self` (or exclusive synchronization via GPU completion barriers).
#[allow(unsafe_code)]
unsafe impl Send for MetalBuffer {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    /// Allocates an uninitialized (or zeroed by Metal) GPU buffer of `len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Allocation`] if Metal refuses the allocation.
    pub(crate) fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        len_bytes: usize,
        placement: Placement,
        mtl4_tracker: Option<&Arc<Mtl4ResidencyTracker>>,
    ) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        let policy = MemoryPolicy::default();
        if (alloc_len as u64) >= policy.large_alloc_guard_bytes
            && let Some(telemetry) = sample_macos_memory_telemetry(device)
        {
            policy.check_alloc(&telemetry, alloc_len as u64, 0, "MetalBuffer::alloc")?;
        }
        let max_len = device.maxBufferLength();
        if max_len > 0 && alloc_len > max_len {
            return Err(BackendError::Allocation(format!(
                "requested {alloc_len} bytes exceeds Metal device maxBufferLength ({max_len} \
                 bytes)"
            )));
        }
        let raw = device
            .newBufferWithLength_options(alloc_len, mtl_options(placement))
            .ok_or_else(|| {
                BackendError::Allocation(format!(
                    "failed to allocate {alloc_len} bytes ({placement:?})"
                ))
            })?;
        let mtl4_tracked = mtl4_tracker
            .map(|tracker| Arc::new(Mtl4TrackedAllocation::new(raw.clone(), Arc::clone(tracker))));
        Ok(Self {
            raw,
            base_offset: 0,
            len_bytes,
            placement,
            read_only: false,
            mtl4_tracked,
        })
    }

    /// Maps an immutable page-aligned file range via `mmap(PROT_READ, MAP_SHARED)` and wraps it
    /// zero-copy into a read-only `MTLStorageModeShared` buffer (`clade:RFC-169`, `clade:DES-577`
    /// Scheme B).
    ///
    /// Ownership of the underlying `Mmap` is transferred to the Metal deallocator block (`block2`),
    /// guaranteeing the mapping remains valid until Metal releases the very last GPU reference
    /// (including any in-flight command buffer or residency set).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on memory pressure/exhaustion, page-alignment or bounds error,
    /// `maxBufferLength` violation, or I/O error.
    #[allow(clippy::disallowed_types)]
    pub(crate) fn from_readonly_file(
        device: &ProtocolObject<dyn MTLDevice>,
        path: &Path,
        offset: u64,
        len_bytes: usize,
        mtl4_tracker: Option<&Arc<Mtl4ResidencyTracker>>,
    ) -> Result<Self> {
        let page_size = host_page_size();
        if !offset.is_multiple_of(page_size as u64) {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_readonly_file",
                reason: format!(
                    "offset {offset} must be aligned to VM page size ({page_size} bytes)"
                ),
            });
        }

        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let logical_end =
            offset
                .checked_add(len_bytes as u64)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "MetalBuffer::from_readonly_file",
                    reason: "offset + len_bytes overflow".to_owned(),
                })?;
        if logical_end > file_len {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_readonly_file",
                reason: format!(
                    "range {offset}..{logical_end} exceeds file length {file_len} for {}",
                    path.display()
                ),
            });
        }
        let min_len = len_bytes.max(1);
        let rem = min_len % page_size;
        let map_len = if rem == 0 {
            min_len
        } else {
            min_len
                .checked_add(page_size - rem)
                .ok_or_else(|| BackendError::Allocation("mmap length alignment overflow".into()))?
        };
        // XNU `mmap` maps full `page_size` pages covering `0..map_len`, zero-filling trailing
        // bytes beyond `file_len` when an unpadded `.safetensors` shard is mapped directly.
        let mmap_request_len = if offset.saturating_add(map_len as u64) <= file_len {
            map_len
        } else {
            len_bytes.max(1)
        };

        let policy = MemoryPolicy::default();
        if (map_len as u64) >= policy.large_alloc_guard_bytes
            && let Some(telemetry) = sample_macos_memory_telemetry(device)
        {
            policy.check_alloc(
                &telemetry,
                map_len as u64,
                0,
                "MetalBuffer::from_readonly_file",
            )?;
        }

        let max_len = device.maxBufferLength();
        if max_len > 0 && map_len > max_len {
            return Err(BackendError::Allocation(format!(
                "shared arena length {map_len} bytes exceeds Metal maxBufferLength ({max_len} \
                 bytes)"
            )));
        }

        // SAFETY: `file` is an immutable content-addressed arena or `.safetensors` shard file
        // (never truncated or mutated in place). Mapping is read-only (`PROT_READ`).
        #[allow(unsafe_code)]
        let mmap = unsafe {
            MmapOptions::new()
                .offset(offset)
                .len(mmap_request_len)
                .map(&file)?
        };
        // Hint the OS to prefetch pages asynchronously so the first GPU kernel dispatch avoids
        // demand-paging TTFT stalls (`clade:DES-577` Scheme B).
        let _ = mmap.advise(memmap2::Advice::WillNeed);
        let Some(ptr) = NonNull::new(mmap.as_ptr().cast_mut().cast::<c_void>()) else {
            return Err(BackendError::Allocation(
                "mmap returned null pointer".to_owned(),
            ));
        };
        if !(ptr.as_ptr() as usize).is_multiple_of(page_size) {
            return Err(BackendError::Allocation(format!(
                "mmap pointer {:p} is not aligned to VM page size {page_size}",
                ptr.as_ptr()
            )));
        }

        // Transfer `Mmap` ownership to Metal's deallocator block so `munmap` only runs once Metal
        // releases all GPU references to this `MTLBuffer`.
        let mmap_holder = Arc::new(Mutex::new(Some(mmap)));
        let holder_for_block = Arc::clone(&mmap_holder);
        let deallocator = RcBlock::new(move |_buf_ptr: NonNull<c_void>, _buf_len: usize| {
            if let Ok(mut guard) = holder_for_block.lock() {
                let _ = guard.take();
            }
        });

        // SAFETY: `ptr` is page-aligned (`host_page_size()`), `map_len` is a non-zero multiple of
        // `host_page_size()`, `mmap_holder` keeps the mapping alive until `deallocator` executes,
        // and `read_only = true` prevents any host mutable slice creation.
        #[allow(unsafe_code)]
        let Some(raw) = (unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                ptr,
                map_len,
                MTLResourceOptions::StorageModeShared,
                Some(&deallocator),
            )
        }) else {
            return Err(BackendError::Allocation(format!(
                "newBufferWithBytesNoCopy returned nil for {} ({map_len} bytes)",
                path.display()
            )));
        };

        let mtl4_tracked = mtl4_tracker
            .map(|tracker| Arc::new(Mtl4TrackedAllocation::new(raw.clone(), Arc::clone(tracker))));
        Ok(Self {
            raw,
            base_offset: 0,
            len_bytes,
            placement: Placement::Host,
            read_only: true,
            mtl4_tracked,
        })
    }

    /// Allocates a [`Placement::Host`] GPU buffer initialized from a host typed slice.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Allocation`] if Metal refuses the allocation.
    pub(crate) fn from_slice<T: Copy>(
        device: &ProtocolObject<dyn MTLDevice>,
        data: &[T],
        mtl4_tracker: Option<&Arc<Mtl4ResidencyTracker>>,
    ) -> Result<Self> {
        let len_bytes = std::mem::size_of_val(data);
        let mut buf = Self::alloc(device, len_bytes, Placement::Host, mtl4_tracker)?;
        if len_bytes > 0 {
            let dst = buf.as_mut_bytes()?;
            // SAFETY: `T: Copy` has valid initialized bytes for `len_bytes`; `dst` is a distinct
            // newly-allocated shared Metal buffer of size >= `len_bytes`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    len_bytes,
                );
            }
        }
        Ok(buf)
    }

    /// Base byte offset inside the underlying `MTLBuffer`.
    #[must_use]
    pub const fn base_offset(&self) -> usize {
        self.base_offset
    }

    /// Wraps a caller-retained (`+1`) Objective-C `id<MTLBuffer>` backed by shared unified memory
    /// (for example, a zero-copy `IOSurface` mapping created via `newBufferWithBytesNoCopy:`,
    /// `clade:DES-566`).
    ///
    /// # Safety
    ///
    /// - `raw_mtl_buffer` must be a valid `+1` retained `id<MTLBuffer>` created on the owning
    ///   `MTLDevice` whose backing storage remains valid until Metal invokes its deallocator on
    ///   final release.
    /// - Callers sharing the backing pages with another hardware engine (such as Apple Neural
    ///   Engine or external DMA) must enforce explicit synchronization and mutual exclusion before
    ///   taking host `&[u8]` / `&mut [u8]` references via [`DeviceBuffer::as_bytes`] or
    ///   [`DeviceBuffer::as_mut_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the pointer is null, not `MTLStorageModeShared`, or
    /// smaller than `len_bytes`.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn from_raw_shared(
        raw_mtl_buffer: *mut std::ffi::c_void,
        len_bytes: usize,
        mtl4_tracker: Option<&Arc<Mtl4ResidencyTracker>>,
    ) -> Result<Self> {
        let Some(raw) =
            // SAFETY: caller guarantees `raw_mtl_buffer` is either null or a `+1` retained
            // `id<MTLBuffer>` transferred to this `Retained`.
            (unsafe { Retained::from_raw(raw_mtl_buffer.cast::<ProtocolObject<dyn MTLBuffer>>()) })
        else {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_raw_shared",
                reason: "null MTLBuffer pointer".to_owned(),
            });
        };
        if raw.storageMode() != MTLStorageMode::Shared {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_raw_shared",
                reason: "external buffer must use MTLStorageModeShared".to_owned(),
            });
        }
        if raw.length() < len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_raw_shared",
                reason: format!(
                    "external MTLBuffer length {} is smaller than requested {len_bytes}",
                    raw.length()
                ),
            });
        }
        let mtl4_tracked = mtl4_tracker
            .map(|tracker| Arc::new(Mtl4TrackedAllocation::new(raw.clone(), Arc::clone(tracker))));
        Ok(Self {
            raw,
            base_offset: 0,
            len_bytes,
            placement: Placement::Host,
            read_only: false,
            mtl4_tracked,
        })
    }

    /// Virtual host address of a [`Placement::Host`] buffer's backing memory (`contents +
    /// base_offset`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] for private device-only buffers.
    pub fn contents_ptr(&self) -> Result<usize> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::contents_ptr",
                reason: "cannot obtain host pointer for Placement::Device buffer".to_owned(),
            });
        }
        // SAFETY: `self.placement == Host` guarantees `contents()` is a valid shared mapping and
        // `self.base_offset` is bounds-checked at construction.
        #[allow(unsafe_code)]
        let ptr = unsafe {
            self.raw
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(self.base_offset)
        };
        Ok(ptr as usize)
    }

    /// Raw Objective-C `MTLBuffer` protocol reference for encoder binding.
    #[must_use]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }
}

impl DeviceBuffer<MetalContext> for MetalBuffer {
    /// Total logical length in bytes.
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn placement(&self) -> Placement {
        self.placement
    }

    fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Returns a zero-offset [`BufferView`] covering the entire buffer.
    fn view(&self) -> BufferView<'_> {
        BufferView {
            raw: &self.raw,
            offset: self.base_offset,
            len_bytes: self.len_bytes,
            host_accessible: self.placement == Placement::Host,
            mtl4_tracked: self.mtl4_tracked.as_deref(),
            _marker: PhantomData,
        }
    }

    /// Returns a zero-copy owned [`MetalBuffer`] sharing the same underlying `MTLBuffer` at
    /// `rel_offset..rel_offset + len_bytes` (only an ARC retain bump, zero memory copied).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the range exceeds `self.len_bytes`.
    fn slice_owned(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::slice_owned",
                reason: format!(
                    "slice [{rel_offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        let base_offset =
            self.base_offset
                .checked_add(rel_offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "MetalBuffer::slice_owned",
                    reason: format!("base_offset overflow: {} + {rel_offset}", self.base_offset),
                })?;
        Ok(Self {
            raw: self.raw.clone(),
            base_offset,
            len_bytes,
            placement: self.placement,
            read_only: self.read_only,
            mtl4_tracked: self.mtl4_tracked.clone(),
        })
    }

    /// Returns a validated sub-range [`BufferView`] at `offset..offset + len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the slice exceeds buffer bounds.
    fn slice(&self, offset: usize, len_bytes: usize) -> Result<BufferView<'_>> {
        if offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::slice",
                reason: format!(
                    "slice [{offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        let view_offset =
            self.base_offset
                .checked_add(offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "MetalBuffer::slice",
                    reason: format!("base_offset overflow: {} + {offset}", self.base_offset),
                })?;
        Ok(BufferView {
            raw: &self.raw,
            offset: view_offset,
            len_bytes,
            host_accessible: self.placement == Placement::Host,
            mtl4_tracked: self.mtl4_tracked.as_deref(),
            _marker: PhantomData,
        })
    }

    /// Immutable byte view into a [`Placement::Host`] buffer (caller must ensure prior GPU
    /// writes have completed).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the buffer is [`Placement::Device`].
    fn as_bytes(&self) -> Result<&[u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::as_bytes",
                reason: "cannot read host bytes from Placement::Device buffer".to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&[]);
        }
        // SAFETY: `self.placement == Host` (shared storage), `self.base_offset + self.len_bytes` is
        // bounds-checked at construction time against the backing `MTLBuffer`.
        #[allow(unsafe_code)]
        let ptr = unsafe {
            self.raw
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(self.base_offset)
        };
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.len_bytes) })
    }

    /// Mutable byte view into a [`Placement::Host`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the buffer is private.
    fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::as_mut_bytes",
                reason: "mutable host access requires owned Placement::Host buffer".to_owned(),
            });
        }
        if self.read_only {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::as_mut_bytes",
                reason: "cannot obtain mutable host slice on read-only shared mmap MetalBuffer"
                    .to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&mut []);
        }
        // SAFETY: `&mut self` guarantees exclusive access; `base_offset + len_bytes` is
        // bounds-checked.
        #[allow(unsafe_code)]
        let ptr = unsafe {
            self.raw
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(self.base_offset)
        };
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, self.len_bytes) })
    }

    /// Copies the contents of a [`Placement::Host`] buffer into a host `Vec<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the buffer is private or not sized to a multiple of
    /// `size_of::<T>()`.
    fn to_vec<T: Copy + Default>(&self) -> Result<Vec<T>> {
        let bytes = self.as_bytes()?;
        let elem_sz = std::mem::size_of::<T>();
        if elem_sz == 0 || !bytes.len().is_multiple_of(elem_sz) {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::to_vec",
                reason: format!(
                    "buffer byte len {} is not a multiple of elem size {elem_sz}",
                    bytes.len()
                ),
            });
        }
        let count = bytes.len() / elem_sz;
        let mut out = vec![T::default(); count];
        if !bytes.is_empty() {
            // SAFETY: `T: Copy`, `out` has `count * elem_sz == bytes.len()` bytes.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    out.as_mut_ptr().cast::<u8>(),
                    bytes.len(),
                );
            }
        }
        Ok(out)
    }

    /// Writes `data` directly into the prefix of this [`Placement::Host`] buffer with zero
    /// Metal allocations (caller must ensure no in-flight GPU work is reading this buffer).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the buffer is private or smaller than `data`.
    fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        let len_bytes = std::mem::size_of_val(data);
        let dst = self.as_mut_bytes()?;
        if len_bytes > dst.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::write_slice",
                reason: format!(
                    "write of {len_bytes} bytes exceeds buffer capacity {} bytes",
                    dst.len()
                ),
            });
        }
        if len_bytes > 0 {
            // SAFETY: `T: Copy`, `len_bytes <= dst.len()`, non-overlapping host slice & GPU buf.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    len_bytes,
                );
            }
        }
        Ok(())
    }

    /// Reads a single `T` element at `index` from a [`Placement::Host`] buffer with zero
    /// heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the buffer is private or `index` is out of bounds.
    fn read_scalar<T: Copy + Default>(&self, index: usize) -> Result<T> {
        let bytes = self.as_bytes()?;
        let elem_sz = std::mem::size_of::<T>();
        let byte_off = index
            .checked_mul(elem_sz)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MetalBuffer::read_scalar",
                reason: format!("index overflow: {index}"),
            })?;
        let end = byte_off
            .checked_add(elem_sz)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MetalBuffer::read_scalar",
                reason: format!("byte range overflow at {byte_off}"),
            })?;
        if end > bytes.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::read_scalar",
                reason: format!(
                    "element {index} ({byte_off}..{end}) out of bounds for {} bytes",
                    bytes.len()
                ),
            });
        }
        let mut out = T::default();
        if elem_sz > 0 {
            // SAFETY: `T: Copy`, `[byte_off..end]` is within `bytes`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(byte_off),
                    std::ptr::addr_of_mut!(out).cast::<u8>(),
                    elem_sz,
                );
            }
        }
        Ok(out)
    }

    /// Zero-copy typed read view into a [`Placement::Host`] unified-memory buffer.
    fn as_typed_slice<T: PodElement>(&self, count: usize) -> Result<&[T]> {
        let bytes = self.as_bytes()?;
        let elem_sz = std::mem::size_of::<T>();
        let needed = count
            .checked_mul(elem_sz)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MetalBuffer::as_typed_slice",
                reason: format!("count overflow for {count} elements"),
            })?;
        if needed > bytes.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::as_typed_slice",
                reason: format!(
                    "typed read of {needed} bytes exceeds buffer capacity {} bytes",
                    bytes.len()
                ),
            });
        }
        if count == 0 {
            return Ok(&[]);
        }
        let align = std::mem::align_of::<T>();
        if !(bytes.as_ptr() as usize).is_multiple_of(align) {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::as_typed_slice",
                reason: format!("buffer pointer is not aligned to {align} bytes"),
            });
        }
        // SAFETY: `bytes` is a live shared Metal buffer slice of at least `needed` bytes,
        // pointer alignment was verified above, and `T: PodElement` accepts any bit pattern.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), count) })
    }

    /// Copies the first `dst.len()` elements from a [`Placement::Host`] buffer into `dst`
    /// with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the buffer is private or smaller than `dst`.
    fn read_into<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let len_bytes = std::mem::size_of_val(dst);
        let src = self.as_bytes()?;
        if len_bytes > src.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::read_into",
                reason: format!(
                    "read of {len_bytes} bytes exceeds buffer capacity {} bytes",
                    src.len()
                ),
            });
        }
        if len_bytes > 0 {
            // SAFETY: `T: Copy`, `len_bytes <= src.len()`, non-overlapping.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>(),
                    len_bytes,
                );
            }
        }
        Ok(())
    }
}

/// Borrowed GPU buffer slice (`MTLBuffer` + byte offset + byte length) used to bind static
/// [`tensa_core::ScratchArena`] slots and weight views with zero heap allocations.
#[derive(Clone, Copy)]
pub struct BufferView<'a> {
    raw: &'a ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    len_bytes: usize,
    host_accessible: bool,
    mtl4_tracked: Option<&'a Mtl4TrackedAllocation>,
    _marker: PhantomData<&'a ()>,
}

impl fmt::Debug for BufferView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferView")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .finish()
    }
}

impl<'a> BufferView<'a> {
    /// Raw Objective-C `MTLBuffer` reference.
    #[must_use]
    pub const fn raw(&self) -> &'a ProtocolObject<dyn MTLBuffer> {
        self.raw
    }

    /// Byte offset inside the backing `MTLBuffer`.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Ensures the backing allocation is resident in the Metal 4 residency set (lock-free atomic
    /// fast path after first use) and returns the GPU virtual address at `self.offset`.
    #[inline]
    pub(crate) fn ensure_mtl4_gpu_addr(&self) -> u64 {
        let base = if let Some(tracked) = self.mtl4_tracked {
            tracked.ensure_resident()
        } else {
            self.raw.gpuAddress()
        };
        base.wrapping_add(self.offset as u64)
    }
}

impl PartialEq for BufferView<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.raw, other.raw)
            && self.offset == other.offset
            && self.len_bytes == other.len_bytes
    }
}

impl Eq for BufferView<'_> {}

impl DeviceView for BufferView<'_> {
    /// Byte length of this view.
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Sub-slices this view at `rel_offset..rel_offset + len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the sub-slice exceeds `self.len_bytes`.
    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "BufferView::subslice",
                reason: format!(
                    "subslice [{rel_offset}..+{len_bytes}] exceeds view of {} bytes",
                    self.len_bytes
                ),
            });
        }
        let offset =
            self.offset
                .checked_add(rel_offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "BufferView::subslice",
                    reason: format!("view offset overflow: {} + {rel_offset}", self.offset),
                })?;
        Ok(Self {
            raw: self.raw,
            offset,
            len_bytes,
            host_accessible: self.host_accessible,
            mtl4_tracked: self.mtl4_tracked,
            _marker: PhantomData,
        })
    }

    fn gpu_address(&self) -> Option<u64> {
        Some(self.raw.gpuAddress().wrapping_add(self.offset as u64))
    }

    fn as_host_bytes(&self) -> Option<&[u8]> {
        if !self.host_accessible {
            return None;
        }
        if self.len_bytes == 0 {
            return Some(&[]);
        }
        // SAFETY: `self.host_accessible` holds only for `Placement::Host` (`StorageModeShared`),
        // and `self.offset + self.len_bytes` is bounds-checked at view/subslice construction.
        #[allow(unsafe_code)]
        let ptr = unsafe { self.raw.contents().as_ptr().cast::<u8>().add(self.offset) };
        #[allow(unsafe_code)]
        Some(unsafe { std::slice::from_raw_parts(ptr, self.len_bytes) })
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use tensa_core::{BackendError, DeviceBuffer, DeviceView, Placement};

    use super::MetalBuffer;
    use crate::MetalContext;

    #[test]
    fn test_should_reject_base_offset_overflow_in_slice_and_slice_owned() -> Result<()> {
        let ctx = MetalContext::new()?;
        let mut buf = MetalBuffer::alloc(ctx.device(), 64, Placement::Host, None)?;

        assert!(matches!(
            buf.slice_owned(usize::MAX, 1),
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::slice_owned",
                ..
            })
        ));
        assert!(matches!(
            buf.slice(usize::MAX, 1),
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::slice",
                ..
            })
        ));

        buf.base_offset = usize::MAX - 4;
        assert!(matches!(
            buf.slice_owned(8, 4),
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::slice_owned",
                ..
            })
        ));
        assert!(matches!(
            buf.slice(8, 4),
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::slice",
                ..
            })
        ));

        let view = buf.view();
        assert!(matches!(
            view.subslice(8, 4),
            Err(BackendError::InvalidArgs {
                kernel: "BufferView::subslice",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn test_should_build_unified_weight_arena_on_metal() -> Result<()> {
        use tensa_core::{ARENA_ALIGN, UnifiedArenaBuilder};

        let ctx = MetalContext::new()?;
        let mut builder = UnifiedArenaBuilder::new();
        let s0 = builder.push_owned_bytes(vec![0x11_u8; 7])?;
        let s1 = builder.push_owned_bytes(vec![0x22_u8; 30])?;
        assert_eq!(s0.offset, 0);
        assert_eq!(s1.offset, ARENA_ALIGN);

        let (buf, total) = builder.build(&ctx, None)?;
        assert_eq!(total, ARENA_ALIGN + 30);

        let v1 = s1.view::<MetalContext>(&buf)?;
        assert_eq!(v1.offset(), ARENA_ALIGN);
        assert_eq!(v1.len_bytes(), 30);

        let host = buf.as_bytes()?;
        assert_eq!(&host[0..7], &[0x11_u8; 7]);
        assert_eq!(&host[ARENA_ALIGN..ARENA_ALIGN + 30], &[0x22_u8; 30]);
        Ok(())
    }

    #[test]
    fn test_should_expose_contents_ptr_and_validate_wrap_raw_shared() -> Result<()> {
        use objc2::rc::Retained;

        let ctx = MetalContext::new()?;
        let host_buf = MetalBuffer::alloc(ctx.device(), 128, Placement::Host, None)?;
        let host_addr = host_buf.contents_ptr()?;
        assert_ne!(host_addr, 0);
        let sub = host_buf.slice_owned(32, 64)?;
        assert_eq!(sub.contents_ptr()?, host_addr + 32);

        let dev_buf = MetalBuffer::alloc(ctx.device(), 128, Placement::Device, None)?;
        assert!(matches!(
            dev_buf.contents_ptr(),
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::contents_ptr",
                ..
            })
        ));

        // Null pointer must be rejected cleanly.
        #[allow(unsafe_code)]
        let null_res = unsafe { ctx.wrap_raw_shared_buffer(std::ptr::null_mut(), 64) };
        assert!(matches!(
            null_res,
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_raw_shared",
                ..
            })
        ));

        // Adopting a `+1` retained private buffer must be rejected.
        let priv_raw = Retained::into_raw(dev_buf.raw.clone()).cast::<std::ffi::c_void>();
        #[allow(unsafe_code)]
        let priv_res = unsafe { ctx.wrap_raw_shared_buffer(priv_raw, 64) };
        assert!(matches!(
            priv_res,
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_raw_shared",
                ..
            })
        ));

        // Adopting a `+1` retained shared buffer with oversized length must be rejected.
        let small_raw = Retained::into_raw(host_buf.raw.clone()).cast::<std::ffi::c_void>();
        #[allow(unsafe_code)]
        let oversize_res = unsafe { ctx.wrap_raw_shared_buffer(small_raw, 1024) };
        assert!(matches!(
            oversize_res,
            Err(BackendError::InvalidArgs {
                kernel: "MetalBuffer::from_raw_shared",
                ..
            })
        ));

        // Adopting a valid `+1` retained shared buffer preserves exact backing address.
        let mut adopted = {
            let shared_raw = Retained::into_raw(host_buf.raw.clone()).cast::<std::ffi::c_void>();
            #[allow(unsafe_code)]
            unsafe {
                ctx.wrap_raw_shared_buffer(shared_raw, 128)?
            }
        };
        assert_eq!(adopted.contents_ptr()?, host_addr);
        adopted.as_mut_bytes()?[0..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        assert_eq!(&host_buf.as_bytes()?[0..4], &0xCAFE_BABEu32.to_le_bytes());
        Ok(())
    }
}

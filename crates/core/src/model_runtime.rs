//! Backend-neutral, zero-`unsafe` model-level GPU runtime primitives built generically over
//! [`Backend`], [`KernelLibrary`], [`DeviceBuffer`], [`CommandList`], and [`KernelEncoder`]
//! (`clade:RFC-109`).
//!
//! Concrete backends (`tensa-metal`, `tensa-cuda`) alias these types directly with static
//! monomorphization so every model crate (`cohere-asr`, `voxcpm`, `index-tts`, `ace-music`,
//! `ltx`, `unlimited-svg`) shares one battle-tested buffer, scratch-arena, residency, and
//! single-batch encoder implementation across Apple Metal and NVIDIA CUDA with zero boilerplate
//! and zero runtime indirection.
#![forbid(unsafe_code)]

use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use crate::{
    Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary,
    PendingWork, Placement, PodElement, Result,
};

/// Shared GPU backend context paired with one namespace-isolated model [`Backend::Library`].
#[derive(Debug)]
pub struct ModelRuntime<B: Backend> {
    shared: Arc<B>,
    library: B::Library,
}

impl<B: Backend> ModelRuntime<B> {
    /// Wraps a shared GPU context and its loaded model kernel library.
    #[must_use]
    pub const fn new(shared: Arc<B>, library: B::Library) -> Self {
        Self { shared, library }
    }

    /// Clones a handle to the shared GPU backend context.
    #[must_use]
    pub fn shared_context(&self) -> Arc<B> {
        Arc::clone(&self.shared)
    }

    /// Reference to the shared GPU backend context.
    #[must_use]
    pub fn backend(&self) -> &B {
        &self.shared
    }

    /// Loaded model kernel library reference.
    #[must_use]
    pub const fn library(&self) -> &B::Library {
        &self.library
    }

    /// Human-readable GPU device name (e.g. `"Apple M5 Pro"`, `"NVIDIA A100-SXM4-80GB"`).
    #[must_use]
    pub fn device_name(&self) -> String {
        self.shared.device_name().to_owned()
    }

    /// Recommended maximum GPU working set in MiB.
    #[must_use]
    pub fn recommended_max_working_set_mib(&self) -> u64 {
        self.shared.recommended_max_working_set_bytes() / (1024 * 1024)
    }

    /// Current GPU allocated bytes reported by the backend driver.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.shared.current_allocated_bytes()
    }

    /// Loaded kernel library size in bytes (embedded metallib or CUDA source bundle).
    #[must_use]
    pub fn library_bytes(&self) -> usize {
        self.library.library_bytes()
    }

    /// Allocates a host-visible [`SharedBuffer`] of at least `byte_len` bytes (minimum 16).
    ///
    /// # Errors
    /// Returns [`BackendError::Allocation`] if allocation fails.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<SharedBuffer<B>> {
        let size = byte_len.max(16);
        let inner = self.shared.alloc_buffer(size, Placement::Host)?;
        Ok(SharedBuffer { inner })
    }

    /// Allocates a device-resident [`SharedBuffer`] of at least `byte_len` bytes (minimum 16).
    ///
    /// On CUDA this uses the stream-ordered memory pool (`cuMemAllocAsync` / `cuMemFreeAsync`),
    /// avoiding UVM page faults and legacy `cuMemFree` device stalls; on Metal unified memory it
    /// aliases regular shared allocations.
    ///
    /// # Errors
    /// Returns [`BackendError::Allocation`] if allocation fails.
    pub fn alloc_device_buffer(&self, byte_len: usize) -> Result<SharedBuffer<B>> {
        let size = byte_len.max(16);
        let inner = self.shared.alloc_buffer(size, Placement::Device)?;
        Ok(SharedBuffer { inner })
    }

    /// Allocates a zero-initialized device-resident [`SharedBuffer`] of at least `byte_len` bytes.
    ///
    /// # Errors
    /// Returns [`BackendError::Allocation`] or [`BackendError::Execution`] on failure.
    pub fn alloc_zeroed_device_buffer(&self, byte_len: usize) -> Result<SharedBuffer<B>> {
        let size = byte_len.max(16);
        let inner = self.shared.alloc_zeroed_buffer(size, Placement::Device)?;
        Ok(SharedBuffer { inner })
    }

    /// Allocates a host-visible [`SharedBuffer`] initialized with `bytes`.
    ///
    /// # Errors
    /// Returns [`BackendError`] if allocation or write fails.
    pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<SharedBuffer<B>> {
        let mut buf = self.alloc_buffer(bytes.len())?;
        if !bytes.is_empty() {
            buf.write_bytes(0, bytes)?;
        }
        Ok(buf)
    }

    /// Allocates a host-visible [`SharedBuffer`] initialized with a typed slice of `T: Copy`.
    ///
    /// # Errors
    /// Returns [`BackendError`] if allocation fails.
    pub fn buffer_from_slice<T: Copy>(&self, slice: &[T]) -> Result<SharedBuffer<B>> {
        let inner = self.shared.buffer_from_slice(slice)?;
        Ok(SharedBuffer { inner })
    }

    /// Allocates a device-resident [`SharedBuffer`] initialized from host slice `slice` via async
    /// DMA (`cuMemAllocAsync` + `cuMemcpyHtoDAsync` on CUDA).
    ///
    /// # Errors
    /// Returns [`BackendError`] if allocation or upload fails.
    pub fn device_buffer_from_slice<T: Copy>(&self, slice: &[T]) -> Result<SharedBuffer<B>> {
        let inner = self.shared.device_buffer_from_slice(slice)?;
        Ok(SharedBuffer { inner })
    }

    /// Uploads host slice `slice` into an existing device or host [`SharedBuffer`] via
    /// stream-ordered DMA without reallocating.
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds mismatch or upload failure.
    pub fn write_device_slice<T: Copy>(
        &self,
        buf: &mut SharedBuffer<B>,
        slice: &[T],
    ) -> Result<()> {
        self.shared.write_device_slice(&mut buf.inner, slice)
    }

    /// Copies `dst.len()` bytes from `buf` at `byte_offset` into host slice `dst` (works for both
    /// `Placement::Device` and `Placement::Host` buffers).
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds mismatch or readback failure.
    pub fn read_device_bytes_at(
        &self,
        buf: &SharedBuffer<B>,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        self.shared
            .read_device_bytes_at(&buf.inner, byte_offset, dst)
    }

    /// Creates a new incremental [`ResidencyBuilder`] attached to the shared context on commit.
    #[must_use]
    pub fn new_residency_set(&self, initial_capacity: usize) -> ResidencyBuilder<B> {
        ResidencyBuilder {
            shared: Arc::clone(&self.shared),
            pending: Vec::with_capacity(initial_capacity.max(16)),
            wired: None,
            total_bytes: 0,
        }
    }

    /// Fetches or lazily compiles a cached kernel entry point from this model's library.
    ///
    /// # Errors
    /// Returns [`BackendError::Pipeline`] if `name` is missing or compilation fails.
    pub fn pipeline(&self, name: &str) -> Result<B::Kernel> {
        self.library.kernel(name)
    }

    /// Starts a new [`ScopedBatch`] encoding multiple dispatches into one GPU submission.
    ///
    /// # Errors
    /// Returns [`BackendError`] if batch recorder creation fails.
    pub fn begin_batch(&self) -> Result<ScopedBatch<B>> {
        let inner = self.shared.begin(BatchOptions::default())?;
        Ok(ScopedBatch {
            inner: RefCell::new(inner),
        })
    }

    /// Starts a new [`ScopedBatch`] with `caller_keeps_alive = true`, allowing the backend (e.g.
    /// Metal `commandBufferWithUnretainedReferences`) to skip per-dispatch reference retention.
    /// Callers must keep every bound buffer alive until the returned batch completes.
    ///
    /// # Errors
    /// Returns [`BackendError`] if batch recorder creation fails.
    pub fn begin_unretained_batch(&self) -> Result<ScopedBatch<B>> {
        let inner = self.shared.begin(BatchOptions {
            concurrent: false,
            caller_keeps_alive: true,
        })?;
        Ok(ScopedBatch {
            inner: RefCell::new(inner),
        })
    }
}

/// Host-visible GPU buffer with bounds-checked host read/write helpers.
#[derive(Debug)]
pub struct SharedBuffer<B: Backend> {
    inner: B::Buffer,
}

impl<B: Backend> SharedBuffer<B> {
    /// Wraps an already-allocated backend buffer.
    #[must_use]
    pub const fn from_inner(inner: B::Buffer) -> Self {
        Self { inner }
    }

    /// Total allocated size in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.inner.len_bytes()
    }

    /// Returns a [`BufferSlice`] spanning the entire buffer.
    #[must_use]
    pub fn as_slice(&self) -> BufferSlice<'_, B> {
        BufferSlice::whole(self)
    }

    /// Returns a bounds-checked [`BufferSlice`] starting at `byte_offset` with length `byte_len`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if the range exceeds `self.byte_len()`.
    pub fn subslice(&self, byte_offset: usize, byte_len: usize) -> Result<BufferSlice<'_, B>> {
        BufferSlice::new(self, byte_offset, byte_len)
    }

    /// Underlying backend buffer reference.
    #[must_use]
    pub const fn inner(&self) -> &B::Buffer {
        &self.inner
    }

    /// Mutable underlying backend buffer reference.
    #[must_use]
    pub const fn inner_mut(&mut self) -> &mut B::Buffer {
        &mut self.inner
    }

    /// Mutable byte slice over `[0..byte_len]` for zero-copy `pread`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if the buffer is not host-visible.
    pub fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        self.inner.as_mut_bytes()
    }

    /// Zero-fills `len` bytes starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds overflow.
    pub fn zero_range(&mut self, byte_offset: usize, len: usize) -> Result<()> {
        let end = byte_offset
            .checked_add(len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SharedBuffer::zero_range",
                reason: "offset overflow".to_owned(),
            })?;
        let cap = self.byte_len();
        if end > cap {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedBuffer::zero_range",
                reason: format!("out of bounds: offset={byte_offset} len={len} capacity={cap}"),
            });
        }
        if len > 0 {
            let dst = self.inner.as_mut_bytes()?;
            dst[byte_offset..end].fill(0);
        }
        Ok(())
    }

    /// Writes `data` at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds overflow.
    pub fn write_bytes(&mut self, byte_offset: usize, data: &[u8]) -> Result<()> {
        let end = byte_offset
            .checked_add(data.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "SharedBuffer::write_bytes",
                reason: "offset overflow".to_owned(),
            })?;
        let cap = self.byte_len();
        if end > cap {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedBuffer::write_bytes",
                reason: format!(
                    "write out of bounds: offset={byte_offset} len={} capacity={cap}",
                    data.len()
                ),
            });
        }
        if !data.is_empty() {
            let dst = self.inner.as_mut_bytes()?;
            dst[byte_offset..end].copy_from_slice(data);
        }
        Ok(())
    }

    /// Copies `byte_len` bytes from `src` at `src_offset` into `self` at `dst_offset`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds overflow.
    pub fn copy_from(
        &mut self,
        dst_offset: usize,
        src: &Self,
        src_offset: usize,
        byte_len: usize,
    ) -> Result<()> {
        let dst_end =
            dst_offset
                .checked_add(byte_len)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "SharedBuffer::copy_from",
                    reason: "dst overflow".to_owned(),
                })?;
        let src_end =
            src_offset
                .checked_add(byte_len)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "SharedBuffer::copy_from",
                    reason: "src overflow".to_owned(),
                })?;
        if dst_end > self.byte_len() || src_end > src.byte_len() {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedBuffer::copy_from",
                reason: format!(
                    "out of bounds: dst={dst_offset}+{byte_len}/{} src={src_offset}+{byte_len}/{}",
                    self.byte_len(),
                    src.byte_len()
                ),
            });
        }
        if byte_len > 0 {
            let src_bytes = src.inner.as_bytes()?;
            let dst_bytes = self.inner.as_mut_bytes()?;
            dst_bytes[dst_offset..dst_end].copy_from_slice(&src_bytes[src_offset..src_end]);
        }
        Ok(())
    }

    /// Reads `count` elements of `T: Copy + Default` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds overflow.
    pub fn read_vec<T: Copy + Default>(&self, byte_offset: usize, count: usize) -> Result<Vec<T>> {
        let bytes = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: "SharedBuffer::read_vec",
                reason: "size overflow".to_owned(),
            }
        })?;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let sub = self.inner.slice_owned(byte_offset, bytes)?;
        sub.to_vec::<T>()
    }

    /// Writes a typed slice `T: Copy` starting at `byte_offset`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds overflow.
    pub fn write_slice<T: Copy>(&mut self, byte_offset: usize, slice: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(slice);
        if bytes == 0 {
            return Ok(());
        }
        let mut sub = self.inner.slice_owned(byte_offset, bytes)?;
        sub.write_slice(slice)
    }

    /// Zero-copy typed read view over the first `count` elements in host-visible memory.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds or alignment violation.
    pub fn as_typed_slice<T: PodElement>(&self, count: usize) -> Result<&[T]> {
        self.inner.as_typed_slice::<T>(count)
    }
}

/// Incremental GPU residency builder wiring persistent weight buffers onto the device backend.
#[derive(Debug)]
pub struct ResidencyBuilder<B: Backend> {
    shared: Arc<B>,
    pending: Vec<B::Buffer>,
    wired: Option<B::Residency>,
    total_bytes: u64,
}

impl<B: Backend> ResidencyBuilder<B> {
    /// Adds `buf` to the pending residency set.
    pub fn add_buffer(&mut self, buf: &SharedBuffer<B>) {
        if let Ok(handle) = buf.inner.slice_owned(0, buf.byte_len()) {
            self.pending.push(handle);
        }
        self.total_bytes = self.total_bytes.saturating_add(buf.byte_len() as u64);
    }

    /// Commits residency and pins/prefetches weights into device memory.
    pub fn commit(&mut self) {
        if self.wired.is_some() || self.pending.is_empty() {
            return;
        }
        let refs: Vec<&B::Buffer> = self.pending.iter().collect();
        if let Ok(set) = self.shared.wire_buffers(&refs) {
            self.wired = Some(set);
        }
        self.pending.clear();
    }

    /// Commits residency and requests immediate GPU page-in (alias for [`Self::commit`]).
    pub fn commit_and_request(&mut self) {
        self.commit();
    }

    /// Releases GPU residency immediately (also runs automatically on `Drop`).
    pub fn end_residency(&mut self) {
        self.pending.clear();
        self.wired = None;
    }

    /// Total resident bytes tracked in this set.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Total resident MiB tracked in this set.
    #[must_use]
    pub const fn total_mib(&self) -> u64 {
        self.total_bytes / (1024 * 1024)
    }
}

/// Bounds-validated borrowed view (`buffer`, `offset`, `len`) into an [`AtomicScratchArena`] or
/// standalone [`SharedBuffer`].
#[derive(Debug)]
pub struct BufferSlice<'a, B: Backend> {
    buffer: &'a SharedBuffer<B>,
    offset: usize,
    len: usize,
}

impl<B: Backend> Clone for BufferSlice<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for BufferSlice<'_, B> {}

impl<'a, B: Backend> BufferSlice<'a, B> {
    /// Creates a bounds-checked slice spanning `[offset..offset + len]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow or out-of-bounds range.
    pub fn new(buffer: &'a SharedBuffer<B>, offset: usize, len: usize) -> Result<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "BufferSlice::new",
                reason: "offset overflow".to_owned(),
            })?;
        let cap = buffer.byte_len();
        if end > cap {
            return Err(BackendError::InvalidArgs {
                kernel: "BufferSlice::new",
                reason: format!("out of bounds: offset={offset} len={len} capacity={cap}"),
            });
        }
        Ok(Self {
            buffer,
            offset,
            len,
        })
    }

    /// Wraps an entire [`SharedBuffer`] at offset 0.
    #[must_use]
    pub fn whole(buffer: &'a SharedBuffer<B>) -> Self {
        Self {
            buffer,
            offset: 0,
            len: buffer.byte_len(),
        }
    }

    /// Creates a slice spanning `[offset..buffer.byte_len()]` with bounds verification.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if `offset > buffer.byte_len()`.
    pub fn from_offset(buffer: &'a SharedBuffer<B>, offset: usize) -> Result<Self> {
        let total = buffer.byte_len();
        if offset > total {
            return Err(BackendError::InvalidArgs {
                kernel: "BufferSlice::from_offset",
                reason: format!("offset {offset} exceeds buffer capacity {total}"),
            });
        }
        Ok(Self {
            buffer,
            offset,
            len: total - offset,
        })
    }

    /// Underlying [`SharedBuffer`].
    #[must_use]
    pub const fn buffer(&self) -> &'a SharedBuffer<B> {
        self.buffer
    }

    /// Byte offset inside the backing buffer.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Logical byte length of this slice.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Logical byte length of this slice (alias for [`Self::len`]).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.len
    }

    /// Whether this slice has zero byte length.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Creates a bounds-checked sub-slice starting at `rel_offset` with length `len`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if the range exceeds `self.len`.
    pub fn subslice(&self, rel_offset: usize, len: usize) -> Result<Self> {
        let end = rel_offset
            .checked_add(len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "BufferSlice::subslice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.len {
            return Err(BackendError::InvalidArgs {
                kernel: "BufferSlice::subslice",
                reason: format!(
                    "out of bounds: rel_offset={rel_offset} len={len} parent_len={}",
                    self.len
                ),
            });
        }
        let abs_offset =
            self.offset
                .checked_add(rel_offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "BufferSlice::subslice",
                    reason: "abs offset overflow".to_owned(),
                })?;
        Ok(Self {
            buffer: self.buffer,
            offset: abs_offset,
            len,
        })
    }

    /// Reads `count` elements of `T: PodElement` starting at relative byte offset 0.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds overflow.
    pub fn read_vec<T: PodElement>(&self, count: usize) -> Result<Vec<T>> {
        let bytes = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: "BufferSlice::read_vec",
                reason: "size overflow".to_owned(),
            }
        })?;
        if bytes > self.len {
            return Err(BackendError::InvalidArgs {
                kernel: "BufferSlice::read_vec",
                reason: format!("need {bytes} bytes, slice has {} bytes", self.len),
            });
        }
        self.buffer.read_vec(self.offset, count)
    }
}

/// Lock-free atomic bump-reset scratch arena inside one pre-allocated GPU buffer.
#[derive(Debug)]
pub struct AtomicScratchArena<B: Backend> {
    buf: SharedBuffer<B>,
    cursor: AtomicUsize,
}

impl<B: Backend> AtomicScratchArena<B> {
    /// Allocates a static GPU scratch arena of `byte_len` bytes on `rt`.
    ///
    /// # Errors
    /// Returns [`BackendError::Allocation`] if allocation fails.
    pub fn new(rt: &ModelRuntime<B>, byte_len: usize) -> Result<Self> {
        Ok(Self {
            buf: rt.alloc_buffer(byte_len)?,
            cursor: AtomicUsize::new(0),
        })
    }

    /// Allocates a static GPU scratch arena directly on a [`Backend`].
    ///
    /// # Errors
    /// Returns [`BackendError::Allocation`] if allocation fails.
    pub fn new_on_backend(backend: &B, byte_len: usize) -> Result<Self> {
        let size = byte_len.max(16);
        let inner = backend.alloc_buffer(size, Placement::Host)?;
        Ok(Self {
            buf: SharedBuffer { inner },
            cursor: AtomicUsize::new(0),
        })
    }

    /// Resets the bump cursor to 0 without freeing or reallocating GPU memory.
    pub fn reset(&self) {
        self.cursor.store(0, Ordering::Release);
    }

    /// Current cursor offset (for scoped save/restore).
    #[must_use]
    pub fn mark(&self) -> usize {
        self.cursor.load(Ordering::Acquire)
    }

    /// Restores the bump cursor to a previously saved mark.
    pub fn restore(&self, mark: usize) {
        self.cursor.store(mark, Ordering::Release);
    }

    /// Allocates a 256-byte-aligned region of `byte_len` bytes and returns its byte offset.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if capacity would be exceeded.
    pub fn alloc(&self, byte_len: usize) -> Result<usize> {
        let mut aligned_out = 0usize;
        let alloc_size = byte_len.max(16);
        let cap = self.buf.byte_len();
        self.cursor
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let aligned = cur.checked_add(255)? & !255;
                let end = aligned.checked_add(alloc_size)?;
                if end > cap {
                    return None;
                }
                aligned_out = aligned;
                Some(end)
            })
            .map_err(|cur| BackendError::InvalidArgs {
                kernel: "AtomicScratchArena::alloc",
                reason: format!(
                    "ScratchArena overflow: cursor={cur} req={byte_len} capacity={cap} bytes"
                ),
            })?;
        Ok(aligned_out)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] of `byte_len` bytes directly from the arena.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if capacity would be exceeded.
    pub fn alloc_slice(&self, byte_len: usize) -> Result<BufferSlice<'_, B>> {
        let offset = self.alloc(byte_len)?;
        Ok(BufferSlice {
            buffer: &self.buf,
            offset,
            len: byte_len,
        })
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` FP32 elements.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow or capacity exceeded.
    pub fn alloc_f32(&self, count: usize) -> Result<BufferSlice<'_, B>> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "AtomicScratchArena::alloc_f32",
                reason: "size overflow".to_owned(),
            })?;
        self.alloc_slice(byte_len)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` FP16/BF16 elements.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow or capacity exceeded.
    pub fn alloc_f16(&self, count: usize) -> Result<BufferSlice<'_, B>> {
        let byte_len = count
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "AtomicScratchArena::alloc_f16",
                reason: "size overflow".to_owned(),
            })?;
        self.alloc_slice(byte_len)
    }

    /// Builds a [`BufferSlice`] for a previously allocated `(offset, byte_len)` pair.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] if out of bounds.
    pub fn slice(&self, offset: usize, byte_len: usize) -> Result<BufferSlice<'_, B>> {
        BufferSlice::whole(&self.buf).subslice(offset, byte_len)
    }

    /// Allocates a 256-byte-aligned [`BufferSlice`] for `count` elements of `T: PodElement`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow or capacity exceeded.
    pub fn alloc_elems<T: PodElement>(&self, count: usize) -> Result<BufferSlice<'_, B>> {
        let byte_len = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: "AtomicScratchArena::alloc_elems",
                reason: "size overflow".to_owned(),
            }
        })?;
        self.alloc_slice(byte_len)
    }

    /// Current allocated byte watermark since the last [`Self::reset`].
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.cursor.load(Ordering::Acquire)
    }

    /// Underlying [`SharedBuffer`].
    #[must_use]
    pub const fn buffer(&self) -> &SharedBuffer<B> {
        &self.buf
    }

    /// Total byte capacity of the arena.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.buf.byte_len()
    }
}

/// Interior-mutable single-command-batch recorder so multiple ops modules can encode dispatches
/// into one shared GPU submission without extra synchronization barriers.
#[derive(Debug)]
pub struct ScopedBatch<B: Backend> {
    inner: RefCell<B::Batch>,
}

impl<B: Backend> ScopedBatch<B> {
    /// Binds a compute kernel / pipeline state.
    pub fn set_pipeline(&self, kernel: &B::Kernel) {
        let _ = self.inner.borrow_mut().set_kernel(kernel);
    }

    /// Binds a [`SharedBuffer`] at `index` with validated `offset`.
    pub fn set_buffer(&self, index: usize, buf: &SharedBuffer<B>, offset: usize) {
        let safe_offset = offset.min(buf.byte_len());
        let remaining = buf.byte_len().saturating_sub(safe_offset);
        if let Ok(view) = buf.inner().slice(safe_offset, remaining) {
            let _ = self.inner.borrow_mut().set_buffer(index, view);
        }
    }

    /// Binds a [`BufferSlice`] at `index`.
    pub fn set_slice(&self, index: usize, slice: BufferSlice<'_, B>) {
        self.set_buffer(index, slice.buffer, slice.offset);
    }

    /// Binds inline scalar bytes (`constant T&` / CUDA kernel parameter) at `index`.
    pub fn set_bytes<T: Copy>(&self, index: usize, val: &T) {
        let _ = self.inner.borrow_mut().set_bytes(index, val);
    }

    /// Dispatches exact thread grid.
    pub fn dispatch_threads(&self, grid: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = (grid.0.max(1), grid.1.max(1), grid.2.max(1));
        let t = (tg.0.max(1), tg.1.max(1), tg.2.max(1));
        let _ = self.inner.borrow_mut().dispatch_threads(g, t);
    }

    /// Dispatches explicit threadgroup / block grid.
    pub fn dispatch_threadgroups(&self, groups: (usize, usize, usize), tg: (usize, usize, usize)) {
        let g = (groups.0.max(1), groups.1.max(1), groups.2.max(1));
        let t = (tg.0.max(1), tg.1.max(1), tg.2.max(1));
        let _ = self.inner.borrow_mut().dispatch_threadgroups(g, t);
    }

    /// Inserts a GPU buffer memory barrier.
    pub fn memory_barrier(&self) {
        let _ = self.inner.borrow_mut().barrier();
    }

    /// Attempts to encode a hardware-accelerated GEMM (`cuBLASLt` on CUDA) directly into this
    /// command batch, returning `Ok(true)` if handled or `Ok(false)` when callers should fall
    /// back to compute shader kernels.
    ///
    /// # Errors
    /// Returns [`BackendError`] on invalid buffer extents or backend failure.
    pub fn try_encode_gemm(
        &self,
        a: BufferSlice<'_, B>,
        b: BufferSlice<'_, B>,
        bias: Option<BufferSlice<'_, B>>,
        c: BufferSlice<'_, B>,
        desc: crate::GemmDescriptor,
    ) -> Result<bool> {
        let av = a.buffer.inner().slice(a.offset, a.len)?;
        let bv = b.buffer.inner().slice(b.offset, b.len)?;
        let bias_v = match bias {
            Some(s) => Some(s.buffer.inner().slice(s.offset, s.len)?),
            None => None,
        };
        let cv = c.buffer.inner().slice(c.offset, c.len)?;
        self.inner
            .borrow_mut()
            .try_encode_gemm(av, bv, bias_v, cv, desc)
    }

    /// Attempts to encode a hardware-accelerated FP8 Tensor Core GEMM (`cuBLASLt` on SM89+ CUDA)
    /// directly into this command batch, returning `Ok(true)` if handled or `Ok(false)` when
    /// callers should fall back to other GEMM paths.
    ///
    /// # Errors
    /// Returns [`BackendError`] on invalid buffer extents or backend failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_encode_fp8_gemm(
        &self,
        a: BufferSlice<'_, B>,
        b: BufferSlice<'_, B>,
        a_scale: BufferSlice<'_, B>,
        b_scale: BufferSlice<'_, B>,
        bias: Option<BufferSlice<'_, B>>,
        c: BufferSlice<'_, B>,
        desc: crate::GemmDescriptor,
    ) -> Result<bool> {
        let av = a.buffer.inner().slice(a.offset, a.len)?;
        let bv = b.buffer.inner().slice(b.offset, b.len)?;
        let asv = a_scale.buffer.inner().slice(a_scale.offset, a_scale.len)?;
        let bsv = b_scale.buffer.inner().slice(b_scale.offset, b_scale.len)?;
        let bias_v = match bias {
            Some(s) => Some(s.buffer.inner().slice(s.offset, s.len)?),
            None => None,
        };
        let cv = c.buffer.inner().slice(c.offset, c.len)?;
        self.inner
            .borrow_mut()
            .try_encode_fp8_gemm(av, bv, asv, bsv, bias_v, cv, desc)
    }

    /// Ends encoding and commits the command batch asynchronously without blocking the host CPU.
    #[must_use]
    pub fn commit_async(self) -> ScopedInflightBatch<B> {
        let pending = self.inner.into_inner().commit_async();
        ScopedInflightBatch { pending }
    }

    /// Ends encoding, commits the command batch, waits until completion, and checks GPU status.
    ///
    /// # Errors
    /// Returns [`BackendError::Execution`] if the GPU reports an execution error.
    pub fn commit_and_wait(self) -> Result<()> {
        self.inner.into_inner().commit_and_wait()
    }
}

/// Handle to an in-flight asynchronous GPU batch submitted via [`ScopedBatch::commit_async`].
#[derive(Debug)]
pub struct ScopedInflightBatch<B: Backend> {
    pending: <B::Batch as CommandList>::Pending,
}

impl<B: Backend> ScopedInflightBatch<B> {
    /// Blocks until the GPU completes execution and validates completion status.
    ///
    /// # Errors
    /// Returns [`BackendError::Execution`] if the GPU reports an execution error.
    pub fn wait(self) -> Result<()> {
        self.pending.wait()
    }
}

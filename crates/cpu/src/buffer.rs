//! 256-byte aligned CPU memory allocations implementing [`DeviceBuffer`] and lightweight
//! bounds-checked [`CpuView`] slices implementing [`DeviceView`] (`clade:DES-497`).

use std::{
    alloc::{Layout, alloc, alloc_zeroed, dealloc},
    fmt,
    marker::PhantomData,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use tensa_core::{
    ARENA_ALIGN, BackendError, DeviceBuffer, DeviceView, Placement, PodElement, Result,
};

use crate::context::CpuContext;

/// Minimum physical allocation size in bytes (matches `tensa-metal` / `tensa-cuda`).
const MIN_ALLOC_BYTES: usize = 16;

/// Heap allocation aligned to [`ARENA_ALIGN`] (256 bytes) for optimal AVX-512 / NEON / AMX
/// vector loads and cache-line isolation, with exact atomic byte accounting.
pub(crate) struct AlignedStorage {
    ptr: NonNull<u8>,
    capacity: usize,
    layout: Layout,
    allocated_counter: Arc<AtomicUsize>,
}

// SAFETY: `AlignedStorage` owns a distinct heap allocation whose bytes are accessed either
// exclusively (`&mut CpuBuffer`) or under explicit `CommandList` ordering guarantees.
#[allow(unsafe_code)]
unsafe impl Send for AlignedStorage {}
#[allow(unsafe_code)]
unsafe impl Sync for AlignedStorage {}

impl fmt::Debug for AlignedStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedStorage")
            .field("addr", &(self.ptr.as_ptr() as usize))
            .field("capacity", &self.capacity)
            .finish()
    }
}

impl Drop for AlignedStorage {
    fn drop(&mut self) {
        self.allocated_counter
            .fetch_sub(self.capacity, Ordering::Relaxed);
        // SAFETY: `self.ptr` was allocated by `std::alloc::alloc` / `alloc_zeroed` with
        // `self.layout` and is freed exactly once when the last `Arc<AlignedStorage>` drops.
        #[allow(unsafe_code)]
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

impl AlignedStorage {
    pub(crate) fn allocate(
        len_bytes: usize,
        zeroed: bool,
        allocated_counter: Arc<AtomicUsize>,
    ) -> Result<Arc<Self>> {
        let alloc_len = len_bytes.max(MIN_ALLOC_BYTES);
        let layout = Layout::from_size_align(alloc_len, ARENA_ALIGN).map_err(|_| {
            BackendError::Allocation(format!(
                "CPU allocation size {len_bytes} overflows {ARENA_ALIGN}-byte aligned layout"
            ))
        })?;
        // SAFETY: `layout.size() >= MIN_ALLOC_BYTES > 0` and alignment is power-of-two `256`.
        #[allow(unsafe_code)]
        let raw = unsafe {
            if zeroed {
                alloc_zeroed(layout)
            } else {
                alloc(layout)
            }
        };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            BackendError::Allocation(format!("CPU heap allocation of {alloc_len} bytes failed"))
        })?;
        allocated_counter.fetch_add(alloc_len, Ordering::Relaxed);
        Ok(Arc::new(Self {
            ptr,
            capacity: alloc_len,
            layout,
            allocated_counter,
        }))
    }

    #[inline]
    pub(crate) const fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) const fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Owned 256-byte aligned CPU compute buffer.
///
/// Mirrors GPU backend placement contracts:
/// - [`Placement::Host`] buffers permit direct host slice access (`as_bytes`, `write_slice`, ...).
/// - [`Placement::Device`] / [`Placement::DeviceUntracked`] reject direct host access via
///   [`DeviceBuffer`] methods (catching portability bugs early on CPU) while allowing zero-copy
///   transfers through [`tensa_core::Backend::write_device_bytes_at`] and
///   [`tensa_core::Backend::read_device_bytes_at`].
pub struct CpuBuffer {
    storage: Arc<AlignedStorage>,
    base_offset: usize,
    len_bytes: usize,
    placement: Placement,
}

impl fmt::Debug for CpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuBuffer")
            .field("base_offset", &self.base_offset)
            .field("len_bytes", &self.len_bytes)
            .field("placement", &self.placement)
            .finish()
    }
}

impl CpuBuffer {
    pub(crate) fn alloc(
        len_bytes: usize,
        placement: Placement,
        zeroed: bool,
        allocated_counter: Arc<AtomicUsize>,
    ) -> Result<Self> {
        let storage = AlignedStorage::allocate(len_bytes, zeroed, allocated_counter)?;
        Ok(Self {
            storage,
            base_offset: 0,
            len_bytes,
            placement,
        })
    }

    pub(crate) fn from_slice<T: Copy>(
        data: &[T],
        placement: Placement,
        allocated_counter: Arc<AtomicUsize>,
    ) -> Result<Self> {
        let len_bytes = std::mem::size_of_val(data);
        let storage = AlignedStorage::allocate(len_bytes, len_bytes == 0, allocated_counter)?;
        if len_bytes > 0 {
            // SAFETY: `storage` is a freshly allocated exclusive buffer of size >= `len_bytes`
            // and `data` is a valid initialized slice of `len_bytes` bytes.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    storage.as_ptr(),
                    len_bytes,
                );
            }
        }
        Ok(Self {
            storage,
            base_offset: 0,
            len_bytes,
            placement,
        })
    }

    #[inline]
    pub(crate) const fn storage(&self) -> &Arc<AlignedStorage> {
        &self.storage
    }

    /// Raw read-only view of all bytes regardless of [`Placement`] (for `Backend` device
    /// transfers).
    #[inline]
    pub(crate) fn raw_bytes(&self) -> &[u8] {
        if self.len_bytes == 0 {
            return &[];
        }
        // SAFETY: `base_offset + len_bytes <= storage.capacity()` is maintained on construction.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.storage.as_ptr().add(self.base_offset), self.len_bytes)
        }
    }

    /// Raw mutable view of all bytes regardless of [`Placement`] (for `Backend` device transfers).
    #[inline]
    pub(crate) fn raw_bytes_mut(&mut self) -> &mut [u8] {
        if self.len_bytes == 0 {
            return &mut [];
        }
        // SAFETY: `&mut self` grants exclusive host mutation access for non-aliased buffers and
        // `base_offset + len_bytes <= storage.capacity()` is maintained on construction.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts_mut(
                self.storage.as_ptr().add(self.base_offset),
                self.len_bytes,
            )
        }
    }

    fn require_host(&self, op: &'static str) -> Result<()> {
        if self.placement == Placement::Host {
            Ok(())
        } else {
            Err(BackendError::InvalidArgs {
                kernel: op,
                reason: format!(
                    "buffer has {:?} placement; host access requires Placement::Host",
                    self.placement
                ),
            })
        }
    }
}

/// Borrowed, bounds-checked byte view into a [`CpuBuffer`].
#[derive(Clone, Copy)]
pub struct CpuView<'a> {
    ptr: *mut u8,
    len_bytes: usize,
    placement: Placement,
    storage_id: usize,
    _lifetime: PhantomData<&'a ()>,
}

// SAFETY: `CpuView` is an immutable handle carrying a raw pointer bounded by lifetime `'a` into
// `AlignedStorage`, identical in concurrency contract to `tensa_cuda::CudaView`.
#[allow(unsafe_code)]
unsafe impl Send for CpuView<'_> {}
#[allow(unsafe_code)]
unsafe impl Sync for CpuView<'_> {}

impl fmt::Debug for CpuView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CpuView")
            .field("addr", &(self.ptr as usize))
            .field("len_bytes", &self.len_bytes)
            .field("placement", &self.placement)
            .finish()
    }
}

impl PartialEq for CpuView<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.storage_id == other.storage_id
            && self.ptr == other.ptr
            && self.len_bytes == other.len_bytes
    }
}

impl Eq for CpuView<'_> {}

impl<'a> CpuView<'a> {
    #[inline]
    pub(crate) const fn raw_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub(crate) const fn reborrow<'short>(self) -> CpuView<'short>
    where
        'a: 'short,
    {
        CpuView {
            ptr: self.ptr,
            len_bytes: self.len_bytes,
            placement: self.placement,
            storage_id: self.storage_id,
            _lifetime: PhantomData,
        }
    }
}

impl DeviceView for CpuView<'_> {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        let end = rel_offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuView::subslice",
                reason: "offset + len overflow".to_owned(),
            })?;
        if end > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuView::subslice",
                reason: format!(
                    "subslice {rel_offset}..{end} exceeds view length {}",
                    self.len_bytes
                ),
            });
        }
        // SAFETY: `rel_offset <= end <= self.len_bytes` stays within the same allocation.
        #[allow(unsafe_code)]
        let ptr = unsafe { self.ptr.add(rel_offset) };
        Ok(Self {
            ptr,
            len_bytes,
            placement: self.placement,
            storage_id: self.storage_id,
            _lifetime: PhantomData,
        })
    }

    fn gpu_address(&self) -> Option<u64> {
        Some(self.ptr as usize as u64)
    }

    fn as_host_bytes(&self) -> Option<&[u8]> {
        if self.placement != Placement::Host {
            return None;
        }
        if self.len_bytes == 0 {
            return Some(&[]);
        }
        // SAFETY: `self.ptr` is valid for `self.len_bytes` for the lifetime `'a`.
        #[allow(unsafe_code)]
        Some(unsafe { std::slice::from_raw_parts(self.ptr, self.len_bytes) })
    }
}

impl DeviceBuffer<CpuContext> for CpuBuffer {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn placement(&self) -> Placement {
        self.placement
    }

    fn view(&self) -> CpuView<'_> {
        // SAFETY: `self.base_offset <= storage.capacity()`.
        #[allow(unsafe_code)]
        let ptr = unsafe { self.storage.as_ptr().add(self.base_offset) };
        CpuView {
            ptr,
            len_bytes: self.len_bytes,
            placement: self.placement,
            storage_id: Arc::as_ptr(&self.storage) as usize,
            _lifetime: PhantomData,
        }
    }

    fn slice(&self, offset: usize, len_bytes: usize) -> Result<CpuView<'_>> {
        self.view().subslice(offset, len_bytes)
    }

    fn slice_owned(&self, offset: usize, len_bytes: usize) -> Result<Self> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuBuffer::slice_owned",
                reason: "offset + len overflow".to_owned(),
            })?;
        if end > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuBuffer::slice_owned",
                reason: format!(
                    "slice {offset}..{end} exceeds buffer length {}",
                    self.len_bytes
                ),
            });
        }
        let base_offset =
            self.base_offset
                .checked_add(offset)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: "CpuBuffer::slice_owned",
                    reason: "base_offset overflow".to_owned(),
                })?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            base_offset,
            len_bytes,
            placement: self.placement,
        })
    }

    fn as_bytes(&self) -> Result<&[u8]> {
        self.require_host("CpuBuffer::as_bytes")?;
        Ok(self.raw_bytes())
    }

    fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        self.require_host("CpuBuffer::as_mut_bytes")?;
        Ok(self.raw_bytes_mut())
    }

    fn to_vec<T: Copy + Default>(&self) -> Result<Vec<T>> {
        self.require_host("CpuBuffer::to_vec")?;
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 || !self.len_bytes.is_multiple_of(elem_size) {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuBuffer::to_vec",
                reason: format!(
                    "buffer length {} is not a multiple of element size {elem_size}",
                    self.len_bytes
                ),
            });
        }
        let count = self.len_bytes / elem_size;
        let mut out = vec![T::default(); count];
        if self.len_bytes > 0 {
            let src = self.raw_bytes();
            // SAFETY: `out` has capacity for `self.len_bytes` bytes of initialized `T: Copy`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    out.as_mut_ptr().cast::<u8>(),
                    self.len_bytes,
                );
            }
        }
        Ok(out)
    }

    fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        self.require_host("CpuBuffer::write_slice")?;
        let byte_len = std::mem::size_of_val(data);
        if byte_len > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuBuffer::write_slice",
                reason: format!(
                    "write of {byte_len} bytes exceeds buffer length {}",
                    self.len_bytes
                ),
            });
        }
        if byte_len > 0 {
            let dst = self.raw_bytes_mut();
            // SAFETY: `byte_len <= dst.len()` and `data` is non-overlapping with `self`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    byte_len,
                );
            }
        }
        Ok(())
    }

    fn read_scalar<T: Copy + Default>(&self, index: usize) -> Result<T> {
        self.require_host("CpuBuffer::read_scalar")?;
        let elem_size = std::mem::size_of::<T>();
        let byte_off = index
            .checked_mul(elem_size)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuBuffer::read_scalar",
                reason: "element index overflow".to_owned(),
            })?;
        let end = byte_off
            .checked_add(elem_size)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuBuffer::read_scalar",
                reason: "element byte range overflow".to_owned(),
            })?;
        if end > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuBuffer::read_scalar",
                reason: format!(
                    "scalar range {byte_off}..{end} exceeds buffer length {}",
                    self.len_bytes
                ),
            });
        }
        let mut val = T::default();
        if elem_size > 0 {
            let src = &self.raw_bytes()[byte_off..end];
            // SAFETY: `src.len() == elem_size` and `&mut val` is valid for `elem_size` bytes.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), (&raw mut val).cast::<u8>(), elem_size);
            }
        }
        Ok(val)
    }

    fn as_typed_slice<T: PodElement>(&self, count: usize) -> Result<&[T]> {
        self.require_host("CpuBuffer::as_typed_slice")?;
        let elem_size = std::mem::size_of::<T>();
        let byte_len = count
            .checked_mul(elem_size)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuBuffer::as_typed_slice",
                reason: "byte length overflow".to_owned(),
            })?;
        if byte_len > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuBuffer::as_typed_slice",
                reason: format!(
                    "requested {byte_len} bytes exceeds buffer length {}",
                    self.len_bytes
                ),
            });
        }
        if count == 0 {
            return Ok(&[]);
        }
        let bytes = self.raw_bytes();
        let align = std::mem::align_of::<T>();
        if !(bytes.as_ptr() as usize).is_multiple_of(align) {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuBuffer::as_typed_slice",
                reason: format!(
                    "buffer pointer {:p} is not aligned to {align} bytes",
                    bytes.as_ptr()
                ),
            });
        }
        // SAFETY: `T: PodElement` allows any initialized bit pattern, pointer alignment was
        // verified above, and `byte_len <= self.len_bytes`.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), count) })
    }

    fn read_into<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        self.require_host("CpuBuffer::read_into")?;
        let byte_len = std::mem::size_of_val(dst);
        if byte_len > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuBuffer::read_into",
                reason: format!(
                    "read of {byte_len} bytes exceeds buffer length {}",
                    self.len_bytes
                ),
            });
        }
        if byte_len > 0 {
            let src = self.raw_bytes();
            // SAFETY: `byte_len <= src.len()` and `dst` is non-overlapping with `self`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>(),
                    byte_len,
                );
            }
        }
        Ok(())
    }
}

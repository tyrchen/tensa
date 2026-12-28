//! CUDA device allocations, owned buffers, and borrowed views (`clade:DES-439` §4.2).
//!
//! [`Placement::Host`] maps to CUDA managed memory: one virtual address the CPU reads and writes
//! directly. Its pages prefer host memory and are mapped for the device, so kernels read and write
//! them in place instead of migrating them: the small buffers the CPU touches every step (token
//! ids, sampled outputs) would otherwise fault a page across the bus each step.
//! [`tensa_core::Backend::wire_buffers`] moves the large ones kernels stream (weights) into
//! device memory. [`Placement::Device`] and [`Placement::DeviceUntracked`] map to plain device
//! memory, which CUDA never hazard-tracks.

use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use cudarc::driver::{CudaContext as DriverContext, CudaStream, result, sys};
use tensa_core::{BackendError, DeviceBuffer, DeviceView, Placement, PodElement, Result};

use crate::context::CudaContext;

/// One driver allocation, freed when the last buffer or in-flight batch referencing it drops.
pub(crate) struct Allocation {
    ctx: Arc<DriverContext>,
    /// When `Some`, this device allocation came from the CUDA stream-ordered memory pool
    /// (`cuMemAllocAsync`) and is returned via `cuMemFreeAsync` with zero device synchronization.
    async_stream: Option<Arc<CudaStream>>,
    ptr: sys::CUdeviceptr,
    len_bytes: usize,
    placement: Placement,
    allocated: Arc<AtomicUsize>,
}

impl fmt::Debug for Allocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Allocation")
            .field("ptr", &format_args!("{:#x}", self.ptr))
            .field("len_bytes", &self.len_bytes)
            .field("placement", &self.placement)
            .field("async_pool", &self.async_stream.is_some())
            .finish()
    }
}

impl Allocation {
    /// Allocates `len_bytes` (at least one byte, CUDA rejects empty allocations).
    ///
    /// When `async_stream` is `Some` and `placement` is device-only, allocates from CUDA's
    /// stream-ordered memory pool (`cuMemAllocAsync`) to avoid legacy `cuMemAlloc` device stalls.
    pub(crate) fn new(
        ctx: &Arc<DriverContext>,
        async_stream: Option<&Arc<CudaStream>>,
        len_bytes: usize,
        placement: Placement,
        allocated: &Arc<AtomicUsize>,
    ) -> Result<Self> {
        let alloc_len = len_bytes.max(1);
        let alloc_err = |err: result::DriverError| {
            BackendError::Allocation(format!(
                "failed to allocate {alloc_len} bytes ({placement:?}): {err}"
            ))
        };
        ctx.bind_to_thread().map_err(alloc_err)?;
        let use_async_stream = match placement {
            Placement::Device | Placement::DeviceUntracked => async_stream.map(Arc::clone),
            Placement::Host => None,
        };
        // SAFETY: the context is bound to this thread; the returned pointer is owned by this
        // `Allocation` and freed exactly once in `Drop` (on the same stream when async-allocated).
        #[allow(unsafe_code)]
        let ptr = unsafe {
            match (&placement, &use_async_stream) {
                (Placement::Host, _) => {
                    result::malloc_managed(alloc_len, sys::CUmemAttach_flags::CU_MEM_ATTACH_GLOBAL)
                }
                (_, Some(stream)) => result::malloc_async(stream.cu_stream(), alloc_len),
                (_, None) => result::malloc_sync(alloc_len),
            }
        }
        .map_err(alloc_err)?;
        let alloc = Self {
            ctx: Arc::clone(ctx),
            async_stream: use_async_stream,
            ptr,
            len_bytes: alloc_len,
            placement,
            allocated: Arc::clone(allocated),
        };
        allocated.fetch_add(alloc_len, Ordering::Relaxed);
        if placement == Placement::Host {
            // Only keep tiny scalar/control buffers (token IDs, scalar positions, loss readbacks,
            // <= 64 bytes) preferred in host DRAM; anything larger (biases, norm gammas, Hann
            // windows, LoRA weights/grads, activations, checkpoints) lives in HBM so GPU kernels
            // run at full HBM bandwidth instead of traversing PCIe.
            if alloc_len <= 64 {
                alloc.keep_on_host()?;
            } else {
                alloc.prefer_device()?;
            }
        }
        Ok(alloc)
    }

    /// Makes a small managed allocation prefer host memory and maps it for the device, so neither
    /// side's access migrates its pages (ideal for scalar readbacks / token IDs).
    fn keep_on_host(&self) -> Result<()> {
        let host = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST,
            id: 0,
        };
        let device = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: i32::try_from(self.ctx.ordinal()).unwrap_or(0),
        };
        // SAFETY: `ptr`/`len_bytes` describe exactly this live managed allocation.
        #[allow(unsafe_code)]
        unsafe {
            result::mem_advise(
                self.ptr,
                self.len_bytes,
                sys::CUmem_advise::CU_MEM_ADVISE_SET_PREFERRED_LOCATION,
                host,
            )
            .and_then(|()| {
                result::mem_advise(
                    self.ptr,
                    self.len_bytes,
                    sys::CUmem_advise::CU_MEM_ADVISE_SET_ACCESSED_BY,
                    device,
                )
            })
        }
        .map_err(|err| {
            BackendError::Allocation(format!(
                "cuMemAdvise failed for {} managed bytes: {err}",
                self.len_bytes
            ))
        })
    }

    /// Places large managed allocations (scratch arenas, KV caches, weights) in device HBM so GPU
    /// kernels run at full HBM bandwidth rather than traversing PCIe, while remaining safely
    /// host-readable for weight loading and output readback.
    fn prefer_device(&self) -> Result<()> {
        let host = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST,
            id: 0,
        };
        let device = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: i32::try_from(self.ctx.ordinal()).unwrap_or(0),
        };
        // SAFETY: `ptr`/`len_bytes` describe exactly this live managed allocation.
        #[allow(unsafe_code)]
        unsafe {
            result::mem_advise(
                self.ptr,
                self.len_bytes,
                sys::CUmem_advise::CU_MEM_ADVISE_SET_PREFERRED_LOCATION,
                device,
            )
            .and_then(|()| {
                result::mem_advise(
                    self.ptr,
                    self.len_bytes,
                    sys::CUmem_advise::CU_MEM_ADVISE_SET_ACCESSED_BY,
                    host,
                )
            })
        }
        .map_err(|err| {
            BackendError::Allocation(format!(
                "cuMemAdvise(prefer_device) failed for {} managed bytes: {err}",
                self.len_bytes
            ))
        })
    }

    /// Device address of the allocation.
    pub(crate) const fn ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }

    /// Allocated size in bytes.
    pub(crate) const fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Placement the allocation was made with.
    pub(crate) const fn placement(&self) -> Placement {
        self.placement
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // Stream-ordered allocations return to CUDA's driver memory pool via `cuMemFreeAsync`
        // (zero device sync; ordered after any in-flight kernel on `stream`). Legacy/managed
        // allocations use `cuMemFree`.
        let freed = self.ctx.bind_to_thread().and_then(|()| {
            // SAFETY: `ptr` came from `malloc_async`/`malloc_managed`/`malloc_sync` in
            // `Allocation::new` and is freed only here.
            #[allow(unsafe_code)]
            unsafe {
                if let Some(ref stream) = self.async_stream {
                    result::free_async(self.ptr, stream.cu_stream())
                } else {
                    result::free_sync(self.ptr)
                }
            }
        });
        if let Err(err) = freed {
            tracing::warn!(error = %err, len_bytes = self.len_bytes, "CUDA buffer free failed");
        }
        self.allocated.fetch_sub(self.len_bytes, Ordering::Relaxed);
    }
}

/// Owned CUDA buffer: a byte range of a shared driver allocation.
pub struct CudaBuffer {
    alloc: Arc<Allocation>,
    offset: usize,
    len_bytes: usize,
}

impl fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBuffer")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .field("placement", &self.alloc.placement)
            .finish()
    }
}

impl CudaBuffer {
    /// Wraps a fresh allocation whose logical length is `len_bytes`.
    pub(crate) const fn new(alloc: Arc<Allocation>, len_bytes: usize) -> Self {
        Self {
            alloc,
            offset: 0,
            len_bytes,
        }
    }

    /// The shared allocation backing this buffer.
    pub(crate) const fn allocation(&self) -> &Arc<Allocation> {
        &self.alloc
    }

    /// Validates `offset..offset + len_bytes` against this buffer and returns the absolute offset
    /// inside the allocation.
    fn checked_range(
        &self,
        kernel: &'static str,
        offset: usize,
        len_bytes: usize,
    ) -> Result<usize> {
        if offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "slice [{offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        self.offset
            .checked_add(offset)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!("offset overflow: {} + {offset}", self.offset),
            })
    }

    /// Host pointer to the first byte of a [`Placement::Host`] buffer.
    fn host_ptr(&self, kernel: &'static str) -> Result<*mut u8> {
        if self.alloc.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: "host access requires a Placement::Host buffer".to_owned(),
            });
        }
        let addr = usize::try_from(self.alloc.ptr)
            .ok()
            .and_then(|base| base.checked_add(self.offset))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "managed address does not fit the host pointer width".to_owned(),
            })?;
        // The driver hands out managed memory as a bare address; treat it like memory obtained from
        // FFI, whose provenance is exposed.
        Ok(std::ptr::with_exposed_provenance_mut::<u8>(addr))
    }
}

impl DeviceBuffer<CudaContext> for CudaBuffer {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn placement(&self) -> Placement {
        self.alloc.placement
    }

    fn view(&self) -> CudaView<'_> {
        CudaView {
            alloc: &self.alloc,
            offset: self.offset,
            len_bytes: self.len_bytes,
        }
    }

    fn slice(&self, offset: usize, len_bytes: usize) -> Result<CudaView<'_>> {
        let offset = self.checked_range("CudaBuffer::slice", offset, len_bytes)?;
        Ok(CudaView {
            alloc: &self.alloc,
            offset,
            len_bytes,
        })
    }

    fn slice_owned(&self, offset: usize, len_bytes: usize) -> Result<Self> {
        let offset = self.checked_range("CudaBuffer::slice_owned", offset, len_bytes)?;
        Ok(Self {
            alloc: Arc::clone(&self.alloc),
            offset,
            len_bytes,
        })
    }

    fn as_bytes(&self) -> Result<&[u8]> {
        let ptr = self.host_ptr("CudaBuffer::as_bytes")?;
        if self.len_bytes == 0 {
            return Ok(&[]);
        }
        // SAFETY: managed memory is host-addressable for the allocation's lifetime, which `&self`
        // outlives; `offset + len_bytes` was bounds-checked at construction. The trait contract
        // makes the caller wait for GPU writes before reading.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.len_bytes) })
    }

    fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        let ptr = self.host_ptr("CudaBuffer::as_mut_bytes")?;
        if self.len_bytes == 0 {
            return Ok(&mut []);
        }
        // SAFETY: as in `as_bytes`, with `&mut self` guaranteeing exclusive host access through
        // this buffer.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, self.len_bytes) })
    }

    fn to_vec<T: Copy + Default>(&self) -> Result<Vec<T>> {
        let bytes = self.as_bytes()?;
        let elem = size_of::<T>();
        if elem == 0 || !bytes.len().is_multiple_of(elem) {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::to_vec",
                reason: format!(
                    "buffer byte len {} is not a multiple of elem size {elem}",
                    bytes.len()
                ),
            });
        }
        let mut out = vec![T::default(); bytes.len() / elem];
        // SAFETY: `T: Copy`, `out` holds exactly `bytes.len()` bytes and does not overlap `bytes`.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                out.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        Ok(out)
    }

    fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        let len = size_of_val(data);
        let dst = self.as_mut_bytes()?;
        if len > dst.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::write_slice",
                reason: format!(
                    "write of {len} bytes exceeds buffer capacity {} bytes",
                    dst.len()
                ),
            });
        }
        // SAFETY: `T: Copy`, `len <= dst.len()`, host slice and managed buffer do not overlap.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), dst.as_mut_ptr(), len);
        }
        Ok(())
    }

    fn read_scalar<T: Copy + Default>(&self, index: usize) -> Result<T> {
        let bytes = self.as_bytes()?;
        let elem = size_of::<T>();
        let range = index
            .checked_mul(elem)
            .and_then(|start| start.checked_add(elem).map(|end| start..end))
            .filter(|r| r.end <= bytes.len())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaBuffer::read_scalar",
                reason: format!("element {index} out of bounds for {} bytes", bytes.len()),
            })?;
        let mut out = T::default();
        let src = bytes.get(range).unwrap_or_default();
        // SAFETY: `T: Copy`, `src` holds exactly `size_of::<T>()` bytes.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                std::ptr::addr_of_mut!(out).cast::<u8>(),
                src.len(),
            );
        }
        Ok(out)
    }

    fn as_typed_slice<T: PodElement>(&self, count: usize) -> Result<&[T]> {
        let bytes = self.as_bytes()?;
        let elem_sz = size_of::<T>();
        let needed = count
            .checked_mul(elem_sz)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_typed_slice",
                reason: format!("count overflow for {count} elements"),
            })?;
        if needed > bytes.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_typed_slice",
                reason: format!(
                    "typed read of {needed} bytes exceeds buffer capacity {} bytes",
                    bytes.len()
                ),
            });
        }
        if count == 0 {
            return Ok(&[]);
        }
        let align = align_of::<T>();
        if !(bytes.as_ptr() as usize).is_multiple_of(align) {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_typed_slice",
                reason: format!("buffer pointer is not aligned to {align} bytes"),
            });
        }
        // SAFETY: `bytes` is a live CUDA managed buffer slice of at least `needed` bytes,
        // pointer alignment was verified above, and `T: PodElement` accepts any bit pattern.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), count) })
    }

    fn read_into<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let len = size_of_val(dst);
        let src = self.as_bytes()?;
        if len > src.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::read_into",
                reason: format!(
                    "read of {len} bytes exceeds buffer capacity {} bytes",
                    src.len()
                ),
            });
        }
        // SAFETY: `T: Copy`, `len <= src.len()`, non-overlapping.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), len);
        }
        Ok(())
    }
}

/// Borrowed byte range of a [`CudaBuffer`] bound to kernels.
#[derive(Clone, Copy)]
pub struct CudaView<'a> {
    alloc: &'a Arc<Allocation>,
    offset: usize,
    len_bytes: usize,
}

impl fmt::Debug for CudaView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaView")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .finish()
    }
}

impl<'a> CudaView<'a> {
    /// Device address of the first byte of the view.
    #[must_use]
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        // Offsets are bounds-checked against the allocation, so this cannot overflow.
        self.alloc.ptr.wrapping_add(self.offset as u64)
    }

    /// The allocation the view borrows, retained by batches that keep their buffers alive.
    pub(crate) const fn allocation(&self) -> &'a Arc<Allocation> {
        self.alloc
    }
}

impl PartialEq for CudaView<'_> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(self.alloc, other.alloc)
            && self.offset == other.offset
            && self.len_bytes == other.len_bytes
    }
}

impl Eq for CudaView<'_> {}

impl DeviceView for CudaView<'_> {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaView::subslice",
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
                    kernel: "CudaView::subslice",
                    reason: format!("view offset overflow: {} + {rel_offset}", self.offset),
                })?;
        Ok(Self {
            alloc: self.alloc,
            offset,
            len_bytes,
        })
    }

    fn gpu_address(&self) -> Option<u64> {
        Some(self.device_ptr())
    }

    fn as_host_bytes(&self) -> Option<&[u8]> {
        if self.alloc.placement != Placement::Host {
            return None;
        }
        if self.len_bytes == 0 {
            return Some(&[]);
        }
        let addr = usize::try_from(self.alloc.ptr)
            .ok()
            .and_then(|base| base.checked_add(self.offset))?;
        let ptr = std::ptr::with_exposed_provenance::<u8>(addr);
        // SAFETY: `self.alloc.placement == Host` uses CUDA managed memory with a valid host
        // address; `self.offset + self.len_bytes` is bounds-checked at view/subslice creation.
        #[allow(unsafe_code)]
        Some(unsafe { std::slice::from_raw_parts(ptr, self.len_bytes) })
    }
}

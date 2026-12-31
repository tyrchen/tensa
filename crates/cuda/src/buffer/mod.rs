//! CUDA device allocations, owned buffers, and borrowed views (`clade:DES-439` §4.2).
//!
//! [`Placement::Host`] uses a zero-UVM two-tier design so every `tensa` CUDA process remains fully
//! compatible with NVIDIA driver-level checkpoint/restore (`cuCheckpointProcessCheckpoint`), which
//! rejects processes holding live `cuMemAllocManaged` UVM allocations:
//!
//! - **Tier 1 (`alloc_len <= 64`)**: page-locked, device-mapped host memory allocated via
//!   `cuMemHostAlloc(..., CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)` with a constant
//!   GPU virtual address resolved via `cuMemHostGetDevicePointer_v2`. Ideal for tiny scalar and
//!   control readback buffers (token IDs, scalar positions, loss/argmax readbacks): zero-copy on
//!   both CPU and GPU, CUDA-graph-safe, and zero UVM page faults.
//! - **Tier 2 (`alloc_len > 64`)**: primary GPU storage in full-bandwidth HBM (`cuMemAlloc_v2`)
//!   paired with a lazily allocated pinned host mirror (`OnceLock` + `cuMemHostAlloc(...,
//!   CU_MEMHOSTALLOC_PORTABLE)`). Biases, norm gammas, Hann windows, weights, activations, and KV
//!   caches run at full HBM bandwidth with zero PCIe stalls, while explicit host/device dirty
//!   tracking synchronizes CPU reads/writes via pinned DMA on demand.
//!
//! [`Placement::Device`] and [`Placement::DeviceUntracked`] map to plain device HBM (stream-ordered
//! memory pool via `cuMemAllocAsync` when available, or `cuMemAlloc_v2`).

mod alloc;
mod coherence;
#[cfg(test)]
mod tests;

use std::{fmt, sync::Arc};

use cudarc::driver::sys;
use tensa_core::{BackendError, DeviceBuffer, DeviceView, Placement, PodElement, Result};

pub(crate) use self::{alloc::Allocation, coherence::DirtyMirrorRegistry};
use crate::context::CudaContext;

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

    /// Byte offset of this buffer within its backing [`Allocation`].
    pub(crate) const fn offset(&self) -> usize {
        self.offset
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
        if self.alloc.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_bytes",
                reason: "host access requires a Placement::Host buffer".to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&[]);
        }
        let base = self.alloc.ensure_host_read_ptr("CudaBuffer::as_bytes")?;
        // SAFETY: `base` points to pinned host memory (Tier 1 mapped host or Tier 2 `OnceLock`
        // mirror) that stays at a fixed address for `self.alloc`'s entire lifetime; `self.offset +
        // self.len_bytes <= self.alloc.len_bytes` was bounds-checked at construction.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(base.add(self.offset), self.len_bytes) })
    }

    fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        if self.alloc.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::as_mut_bytes",
                reason: "host access requires a Placement::Host buffer".to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&mut []);
        }
        let base =
            Allocation::prepare_host_write_ptr(&self.alloc, "CudaBuffer::as_mut_bytes", false)?;
        // SAFETY: as in `as_bytes`, with `&mut self` guaranteeing exclusive host access through
        // this buffer.
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(base.add(self.offset), self.len_bytes) })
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
        if self.alloc.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::write_slice",
                reason: "host access requires a Placement::Host buffer".to_owned(),
            });
        }
        let len = size_of_val(data);
        if len > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "CudaBuffer::write_slice",
                reason: format!(
                    "write of {len} bytes exceeds buffer capacity {} bytes",
                    self.len_bytes
                ),
            });
        }
        if len == 0 {
            return Ok(());
        }
        let full_overwrite = self.offset == 0 && len == self.alloc.len_bytes;
        let base = Allocation::prepare_host_write_ptr(
            &self.alloc,
            "CudaBuffer::write_slice",
            full_overwrite,
        )?;
        // SAFETY: `T: Copy`, `self.offset + len <= self.alloc.len_bytes`, and the host slice does
        // not overlap the pinned CUDA host buffer.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), base.add(self.offset), len);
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
        // SAFETY: `bytes` is a live pinned host buffer slice of at least `needed` bytes, pointer
        // alignment was verified above, and `T: PodElement` accepts any bit pattern.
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
        self.alloc.dev_ptr.wrapping_add(self.offset as u64)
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
        let base = self
            .alloc
            .ensure_host_read_ptr("CudaView::as_host_bytes")
            .ok()?;
        // SAFETY: `self.alloc.placement == Host` guarantees `base` points to live pinned host
        // memory (Tier 1 or Tier 2 `OnceLock` mirror) for the lifetime of `self.alloc`;
        // `self.offset + self.len_bytes` is bounds-checked at view/subslice creation.
        #[allow(unsafe_code)]
        Some(unsafe { std::slice::from_raw_parts(base.add(self.offset), self.len_bytes) })
    }
}

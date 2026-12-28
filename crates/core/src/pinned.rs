//! Backend-neutral pinned (page-locked) host buffer abstraction (`clade:DES-545` §2.1).
//!
//! Discrete GPUs (CUDA) implement [`PinnedHostStorage`] over `cuMemHostAlloc(PORTABLE)` so
//! asynchronous H2D/D2H transfers on dedicated copy streams never stall on pageable Linux memory.
//! Unified-memory (Apple Silicon Metal) and CPU backends return host-accessible memory without
//! requiring extra driver allocations.
#![forbid(unsafe_code)]

use std::{any::Any, fmt};

use crate::error::{BackendError, Result};

/// Backend-supplied backing storage for a [`PinnedHostBuffer`].
pub trait PinnedHostStorage: fmt::Debug + Send + Sync + 'static {
    /// Usable byte length of the buffer.
    fn len_bytes(&self) -> usize;

    /// Returns `true` when the memory is hardware page-locked for true asynchronous DMA.
    fn is_page_locked(&self) -> bool;

    /// Immutable byte view of the host buffer.
    fn as_bytes(&self) -> &[u8];

    /// Mutable byte view of the host buffer.
    ///
    /// Backends that attach in-flight asynchronous DMA completion fences to pinned storage MUST
    /// wait for pending transfers to finish before returning mutable access.
    fn as_mut_bytes(&mut self) -> &mut [u8];

    /// Downcast hook allowing concrete backends to attach driver-specific synchronization fences
    /// to their own pinned storage without leaking backend types into `tensa-core`.
    fn as_any(&self) -> &dyn Any;
}

/// Default pageable host storage backed by a `Vec<u8>` (used by CPU/unified backends or tests).
#[derive(Debug)]
struct VecPinnedStorage {
    data: Vec<u8>,
}

impl PinnedHostStorage for VecPinnedStorage {
    fn len_bytes(&self) -> usize {
        self.data.len()
    }

    fn is_page_locked(&self) -> bool {
        false
    }

    fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    fn as_mut_bytes(&mut self) -> &mut [u8] {
        &mut self.data
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Type-erased host buffer suitable for asynchronous H2D / D2H DMA transfers and double-buffered
/// DataLoader prefetch rings (`clade:DES-545` §2.1, §4.5).
#[derive(Debug)]
pub struct PinnedHostBuffer {
    inner: Box<dyn PinnedHostStorage>,
}

impl PinnedHostBuffer {
    /// Wraps a backend-specific [`PinnedHostStorage`] implementation.
    #[must_use]
    pub fn from_storage(storage: Box<dyn PinnedHostStorage>) -> Self {
        Self { inner: storage }
    }

    /// Allocates a zero-initialized pageable host buffer of `byte_len` bytes.
    #[must_use]
    pub fn zeroed_pageable(byte_len: usize) -> Self {
        Self {
            inner: Box::new(VecPinnedStorage {
                data: vec![0_u8; byte_len],
            }),
        }
    }

    /// Usable byte length of this buffer.
    #[inline]
    #[must_use]
    pub fn len_bytes(&self) -> usize {
        self.inner.len_bytes()
    }

    /// Returns `true` when `len_bytes() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len_bytes() == 0
    }

    /// Returns `true` when backed by driver-pinned (page-locked) memory.
    #[inline]
    #[must_use]
    pub fn is_page_locked(&self) -> bool {
        self.inner.is_page_locked()
    }

    /// Immutable byte view.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    /// Mutable byte view.
    #[inline]
    #[must_use]
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        self.inner.as_mut_bytes()
    }

    /// Attempts to downcast the underlying [`PinnedHostStorage`] to concrete backend type `T`.
    #[inline]
    #[must_use]
    pub fn downcast_storage_ref<T: PinnedHostStorage + 'static>(&self) -> Option<&T> {
        self.inner.as_any().downcast_ref::<T>()
    }

    /// Validates that `byte_len` fits within this buffer and returns the leading slice.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `byte_len > self.len_bytes()`.
    pub fn slice_checked(&self, byte_len: usize, kernel: &'static str) -> Result<&[u8]> {
        self.as_bytes()
            .get(..byte_len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "requested {byte_len} bytes exceeds pinned buffer capacity {} bytes",
                    self.len_bytes()
                ),
            })
    }

    /// Validates that `byte_len` fits within this buffer and returns the leading mutable slice.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `byte_len > self.len_bytes()`.
    pub fn slice_mut_checked(
        &mut self,
        byte_len: usize,
        kernel: &'static str,
    ) -> Result<&mut [u8]> {
        let cap = self.len_bytes();
        self.as_mut_bytes()
            .get_mut(..byte_len)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "requested {byte_len} bytes exceeds pinned buffer capacity {cap} bytes"
                ),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::PinnedHostBuffer;
    use crate::error::BackendError;

    #[test]
    fn test_should_validate_pinned_host_buffer_bounds_and_rw() {
        let mut buf = PinnedHostBuffer::zeroed_pageable(16);
        assert_eq!(buf.len_bytes(), 16);
        assert!(!buf.is_empty());
        assert!(!buf.is_page_locked());

        buf.slice_mut_checked(4, "test")
            .expect("valid write")
            .copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(
            buf.slice_checked(4, "test").expect("valid read"),
            &[1, 2, 3, 4]
        );
        assert!(matches!(
            buf.slice_checked(32, "test"),
            Err(BackendError::InvalidArgs { .. })
        ));
        assert!(matches!(
            buf.slice_mut_checked(17, "test"),
            Err(BackendError::InvalidArgs { .. })
        ));
    }
}

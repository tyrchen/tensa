//! Double-Buffered Pinned Async [`DevicePrefetcher`] overlapping H2D PCIe transfers with GPU
//! compute via `Backend::write_device_bytes_pinned_async` and stream sync events
//! (`clade:DES-545` §4.5, `clade:PLAN-125` PR-7.1).
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc, time::Instant};

use tensa_core::{DType, PinnedHostBuffer};
use tensa_tensor::{Device, Layout, PooledBuffer, PrimBackend, Shape, Tensor};

use crate::error::{DataError, Result};

/// Host-side raw tensor batch ready to be staged into pinned memory and transferred to GPU.
#[derive(Debug, Clone)]
pub struct HostByteBatch {
    /// Raw native-endian tensor bytes matching `shape` and `dtype`.
    pub bytes: Vec<u8>,
    /// Target tensor shape.
    pub shape: Shape,
    /// Target tensor dtype.
    pub dtype: DType,
}

impl HostByteBatch {
    /// Creates a [`HostByteBatch`] from a slice of `f32` scalars.
    #[must_use]
    pub fn from_f32(data: &[f32], shape: impl Into<Shape>) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        Self {
            bytes,
            shape: shape.into(),
            dtype: DType::F32,
        }
    }

    /// Creates a [`HostByteBatch`] from a slice of `i32` scalars (e.g. packed token IDs).
    #[must_use]
    pub fn from_i32(data: &[i32], shape: impl Into<Shape>) -> Self {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_ne_bytes());
        }
        Self {
            bytes,
            shape: shape.into(),
            dtype: DType::I32,
        }
    }
}

/// Telemetry collected by [`DevicePrefetcher`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    /// Total batches delivered to the compute loop.
    pub batches_delivered: u64,
    /// Cumulative bytes staged through pinned memory and uploaded to the device.
    pub bytes_transferred: u64,
    /// Cumulative host wait time spent waiting on the input iterator / H2D handoff in
    /// microseconds.
    pub wait_us: u64,
}

/// Double-buffered pinned-memory async H2D prefetcher (`clade:PLAN-125` PR-7.1).
///
/// Maintains 2 page-locked [`PinnedHostBuffer`] staging slots and strict cross-stream ordering:
/// - `compute_mark_slot(prev_slot)` is recorded at the **start** of the following `next_batch()`
///   call (after compute kernels consuming `prev_slot` have been enqueued on `compute_stream`).
/// - Before reusing a slot's staging buffer or allocating its device buffer for `transfer_stream`,
///   `transfer_wait_slot(slot)` orders `transfer_stream` after compute's prior consumption of that
///   slot, preventing DMA overwrites of live compute tensors.
/// - [`Drop`] drains any in-flight H2D DMA before releasing its backing [`PooledBuffer`].
pub struct DevicePrefetcher<B: PrimBackend, I> {
    device: Device<B>,
    iter: I,
    pinned_slots: [PinnedHostBuffer; 2],
    in_flight: Option<Result<(usize, Tensor<B>)>>,
    last_delivered_slot: Option<usize>,
    next_slot: usize,
    exhausted: bool,
    stats: PrefetchStats,
}

impl<B: PrimBackend, I> fmt::Debug for DevicePrefetcher<B, I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DevicePrefetcher")
            .field("next_slot", &self.next_slot)
            .field("last_delivered_slot", &self.last_delivered_slot)
            .field("exhausted", &self.exhausted)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend, I> Drop for DevicePrefetcher<B, I> {
    fn drop(&mut self) {
        // Ensure any in-flight H2D transfer completes on the stream before its `PooledBuffer`
        // returns to the allocator pool (prevents dangling DMA writes on early loop break).
        if let Some(Ok(_)) = self.in_flight.take() {
            let _ = self.device.backend().sync_transfer_to_compute();
            let _ = self.device.backend().synchronize_device();
        }
    }
}

impl<B: PrimBackend, I> DevicePrefetcher<B, I>
where
    I: Iterator<Item = Result<HostByteBatch>>,
{
    /// Creates a [`DevicePrefetcher`] pre-allocating two pinned staging buffers of `initial_cap`
    /// bytes and immediately launching async H2D prefetch for batch 0.
    ///
    /// # Errors
    /// Propagates pinned-host allocation or initial batch prefetch errors.
    pub fn new(device: Device<B>, iter: I, initial_cap: usize) -> Result<Self> {
        let cap = initial_cap.max(4096);
        let p0 = device
            .backend()
            .alloc_pinned_host(cap)
            .map_err(|e| DataError::InvalidData(format!("alloc_pinned_host(0) failed: {e}")))?;
        let p1 = device
            .backend()
            .alloc_pinned_host(cap)
            .map_err(|e| DataError::InvalidData(format!("alloc_pinned_host(1) failed: {e}")))?;
        let mut prefetcher = Self {
            device,
            iter,
            pinned_slots: [p0, p1],
            in_flight: None,
            last_delivered_slot: None,
            next_slot: 0,
            exhausted: false,
            stats: PrefetchStats::default(),
        };
        prefetcher.prefetch_one();
        // Propagate immediate failure on batch 0 construction without consuming an `Ok` batch.
        if matches!(prefetcher.in_flight, Some(Err(_)))
            && let Some(Err(e)) = prefetcher.in_flight.take()
        {
            return Err(e);
        }
        Ok(prefetcher)
    }

    /// Cumulative prefetch telemetry.
    #[must_use]
    pub const fn stats(&self) -> PrefetchStats {
        self.stats
    }

    fn prefetch_one(&mut self) {
        if self.exhausted {
            return;
        }
        let Some(item_res) = self.iter.next() else {
            self.exhausted = true;
            return;
        };
        let res = self.stage_batch(item_res);
        self.in_flight = Some(res);
    }

    fn stage_batch(&mut self, item_res: Result<HostByteBatch>) -> Result<(usize, Tensor<B>)> {
        let batch = item_res?;
        let byte_len = batch.bytes.len();
        let expected_bytes = batch.shape.numel().saturating_mul(batch.dtype.byte_size());
        if byte_len != expected_bytes {
            return Err(DataError::InvalidData(format!(
                "HostByteBatch byte len {byte_len} != shape {:?} * {:?} ({expected_bytes})",
                batch.shape.dims(),
                batch.dtype
            )));
        }

        let slot = self.next_slot;
        self.next_slot ^= 1;
        let backend = self.device.backend();

        // Grow pinned staging buffer if a larger bucket arrives.
        if self.pinned_slots[slot].len_bytes() < byte_len {
            let new_cap = byte_len.next_power_of_two().max(4096);
            self.pinned_slots[slot] = backend
                .alloc_pinned_host(new_cap)
                .map_err(|e| DataError::InvalidData(format!("grow pinned slot failed: {e}")))?;
        }

        // Order auxiliary transfer stream after compute's prior consumption of `slot` (and after
        // any compute-side buffer recycle into the shared allocator pool).
        backend
            .transfer_wait_slot(slot)
            .map_err(|e| DataError::InvalidData(format!("transfer_wait_slot failed: {e}")))?;

        let dst_pinned = self.pinned_slots[slot]
            .as_mut_bytes()
            .get_mut(..byte_len)
            .ok_or_else(|| DataError::InvalidData("pinned slot slice out of bounds".to_owned()))?;
        dst_pinned.copy_from_slice(&batch.bytes);

        // Allocate a fresh device buffer (if compute just returned one to the shared pool,
        // `transfer_wait_slot` above ordered transfer_stream after compute's release).
        let mut dev_pb: PooledBuffer<B> = self
            .device
            .allocator()
            .alloc(byte_len.max(4), self.device.placement())
            .map_err(|e| DataError::InvalidData(format!("device alloc failed: {e}")))?;
        if byte_len > 0 {
            backend
                .write_device_bytes_pinned_async(
                    dev_pb.buffer_mut(),
                    0,
                    &self.pinned_slots[slot],
                    byte_len,
                )
                .map_err(|e| {
                    DataError::InvalidData(format!("write_device_bytes_pinned_async failed: {e}"))
                })?;
        }
        let tensor = Tensor::from_storage(
            self.device.clone(),
            Arc::new(dev_pb),
            Layout::contiguous(batch.shape),
            batch.dtype,
        )
        .map_err(|e| DataError::InvalidData(format!("Tensor::from_storage failed: {e}")))?;

        self.stats.bytes_transferred = self.stats.bytes_transferred.saturating_add(byte_len as u64);
        Ok((slot, tensor))
    }

    /// Returns the next prefetched device [`Tensor`], recording compute completion on the
    /// previously delivered slot, synchronizing the compute stream with the ready transfer
    /// stream (zero host CPU stall on CUDA), and immediately launching prefetch of the
    /// following batch onto the alternate slot.
    pub fn next_batch(&mut self) -> Option<Result<Tensor<B>>> {
        let t0 = Instant::now();
        // Record compute-stream completion for the *previous* batch now that the caller has
        // enqueued compute kernels consuming it.
        if let Some(prev_slot) = self.last_delivered_slot.take()
            && let Err(e) = self.device.backend().compute_mark_slot(prev_slot)
        {
            return Some(Err(DataError::InvalidData(format!(
                "compute_mark_slot({prev_slot}) failed: {e}"
            ))));
        }

        let ready = self.in_flight.take()?;
        let (slot, ready_tensor) = match ready {
            Ok(pair) => pair,
            Err(e) => {
                // Still attempt to advance prefetch for subsequent batches if caller continues.
                self.prefetch_one();
                return Some(Err(e));
            }
        };

        // Order compute stream after auxiliary transfer stream for `ready_tensor` (GPU-side wait).
        if let Err(e) = self.device.backend().sync_transfer_to_compute() {
            return Some(Err(DataError::InvalidData(format!(
                "sync_transfer_to_compute failed: {e}"
            ))));
        }
        self.last_delivered_slot = Some(slot);

        // Immediately overlap H2D prefetch for batch k+1 onto the alternate slot. Any error from
        // batch k+1 is stored in `self.in_flight` and surfaced on the *next* `next_batch()` call
        // so valid `ready_tensor` (batch k) is never discarded!
        self.prefetch_one();

        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.stats.batches_delivered = self.stats.batches_delivered.saturating_add(1);
        self.stats.wait_us = self.stats.wait_us.saturating_add(elapsed_us);
        Some(Ok(ready_tensor))
    }
}

impl<B: PrimBackend, I> Iterator for DevicePrefetcher<B, I>
where
    I: Iterator<Item = Result<HostByteBatch>>,
{
    type Item = Result<Tensor<B>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch()
    }
}

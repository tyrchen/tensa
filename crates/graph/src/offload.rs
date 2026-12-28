//! Single-GPU Async Double-Buffered Pinned CPU Offload & Apple Silicon Unified-Memory Zero-Copy
//! (`clade:DES-497` M2-PR2, `clade:DES-545` §3.2, `clade:PLAN-125` PR-7.1).
//!
//! - On **discrete GPUs (CUDA)**: stages offloaded optimizer states / frozen weights / activations
//!   in page-locked [`PinnedHostBuffer`] RAM at native element byte size (no 2× BF16->F32 bloat)
//!   and overlaps async H2D prefetch & D2H offload with compute using `transfer_stream` + double-
//!   buffered slot synchronization (`transfer_wait_slot` / `sync_transfer_to_compute` /
//!   `compute_mark_slot`).
//! - On **Apple Silicon Metal & CPU**: detects unified memory (`DeviceKind::Metal |
//!   DeviceKind::Cpu`) and turns [`CpuOffloadManager::offload_async`] / [`Self::prefetch_async`]
//!   into an O(1) zero-copy no-op handle, eliminating redundant host memcpy overhead.
#![forbid(unsafe_code)]

use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use tensa_core::{DType, DeviceKind, PinnedHostBuffer};
use tensa_tensor::{Device, Layout, PooledBuffer, PrimBackend, Shape, Tensor};

use crate::error::Result;

/// Host-side FP32 offloaded tensor payload (kept for backwards compatibility with legacy callers).
#[derive(Debug, Clone)]
pub struct OffloadedTensor {
    /// Original tensor shape.
    pub shape: Shape,
    /// Original element dtype.
    pub dtype: DType,
    /// Raw FP32 host backing storage.
    pub host_f32: Vec<f32>,
    /// Logical byte size on device.
    pub device_bytes: usize,
}

/// Native-dtype async offloaded handle (`clade:PLAN-125` PR-7.1):
/// - Zero-copy tensor alias on Apple Silicon Metal / CPU unified memory;
/// - Page-locked [`PinnedHostBuffer`] holding exact native bytes (`F32`/`BF16`/`F16`/`U8`) on
///   discrete CUDA GPUs.
pub enum AsyncOffloadedTensor<B: PrimBackend> {
    /// Unified-memory zero-copy handle (Metal / CPU): zero copies, zero PCIe transfer.
    UnifiedZeroCopy(Tensor<B>),
    /// Page-locked host buffer storing exact native device bytes for DMA H2D/D2H.
    PinnedHost {
        /// Original tensor shape.
        shape: Shape,
        /// Original tensor element dtype.
        dtype: DType,
        /// Page-locked host buffer.
        pinned: PinnedHostBuffer,
        /// Exact logical byte length.
        byte_len: usize,
    },
}

impl<B: PrimBackend> fmt::Debug for AsyncOffloadedTensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnifiedZeroCopy(t) => f
                .debug_struct("AsyncOffloadedTensor::UnifiedZeroCopy")
                .field("shape", t.shape())
                .field("dtype", &t.dtype())
                .finish(),
            Self::PinnedHost {
                shape,
                dtype,
                byte_len,
                ..
            } => f
                .debug_struct("AsyncOffloadedTensor::PinnedHost")
                .field("shape", shape)
                .field("dtype", dtype)
                .field("byte_len", byte_len)
                .finish(),
        }
    }
}

impl<B: PrimBackend> AsyncOffloadedTensor<B> {
    /// Returns `true` when this handle is a zero-copy unified-memory reference.
    #[must_use]
    pub const fn is_zero_copy(&self) -> bool {
        matches!(self, Self::UnifiedZeroCopy(_))
    }

    /// Logical byte size of the offloaded tensor.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::UnifiedZeroCopy(t) => t.numel().saturating_mul(t.dtype().byte_size()),
            Self::PinnedHost { byte_len, .. } => *byte_len,
        }
    }
}

/// Runtime telemetry for [`CpuOffloadManager`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffloadStats {
    /// Cumulative bytes offloaded from device to host RAM.
    pub bytes_offloaded: u64,
    /// Cumulative bytes prefetched from host RAM back onto device.
    pub bytes_prefetched: u64,
    /// Cumulative unified-memory zero-copy no-op offload/prefetch operations.
    pub zero_copy_hits: u64,
    /// `true` when running on Apple Silicon / CPU unified memory (zero PCIe bottleneck).
    pub is_unified_memory: bool,
}

/// Manages single-GPU CPU offloading and double-buffered pinned-DMA layer prefetching.
#[derive(Debug, Clone)]
pub struct CpuOffloadManager<B: PrimBackend> {
    device: Device<B>,
    is_unified: bool,
    force_pinned_offload: bool,
    bytes_offloaded: Arc<AtomicU64>,
    bytes_prefetched: Arc<AtomicU64>,
    zero_copy_hits: Arc<AtomicU64>,
}

/// Handle for an in-flight asynchronous prefetch launched by
/// [`CpuOffloadManager::launch_prefetch_async`], allowing compute on layer `L` to overlap with
/// H2D DMA for layer `L+1` before calling [`Self::wait_for_compute`].
#[derive(Debug)]
pub struct InFlightPrefetch<B: PrimBackend> {
    device: Device<B>,
    tensor: Tensor<B>,
    needs_transfer_sync: bool,
}

impl<B: PrimBackend> InFlightPrefetch<B> {
    /// Orders `compute_stream` after the auxiliary `transfer_stream` (GPU-side event wait, zero
    /// CPU stall on CUDA) and delivers the ready device [`Tensor`].
    ///
    /// # Errors
    /// Propagates stream synchronization errors.
    pub fn wait_for_compute(self) -> Result<Tensor<B>> {
        if self.needs_transfer_sync {
            self.device.backend().sync_transfer_to_compute()?;
        }
        Ok(self.tensor)
    }
}

impl<B: PrimBackend> CpuOffloadManager<B> {
    /// Creates an offload manager bound to `device`, automatically detecting discrete GPU vs
    /// unified memory.
    #[must_use]
    pub fn new(device: Device<B>) -> Self {
        let is_unified = matches!(
            device.backend().caps().kind,
            DeviceKind::Metal | DeviceKind::Cpu
        );
        Self {
            device,
            is_unified,
            force_pinned_offload: false,
            bytes_offloaded: Arc::new(AtomicU64::new(0)),
            bytes_prefetched: Arc::new(AtomicU64::new(0)),
            zero_copy_hits: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Forces the pinned-host async path even on unified-memory backends (useful for testing
    /// discrete-GPU pinned DMA logic on CPU/Metal).
    #[must_use]
    pub const fn with_force_pinned_offload(mut self, force: bool) -> Self {
        self.force_pinned_offload = force;
        self
    }

    /// Returns `true` when the active device shares unified host/GPU memory (Apple Silicon / CPU).
    #[must_use]
    pub const fn is_unified_memory(&self) -> bool {
        self.is_unified
    }

    /// Native-dtype async offload (`clade:PLAN-125` PR-7.1):
    /// - On Metal/CPU unified memory (unless `force_pinned_offload` is set): O(1) zero-copy no-op.
    /// - On discrete CUDA GPUs: copies exact native bytes via `read_device_bytes_pinned_async` into
    ///   a page-locked [`PinnedHostBuffer`].
    ///
    /// # Errors
    /// Propagates flush, pinned allocation, or D2H transfer errors.
    pub fn offload_async(&self, tensor: &Tensor<B>) -> Result<AsyncOffloadedTensor<B>> {
        if self.is_unified && !self.force_pinned_offload {
            self.zero_copy_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(AsyncOffloadedTensor::UnifiedZeroCopy(tensor.clone()));
        }
        let cont = tensor.contiguous()?;
        self.device.flush()?;
        let backend = self.device.backend();
        // Order `transfer_stream` after `compute_stream` so async D2H never reads unfinished
        // device bytes on discrete CUDA GPUs.
        backend.compute_mark_slot(0)?;
        backend.transfer_wait_slot(0)?;
        let byte_len = cont.numel().saturating_mul(cont.dtype().byte_size());
        let mut pinned = backend.alloc_pinned_host(byte_len)?;
        if byte_len > 0 {
            let offset_bytes = cont
                .layout()
                .offset_elems()
                .saturating_mul(cont.dtype().byte_size());
            backend.read_device_bytes_pinned_async(
                cont.storage().buffer(),
                offset_bytes,
                &mut pinned,
                byte_len,
            )?;
        }
        self.bytes_offloaded
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        Ok(AsyncOffloadedTensor::PinnedHost {
            shape: cont.shape().clone(),
            dtype: cont.dtype(),
            pinned,
            byte_len,
        })
    }

    /// Launches non-blocking async H2D prefetch on `transfer_stream` (`slot & 1`) without
    /// stalling `compute_stream`, returning an [`InFlightPrefetch`] handle for true layer-L /
    /// layer-(L+1) compute-DMA overlap (`clade:PLAN-125` PR-7.1).
    ///
    /// Call [`Self::mark_slot_consumed`] after compute kernels finish consuming the tensor.
    ///
    /// # Errors
    /// Propagates allocation or H2D DMA errors.
    pub fn launch_prefetch_async(
        &self,
        slot: usize,
        offloaded: &AsyncOffloadedTensor<B>,
    ) -> Result<InFlightPrefetch<B>> {
        match offloaded {
            AsyncOffloadedTensor::UnifiedZeroCopy(t) => {
                self.zero_copy_hits.fetch_add(1, Ordering::Relaxed);
                Ok(InFlightPrefetch {
                    device: self.device.clone(),
                    tensor: t.clone(),
                    needs_transfer_sync: false,
                })
            }
            AsyncOffloadedTensor::PinnedHost {
                shape,
                dtype,
                pinned,
                byte_len,
            } => {
                let backend = self.device.backend();
                backend.transfer_wait_slot(slot)?;
                let mut dev_pb: PooledBuffer<B> = self
                    .device
                    .allocator()
                    .alloc((*byte_len).max(4), self.device.placement())?;
                if *byte_len > 0 {
                    backend.write_device_bytes_pinned_async(
                        dev_pb.buffer_mut(),
                        0,
                        pinned,
                        *byte_len,
                    )?;
                }
                self.bytes_prefetched
                    .fetch_add(*byte_len as u64, Ordering::Relaxed);
                let tensor = Tensor::from_storage(
                    self.device.clone(),
                    Arc::new(dev_pb),
                    Layout::contiguous(shape.clone()),
                    *dtype,
                )?;
                Ok(InFlightPrefetch {
                    device: self.device.clone(),
                    tensor,
                    needs_transfer_sync: true,
                })
            }
        }
    }

    /// Records compute-stream completion for `slot` after compute kernels finish reading a
    /// prefetched tensor, safely releasing `slot` for future async H2D reuse.
    ///
    /// # Errors
    /// Propagates stream event recording errors.
    pub fn mark_slot_consumed(&self, slot: usize) -> Result<()> {
        self.device.backend().compute_mark_slot(slot)?;
        Ok(())
    }

    /// Native-dtype double-buffered async prefetch convenience wrapper launching H2D DMA and
    /// immediately ordering `compute_stream` after `transfer_stream` (`clade:PLAN-125` PR-7.1).
    ///
    /// # Errors
    /// Propagates allocation, H2D DMA, or stream synchronization errors.
    pub fn prefetch_async(
        &self,
        slot: usize,
        offloaded: &AsyncOffloadedTensor<B>,
    ) -> Result<Tensor<B>> {
        self.launch_prefetch_async(slot, offloaded)?
            .wait_for_compute()
    }

    /// Legacy host-FP32 offload retained for backwards compatibility with existing callers.
    ///
    /// # Errors
    /// Propagates device-to-host readback errors.
    pub fn offload(&self, tensor: &Tensor<B>) -> Result<OffloadedTensor> {
        let host_f32 = tensor.to_vec_f32()?;
        let device_bytes = tensor.numel() * tensor.dtype().byte_size().max(4);
        self.bytes_offloaded
            .fetch_add(device_bytes as u64, Ordering::Relaxed);
        Ok(OffloadedTensor {
            shape: tensor.shape().clone(),
            dtype: tensor.dtype(),
            host_f32,
            device_bytes,
        })
    }

    /// Legacy host-FP32 prefetch retained for backwards compatibility with existing callers.
    ///
    /// # Errors
    /// Propagates allocation, H2D upload, or cast errors.
    pub fn prefetch(&self, offloaded: &OffloadedTensor) -> Result<Tensor<B>> {
        let t_f32 =
            Tensor::from_slice_f32(&self.device, &offloaded.host_f32, offloaded.shape.clone())?;
        self.bytes_prefetched
            .fetch_add(offloaded.device_bytes as u64, Ordering::Relaxed);
        if offloaded.dtype == DType::F32 {
            Ok(t_f32)
        } else {
            Ok(t_f32.to_dtype(offloaded.dtype)?)
        }
    }

    /// Current offload/prefetch byte telemetry.
    #[must_use]
    pub fn stats(&self) -> OffloadStats {
        OffloadStats {
            bytes_offloaded: self.bytes_offloaded.load(Ordering::Relaxed),
            bytes_prefetched: self.bytes_prefetched.load(Ordering::Relaxed),
            zero_copy_hits: self.zero_copy_hits.load(Ordering::Relaxed),
            is_unified_memory: self.is_unified,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;

    use super::*;

    #[test]
    fn test_async_offload_uma_zero_copy_and_pinned_roundtrip() {
        let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
        let vals: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 4.0).collect();
        let src = Tensor::from_slice_f32(&dev, &vals, [4, 8]).expect("src");

        // 1. Default on CPU (UMA): zero-copy O(1) fast path
        let uma_mgr = CpuOffloadManager::new(dev.clone());
        let h_uma = uma_mgr.offload_async(&src).expect("offload uma");
        assert!(h_uma.is_zero_copy());
        let restored_uma = uma_mgr.prefetch_async(0, &h_uma).expect("prefetch uma");
        assert_eq!(restored_uma.to_vec_f32().expect("vec"), vals);
        let st_uma = uma_mgr.stats();
        assert!(st_uma.is_unified_memory);
        assert_eq!(st_uma.zero_copy_hits, 2);
        assert_eq!(st_uma.bytes_offloaded, 0);

        // 2. Forced discrete pinned-memory path: native-dtype async DMA roundtrip
        let pin_mgr = CpuOffloadManager::new(dev).with_force_pinned_offload(true);
        let h_pin = pin_mgr.offload_async(&src).expect("offload pin");
        assert!(!h_pin.is_zero_copy());
        let restored_pin = pin_mgr.prefetch_async(1, &h_pin).expect("prefetch pin");
        assert_eq!(restored_pin.dims(), &[4, 8]);
        assert_eq!(restored_pin.to_vec_f32().expect("vec"), vals);
        let st_pin = pin_mgr.stats();
        assert_eq!(st_pin.zero_copy_hits, 0);
        assert_eq!(st_pin.bytes_offloaded, 32 * 4);
        assert_eq!(st_pin.bytes_prefetched, 32 * 4);
    }
}

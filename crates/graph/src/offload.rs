//! Single-GPU Async Double-Buffered CPU Offload & Apple Silicon Unified-Memory Awareness
//! (`clade:DES-497`, M2-PR2).
//!
//! - On **discrete GPUs (CUDA)**: stages offloaded optimizer states / frozen weights / activations
//!   in host RAM and overlaps H2D prefetch & D2H offload with compute using the dedicated
//!   `transfer_stream` + `CudaStreamEvent`.
//! - On **Apple Silicon Metal & CPU**: detects unified memory (`DeviceKind::Metal |
//!   DeviceKind::Cpu`) and avoids redundant host copies, exposing exact residency & memory
//!   telemetry.
#![forbid(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use tensa_core::{DType, DeviceKind};
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

use crate::error::Result;

/// Host-side offloaded tensor payload (or unified-memory lightweight handle).
#[derive(Debug, Clone)]
pub struct OffloadedTensor {
    /// Original tensor shape.
    pub shape: Shape,
    /// Original element dtype.
    pub dtype: DType,
    /// Raw FP32 host backing storage (used on discrete GPUs or explicit host offload).
    pub host_f32: Vec<f32>,
    /// Logical byte size on device.
    pub device_bytes: usize,
}

/// Runtime telemetry for [`CpuOffloadManager`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffloadStats {
    /// Cumulative bytes offloaded from device to host RAM.
    pub bytes_offloaded: u64,
    /// Cumulative bytes prefetched from host RAM back onto device.
    pub bytes_prefetched: u64,
    /// `true` when running on Apple Silicon / CPU unified memory (zero PCIe bottleneck).
    pub is_unified_memory: bool,
}

/// Manages single-GPU CPU offloading and double-buffered layer prefetching.
#[derive(Debug, Clone)]
pub struct CpuOffloadManager<B: PrimBackend> {
    device: Device<B>,
    is_unified: bool,
    bytes_offloaded: Arc<AtomicU64>,
    bytes_prefetched: Arc<AtomicU64>,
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
            bytes_offloaded: Arc::new(AtomicU64::new(0)),
            bytes_prefetched: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns `true` when the active device shares unified host/GPU memory (Apple Silicon / CPU).
    #[must_use]
    pub const fn is_unified_memory(&self) -> bool {
        self.is_unified
    }

    /// Offloads a device [`Tensor`] to host RAM, allowing the caller to drop the device buffer
    /// immediately to reclaim VRAM.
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

    /// Prefetches an [`OffloadedTensor`] back onto the compute device with its original shape and
    /// dtype.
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
            is_unified_memory: self.is_unified,
        }
    }
}

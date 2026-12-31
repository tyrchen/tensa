//! Shared DRY test fixtures and helpers for `tensa-ops` inference E2E parity tests.
#![allow(dead_code, clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, DeviceBuffer};
#[cfg(feature = "cuda")]
pub use tensa_cuda::CudaContext as TestBackend;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub use tensa_metal::MetalContext as TestBackend;
#[cfg(feature = "cuda")]
pub use tensa_ops::cuda::SharedOpsLibrary;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub use tensa_ops::metal::SharedOpsLibrary;

pub fn try_new_ctx() -> Option<Arc<TestBackend>> {
    #[cfg(feature = "cuda")]
    {
        match TestBackend::with_ordinal(0) {
            Ok(ctx) => Some(Arc::new(ctx)),
            Err(tensa_core::BackendError::NoDevice) => None,
            Err(err) => panic!("unexpected cuda context error: {err}"),
        }
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        Some(Arc::new(TestBackend::new().expect("metal context")))
    }
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }
}

pub fn f32_to_bf16_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
    }
    out
}

pub fn bf16_slice_to_bytes(xs: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn u32_bytes(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn read_f32<B: Backend>(buf: &B::Buffer) -> Vec<f32> {
    let raw = buf.to_vec().expect("read_f32");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub fn read_bf16<B: Backend>(buf: &B::Buffer) -> Vec<f32> {
    let raw = buf.to_vec().expect("read_bf16");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

pub fn alloc_sentinel_bf16<B: Backend>(dev: &B, elems: usize, sentinel: f32) -> B::Buffer {
    let pat = bf16::from_f32(sentinel).to_le_bytes();
    let mut bytes = Vec::with_capacity(elems * 2);
    for _ in 0..elems {
        bytes.extend_from_slice(&pat);
    }
    dev.device_buffer_from_slice(&bytes)
        .expect("alloc_sentinel_bf16")
}

pub fn alloc_sentinel_f32<B: Backend>(dev: &B, elems: usize, sentinel: f32) -> B::Buffer {
    let pat = sentinel.to_le_bytes();
    let mut bytes = Vec::with_capacity(elems * 4);
    for _ in 0..elems {
        bytes.extend_from_slice(&pat);
    }
    dev.device_buffer_from_slice(&bytes)
        .expect("alloc_sentinel_f32")
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

//! Re-exports shared GPU buffer and view handles along with Unlimited-SVG's [`StorageMode`]
//! placement alias (`clade:DES-401`, `clade:RFC-109`).

use tensa_core::Placement;
pub use tensa_core::{DeviceBuffer, DeviceView};
#[cfg(feature = "cuda")]
pub use tensa_cuda::{CudaBuffer as MetalBuffer, CudaView as BufferView};
#[cfg(not(feature = "cuda"))]
pub use tensa_metal::{BufferView, MetalBuffer};

/// Storage placement for a [`MetalBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// Unified CPU+GPU shared memory (zero-copy host read/write on Apple Silicon / CUDA managed).
    Shared,
    /// GPU-private memory (highest hardware compression & bandwidth for weights / KV cache).
    Private,
    /// GPU-private memory with `HazardTrackingModeUntracked` for concurrent encoders with
    /// explicit buffer memory barriers.
    PrivateUntracked,
}

impl StorageMode {
    /// Converts into the backend-neutral [`tensa_core::Placement`].
    #[must_use]
    pub const fn into_placement(self) -> Placement {
        match self {
            Self::Shared => Placement::Host,
            Self::Private => Placement::Device,
            Self::PrivateUntracked => Placement::DeviceUntracked,
        }
    }
}

impl From<StorageMode> for Placement {
    fn from(mode: StorageMode) -> Self {
        mode.into_placement()
    }
}

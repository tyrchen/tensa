//! Reusable recording storage, launch parameter packing, and environment flags for
//! [`super::CommandBatch`].

use std::{
    collections::HashSet,
    ops::Range,
    sync::{Arc, OnceLock},
};

use cudarc::driver::sys;
use tensa_core::{
    DType, Fp8GemmDescriptor, GemmDescriptor, StridedBmmDescriptor, cuda_launch_args,
};

use super::CommandBatch;
use crate::{
    buffer::Allocation,
    graph::{DagEvent, Launch, OpOrder},
};

pub(super) fn profile_kernels_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TENSA_CUDA_PROFILE_KERNELS")
            .is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.is_empty())
    })
}

pub(super) fn trace_launch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TENSA_CUDA_TRACE_LAUNCH")
            .is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.is_empty())
    })
}

/// Minimum MACs (`M * N * K`) above which CUDA `CommandBatch::try_encode_gemm` routes to
/// `cuBLASLt` Tensor Cores instead of NVRTC kernels (16-bit BF16/F16).
pub(super) const CUBLASLT_MIN_MACS: u64 = 32_768;
/// Minimum MACs (`M * N * K`) for FP32/TF32 `cuBLASLt` GEMM routing (covers RGB 3×3 convolutions,
/// narrow LoRA projections, and small-channel vision layers).
pub(super) const CUBLASLT_F32_MIN_MACS: u64 = 16_384;

/// One recorded `cublasLtMatmul` invocation interleaved at a specific kernel launch index.
#[derive(Clone, Copy)]
pub(super) enum RecordedCublasKind {
    Gemm {
        a_scale_ptr: Option<sys::CUdeviceptr>,
        b_scale_ptr: Option<sys::CUdeviceptr>,
        bias_ptr: Option<sys::CUdeviceptr>,
        desc: GemmDescriptor,
    },
    StridedBmm {
        desc: StridedBmmDescriptor,
        in_dtype: DType,
        out_dtype: DType,
    },
    Fp8GemmEx {
        a_scale_ptr: sys::CUdeviceptr,
        b_scale_ptr: sys::CUdeviceptr,
        bias_ptr: Option<sys::CUdeviceptr>,
        amax_d_ptr: Option<sys::CUdeviceptr>,
        desc: Fp8GemmDescriptor,
    },
}

#[derive(Clone, Copy)]
pub(super) struct RecordedCublasLt {
    pub(super) launch_index: usize,
    pub(super) a_ptr: sys::CUdeviceptr,
    pub(super) b_ptr: sys::CUdeviceptr,
    pub(super) c_ptr: sys::CUdeviceptr,
    pub(super) kind: RecordedCublasKind,
}

/// Largest uniform accepted by [`KernelEncoder::set_bytes`] (CUDA's kernel parameter space is
/// 4 KiB; the Qwen4 uniforms are far smaller).
pub(super) const MAX_UNIFORM_BYTES: usize = 256;
/// CUDA's limit on `gridDim.y` and `gridDim.z`.
pub(super) const MAX_GRID_YZ: u32 = 65_535;
/// CUDA's limit on `gridDim.x`.
pub(super) const MAX_GRID_X: u32 = i32::MAX as u32;
/// CUDA's limit on threads per block.
pub(super) const MAX_BLOCK_THREADS: usize = 1024;

/// One bound kernel argument.
#[derive(Clone, Copy)]
pub(super) enum Slot {
    Unbound,
    Ptr(sys::CUdeviceptr),
    /// `len` bytes stored at byte offset `start` of `CommandBatch::uniforms`.
    Bytes {
        start: usize,
        len: usize,
    },
}

/// Reusable heap storage pooled across [`CommandBatch`] instances on a [`CudaContext`],
/// avoiding per-step allocation/deallocation of the recording vectors.
#[derive(Default)]
pub(crate) struct BatchStorage {
    pub(super) slots: Vec<Slot>,
    /// Bytes of every uniform set on this batch, referenced by `Slot::Bytes`.
    pub(super) uniforms: Vec<u8>,
    /// Kernel parameter storage (8-byte aligned words) for every recorded launch.
    pub(super) args: Vec<u64>,
    /// Word offset of each kernel parameter, indexed by `Launch::params`.
    pub(super) param_offsets: Vec<usize>,
    pub(super) launches: Vec<Launch>,
    /// Optional per-launch kernel names recorded only when `TENSA_CUDA_PROFILE_KERNELS=1`.
    pub(super) launch_names: Vec<Arc<str>>,
    /// Interleaved `cuBLASLt` GEMM operations ordered by `launch_index`.
    pub(super) cublaslt_ops: Vec<RecordedCublasLt>,
    /// Unified interleaved order of custom kernel launches and `cuBLASLt` ops.
    pub(super) op_order: Vec<OpOrder>,
    /// Ordered DAG synchronization events `(op_seq_index, event)` (barriers and parallel
    /// fork/join branches).
    pub(super) dag_events: Vec<(usize, DagEvent)>,
    /// Multi-stream fork/join events indexed by `(launch_index, cublaslt_op_index)` so
    /// interleaved compute kernels AND `cuBLASLt` GEMMs execute concurrently across auxiliary
    /// streams (and capture into multi-branch CUDA Graphs).
    pub(super) stream_events: Vec<(usize, usize, DagEvent)>,
    /// Pointer-identity dedup set for Tier 2 `Placement::Host` allocations bound to this batch.
    pub(super) tracked_mirror_ids: HashSet<usize>,
    /// Deduplicated Tier 2 `Placement::Host` allocations that may be mutated by GPU launches in
    /// this batch and therefore must be marked `dev_dirty` at submission.
    pub(super) tracked_mirrors_rw: Vec<Arc<Allocation>>,
}

impl BatchStorage {
    pub(super) fn with_capacity() -> Self {
        Self {
            slots: Vec::with_capacity(16),
            uniforms: Vec::with_capacity(16_384),
            args: Vec::with_capacity(16_384),
            param_offsets: Vec::with_capacity(8_192),
            launches: Vec::with_capacity(640),
            launch_names: Vec::new(),
            cublaslt_ops: Vec::with_capacity(64),
            op_order: Vec::with_capacity(704),
            dag_events: Vec::with_capacity(768),
            stream_events: Vec::with_capacity(64),
            tracked_mirror_ids: HashSet::with_capacity(32),
            tracked_mirrors_rw: Vec::with_capacity(32),
        }
    }

    pub(super) fn clear(&mut self) {
        self.slots.clear();
        self.uniforms.clear();
        self.args.clear();
        self.param_offsets.clear();
        self.launches.clear();
        self.launch_names.clear();
        self.cublaslt_ops.clear();
        self.op_order.clear();
        self.dag_events.clear();
        self.stream_events.clear();
        self.tracked_mirror_ids.clear();
        self.tracked_mirrors_rw.clear();
    }

    /// Appends the parameters of one launch: the leading arguments every kernel declares
    /// ([`tensa_core::CUDA_LAUNCH_PARAMS`]), then every bound slot in index order. Returns their
    /// range in `param_offsets`.
    pub(super) fn push_launch_params(
        &mut self,
        threads: [u32; 3],
        block_offset: [u32; 3],
    ) -> Range<usize> {
        let first = self.param_offsets.len();
        for words in cuda_launch_args(threads, block_offset) {
            CommandBatch::push_u32x4(&mut self.args, &mut self.param_offsets, words);
        }
        for slot in &self.slots {
            match *slot {
                Slot::Ptr(ptr) => {
                    CommandBatch::push_u64(&mut self.args, &mut self.param_offsets, ptr);
                }
                Slot::Bytes { start, len } => {
                    let bytes = self.uniforms.get(start..start + len).unwrap_or_default();
                    CommandBatch::push_param(&mut self.args, &mut self.param_offsets, bytes);
                }
                Slot::Unbound => {}
            }
        }
        first..self.param_offsets.len()
    }
}

// SAFETY: `BatchStorage` only holds raw `CUfunction` handles in `launches` while a `CommandBatch`
// is actively recording; the pool stores it cleared, and CUDA driver function handles are not tied
// to the thread that loaded them.
#[allow(unsafe_code)]
unsafe impl Send for BatchStorage {}

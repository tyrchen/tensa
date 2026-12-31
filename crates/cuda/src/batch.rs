//! Stream-ordered CUDA command lists (`clade:DES-439` §4.2).
//!
//! A [`CommandBatch`] records launches like a Metal compute encoder and submits them to the
//! context's stream on commit, so host writes made between recording and commit are visible to the
//! kernels exactly as on Metal. A batch whose launch sequence recurs is replayed as a CUDA graph
//! (see [`crate::graph`]); other batches issue their launches in order on the stream, which
//! satisfies every barrier the caller places.

use std::{
    collections::{HashMap, HashSet},
    ffi::c_void,
    fmt,
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    ptr,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

fn profile_kernels_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TENSA_CUDA_PROFILE_KERNELS")
            .is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.is_empty())
    })
}

fn trace_launch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TENSA_CUDA_TRACE_LAUNCH")
            .is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.is_empty())
    })
}

use cudarc::driver::{CudaEvent, CudaModule, CudaStream, result, sys};
use tensa_core::{
    BackendError, BatchOptions, CommandList, DType, DeviceView, Fp8GemmDescriptor, GemmDescriptor,
    GemmLayout, KernelEncoder, PendingWork, Result, StridedBmmDescriptor, cuda_launch_args,
};

use crate::{
    buffer::{Allocation, CudaView, DirtyMirrorRegistry},
    context::{BranchStreams, CudaContext, CudaKernel},
    cublaslt::CublasLtFp8,
    graph::{
        BlasOpKey, DagEvent, GraphCache, Launch, OpOrder, Recorded, StreamBatchKey,
        StreamGraphAction,
    },
};

/// Minimum MACs (`M * N * K`) above which CUDA `CommandBatch::try_encode_gemm` routes to
/// `cuBLASLt` Tensor Cores instead of NVRTC kernels (16-bit BF16/F16).
const CUBLASLT_MIN_MACS: u64 = 32_768;
/// Minimum MACs (`M * N * K`) for FP32/TF32 `cuBLASLt` GEMM routing (covers RGB 3×3 convolutions,
/// narrow LoRA projections, and small-channel vision layers).
const CUBLASLT_F32_MIN_MACS: u64 = 16_384;

/// One recorded `cublasLtMatmul` invocation interleaved at a specific kernel launch index.
#[derive(Clone, Copy)]
enum RecordedCublasKind {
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
struct RecordedCublasLt {
    launch_index: usize,
    a_ptr: sys::CUdeviceptr,
    b_ptr: sys::CUdeviceptr,
    c_ptr: sys::CUdeviceptr,
    kind: RecordedCublasKind,
}

/// Largest uniform accepted by [`KernelEncoder::set_bytes`] (CUDA's kernel parameter space is
/// 4 KiB; the Qwen4 uniforms are far smaller).
const MAX_UNIFORM_BYTES: usize = 256;
/// CUDA's limit on `gridDim.y` and `gridDim.z`.
const MAX_GRID_YZ: u32 = 65_535;
/// CUDA's limit on `gridDim.x`.
const MAX_GRID_X: u32 = i32::MAX as u32;
/// CUDA's limit on threads per block.
const MAX_BLOCK_THREADS: usize = 1024;

/// One bound kernel argument.
#[derive(Clone, Copy)]
enum Slot {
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
    slots: Vec<Slot>,
    /// Bytes of every uniform set on this batch, referenced by `Slot::Bytes`.
    uniforms: Vec<u8>,
    /// Kernel parameter storage (8-byte aligned words) for every recorded launch.
    args: Vec<u64>,
    /// Word offset of each kernel parameter, indexed by `Launch::params`.
    param_offsets: Vec<usize>,
    launches: Vec<Launch>,
    /// Optional per-launch kernel names recorded only when `TENSA_CUDA_PROFILE_KERNELS=1`.
    launch_names: Vec<Arc<str>>,
    /// Interleaved `cuBLASLt` GEMM operations ordered by `launch_index`.
    cublaslt_ops: Vec<RecordedCublasLt>,
    /// Unified interleaved order of custom kernel launches and `cuBLASLt` ops.
    op_order: Vec<OpOrder>,
    /// Ordered DAG synchronization events `(op_seq_index, event)` (barriers and parallel
    /// fork/join branches).
    dag_events: Vec<(usize, DagEvent)>,
    /// Multi-stream fork/join events indexed by `(launch_index, cublaslt_op_index)` so
    /// interleaved compute kernels AND `cuBLASLt` GEMMs execute concurrently across auxiliary
    /// streams (and capture into multi-branch CUDA Graphs).
    stream_events: Vec<(usize, usize, DagEvent)>,
    /// Pointer-identity dedup set for Tier 2 `Placement::Host` allocations bound to this batch.
    tracked_mirror_ids: HashSet<usize>,
    /// Deduplicated Tier 2 `Placement::Host` allocations that may be mutated by GPU launches in
    /// this batch and therefore must be marked `dev_dirty` at submission.
    tracked_mirrors_rw: Vec<Arc<Allocation>>,
}

impl BatchStorage {
    fn with_capacity() -> Self {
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

    fn clear(&mut self) {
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
    fn push_launch_params(&mut self, threads: [u32; 3], block_offset: [u32; 3]) -> Range<usize> {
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

/// Records kernel launches and submits them to the context's stream.
pub struct CommandBatch {
    stream: Arc<CudaStream>,
    branch_streams: Arc<BranchStreams>,
    graphs: Arc<Mutex<GraphCache>>,
    step_capturing: Arc<AtomicBool>,
    step_capture_rw_mirrors: Arc<Mutex<Vec<Weak<Allocation>>>>,
    pool: Arc<Mutex<Option<BatchStorage>>>,
    cublaslt: Arc<Mutex<Option<CublasLtFp8>>>,
    dirty_mirrors: Arc<DirtyMirrorRegistry>,
    compute_capability: (i32, i32),
    cublaslt_enabled: bool,
    allow_tf32: bool,
    retain: bool,
    concurrent: bool,
    kernel: Option<sys::CUfunction>,
    kernel_smem_cap: Option<Arc<std::sync::atomic::AtomicUsize>>,
    kernel_name: Option<Arc<str>>,
    dynamic_smem_bytes: u32,
    storage: BatchStorage,
    /// Primary CUDA module referenced by recorded launches (retained once per batch).
    module: Option<Arc<CudaModule>>,
    /// Any additional modules beyond [`Self::module`] (empty for single-module contexts).
    extra_modules: Vec<Arc<CudaModule>>,
    /// Allocations bound while `retain` is set, kept alive until the batch completes.
    keep_alive: Vec<Arc<Allocation>>,
    dispatch_count: usize,
}

impl Drop for CommandBatch {
    fn drop(&mut self) {
        let mut storage = std::mem::take(&mut self.storage);
        storage.clear();
        if let Ok(mut slot) = self.pool.lock()
            && slot.is_none()
        {
            *slot = Some(storage);
        }
    }
}

impl fmt::Debug for CommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandBatch")
            .field("concurrent", &self.concurrent)
            .field("retain", &self.retain)
            .field("dispatch_count", &self.dispatch_count)
            .finish_non_exhaustive()
    }
}

impl CommandBatch {
    /// Opens an empty batch on `stream`, reusing pooled recording buffers when available.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        stream: Arc<CudaStream>,
        branch_streams: Arc<BranchStreams>,
        graphs: Arc<Mutex<GraphCache>>,
        step_capturing: Arc<AtomicBool>,
        step_capture_rw_mirrors: Arc<Mutex<Vec<Weak<Allocation>>>>,
        pool: Arc<Mutex<Option<BatchStorage>>>,
        cublaslt: Arc<Mutex<Option<CublasLtFp8>>>,
        dirty_mirrors: Arc<DirtyMirrorRegistry>,
        compute_capability: (i32, i32),
        cublaslt_enabled: bool,
        allow_tf32: bool,
        opts: BatchOptions,
    ) -> Self {
        let mut storage = pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or_else(BatchStorage::with_capacity);
        storage.clear();
        Self {
            stream,
            branch_streams,
            graphs,
            step_capturing,
            step_capture_rw_mirrors,
            pool,
            cublaslt,
            dirty_mirrors,
            compute_capability,
            cublaslt_enabled,
            allow_tf32,
            retain: !opts.caller_keeps_alive,
            concurrent: opts.concurrent,
            kernel: None,
            kernel_smem_cap: None,
            kernel_name: None,
            dynamic_smem_bytes: 0,
            storage,
            module: None,
            extra_modules: Vec::new(),
            keep_alive: Vec::new(),
            dispatch_count: 0,
        }
    }

    #[inline]
    fn slot_mut(&mut self, index: usize) -> &mut Slot {
        if index >= self.storage.slots.len() {
            self.storage.slots.resize(index + 1, Slot::Unbound);
        }
        // `resize` above guarantees the index exists.
        &mut self.storage.slots[index]
    }

    /// Records a Tier 2 `Placement::Host` allocation bound for read/write GPU execution so
    /// [`Self::submit`] marks its HBM state authoritative (`dev_dirty`) once launched.
    #[inline]
    fn track_host_mirror_rw(&mut self, alloc: &Arc<Allocation>) {
        if alloc.is_host_mirror() {
            let id = Arc::as_ptr(alloc) as usize;
            if self.storage.tracked_mirror_ids.insert(id) {
                self.storage.tracked_mirrors_rw.push(Arc::clone(alloc));
            }
        }
    }

    /// Appends one `u64` scalar (pointer) as an 8-byte aligned kernel parameter.
    #[inline]
    fn push_u64(args: &mut Vec<u64>, param_offsets: &mut Vec<usize>, word: u64) {
        param_offsets.push(args.len());
        args.push(word);
    }

    /// Appends a 16-byte `uint3` + pad parameter as two native-endian `u64` words.
    #[inline]
    fn push_u32x4(args: &mut Vec<u64>, param_offsets: &mut Vec<usize>, words: [u32; 4]) {
        param_offsets.push(args.len());
        let lo = u64::from(words[0]) | (u64::from(words[1]) << 32);
        let hi = u64::from(words[2]) | (u64::from(words[3]) << 32);
        args.push(lo);
        args.push(hi);
    }

    /// Appends `bytes` as one 8-byte aligned kernel parameter and records its offset.
    fn push_param(args: &mut Vec<u64>, param_offsets: &mut Vec<usize>, bytes: &[u8]) {
        param_offsets.push(args.len());
        let (words, tail) = bytes.as_chunks::<8>();
        args.extend(words.iter().map(|w| u64::from_ne_bytes(*w)));
        if !tail.is_empty() {
            let mut word = [0_u8; 8];
            word[..tail.len()].copy_from_slice(tail);
            args.push(u64::from_ne_bytes(word));
        }
    }

    /// Records the bound kernel over `blocks` blocks of `block` threads covering exactly
    /// `threads` Metal threads, splitting grids taller than CUDA's y/z limits into several launches
    /// that each pass their first block (`q4_block_offset`).
    fn record(
        &mut self,
        blocks: (usize, usize, usize),
        block: (usize, usize, usize),
        threads: (usize, usize, usize),
    ) -> Result<()> {
        let function = self.kernel.ok_or_else(|| BackendError::InvalidArgs {
            kernel: "CommandBatch::dispatch",
            reason: "no kernel bound".to_owned(),
        })?;
        let invalid = |reason: String| BackendError::InvalidArgs {
            kernel: "CommandBatch::dispatch",
            reason,
        };
        let block_threads = block
            .0
            .checked_mul(block.1)
            .and_then(|v| v.checked_mul(block.2));
        if block.0 == 0
            || block.1 == 0
            || block.2 == 0
            || block_threads.is_none_or(|t| t > MAX_BLOCK_THREADS)
        {
            return Err(invalid(format!("invalid threadgroup {block:?}")));
        }
        let to_u32 = |v: usize, what: &str| {
            u32::try_from(v).map_err(|_| invalid(format!("{what} {v} exceeds u32")))
        };
        let blocks = (
            to_u32(blocks.0, "grid.x")?,
            to_u32(blocks.1, "grid.y")?,
            to_u32(blocks.2, "grid.z")?,
        );
        let block = (
            to_u32(block.0, "block.x")?,
            to_u32(block.1, "block.y")?,
            to_u32(block.2, "block.z")?,
        );
        let threads = [
            to_u32(threads.0, "threads.x")?,
            to_u32(threads.1, "threads.y")?,
            to_u32(threads.2, "threads.z")?,
        ];
        if blocks.0 > MAX_GRID_X {
            return Err(invalid(format!("grid.x {} exceeds {MAX_GRID_X}", blocks.0)));
        }
        if blocks.0 == 0 || blocks.1 == 0 || blocks.2 == 0 {
            // Metal treats an empty grid as a no-op.
            self.dispatch_count = self.dispatch_count.saturating_add(1);
            return Ok(());
        }
        let s = &mut self.storage;
        if let Some(i) = s.slots.iter().position(|sl| matches!(sl, Slot::Unbound)) {
            return Err(invalid(format!(
                "argument {i} of {} is not bound",
                s.slots.len()
            )));
        }

        let mut z0 = 0;
        while z0 < blocks.2 {
            let gz = (blocks.2 - z0).min(MAX_GRID_YZ);
            let mut y0 = 0;
            while y0 < blocks.1 {
                let gy = (blocks.1 - y0).min(MAX_GRID_YZ);
                let params = s.push_launch_params(threads, [0, y0, z0]);
                let launch_idx = s.launches.len();
                s.launches.push(Launch {
                    function,
                    grid: (blocks.0, gy, gz),
                    block,
                    shared_mem_bytes: self.dynamic_smem_bytes,
                    params,
                });
                s.op_order.push(OpOrder::Kernel(launch_idx));
                if profile_kernels_enabled() {
                    let name = self
                        .kernel_name
                        .clone()
                        .unwrap_or_else(|| Arc::from("<unknown>"));
                    s.launch_names.push(name);
                }
                y0 += gy;
            }
            z0 += gz;
        }
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(())
    }

    /// Issues every recorded launch and interleaved `cuBLASLt` GEMM on the stream in exact order.
    fn submit(&mut self) -> Result<()> {
        if self.storage.launches.is_empty() && self.storage.cublaslt_ops.is_empty() {
            return Ok(());
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        let stream = self.stream.cu_stream();
        // When an outer whole-step CUDA Graph capture (`StepRunner`) is active on this stream,
        // emit launches and cuBLASLt calls directly onto the capturing stream without attempting
        // nested batch-level `cuStreamBeginCapture` or sub-graph replay. Pending host mirrors were
        // already flushed before `begin_step_graph_capture`; record RW Tier 2 mirrors so every
        // subsequent `replay_step_graph` marks them `dev_dirty`.
        if self.step_capturing.load(Ordering::Acquire) {
            if !self.storage.tracked_mirrors_rw.is_empty() {
                let mut captured = self
                    .step_capture_rw_mirrors
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                for alloc in &self.storage.tracked_mirrors_rw {
                    alloc.mark_device_dirty();
                    captured.push(Arc::downgrade(alloc));
                }
            }
            return self.submit_eager(stream, false);
        }
        // Flush any CPU-dirtied Tier 2 `Placement::Host` mirrors into HBM *before* graph replay,
        // stream graph capture (`cuStreamBeginCapture_v2`), or eager kernel submission so HtoD
        // syncs stay outside captured graphs and every kernel/graph sees the latest CPU writes.
        let keep_alive = self.retain.then_some(&mut self.keep_alive);
        self.dirty_mirrors.flush_all(stream, keep_alive)?;
        for alloc in &self.storage.tracked_mirrors_rw {
            alloc.mark_device_dirty();
        }
        let prof = profile_kernels_enabled();
        let blas_keys: Vec<BlasOpKey> = if !prof && !self.storage.cublaslt_ops.is_empty() {
            self.storage
                .cublaslt_ops
                .iter()
                .map(|op| match op.kind {
                    RecordedCublasKind::Gemm {
                        a_scale_ptr,
                        b_scale_ptr,
                        bias_ptr,
                        desc,
                    } => BlasOpKey {
                        launch_index: op.launch_index,
                        a_ptr: op.a_ptr,
                        b_ptr: op.b_ptr,
                        a_scale_ptr: a_scale_ptr.unwrap_or(0),
                        b_scale_ptr: b_scale_ptr.unwrap_or(0),
                        bias_ptr: bias_ptr.unwrap_or(0),
                        c_ptr: op.c_ptr,
                        layout_tag: match desc.layout {
                            GemmLayout::Nt => 0,
                            GemmLayout::Nn => 1,
                            GemmLayout::Tn => 2,
                        },
                        in_dt_tag: desc.in_dtype as u8,
                        out_dt_tag: desc.out_dtype as u8,
                        m: desc.m,
                        n: desc.n,
                        k: desc.k,
                        alpha_bits: desc.alpha.to_bits(),
                        beta_bits: desc.beta.to_bits(),
                        extra_hash: 0,
                    },
                    RecordedCublasKind::StridedBmm {
                        desc,
                        in_dtype,
                        out_dtype,
                    } => {
                        let mut h = DefaultHasher::new();
                        [
                            desc.batch,
                            desc.heads,
                            desc.a_row_stride,
                            desc.a_batch_stride,
                            desc.a_head_stride,
                            desc.b_row_stride,
                            desc.b_batch_stride,
                            desc.b_head_stride,
                            desc.c_row_stride,
                            desc.c_batch_stride,
                            desc.c_head_stride,
                        ]
                        .hash(&mut h);
                        desc.trans_a.hash(&mut h);
                        desc.trans_b.hash(&mut h);
                        BlasOpKey {
                            launch_index: op.launch_index,
                            a_ptr: op.a_ptr,
                            b_ptr: op.b_ptr,
                            a_scale_ptr: 0,
                            b_scale_ptr: 0,
                            bias_ptr: 0,
                            c_ptr: op.c_ptr,
                            layout_tag: 16 | (u8::from(desc.trans_a) << 1) | u8::from(desc.trans_b),
                            in_dt_tag: in_dtype as u8,
                            out_dt_tag: out_dtype as u8,
                            m: desc.m,
                            n: desc.n,
                            k: desc.k,
                            alpha_bits: desc.alpha.to_bits(),
                            beta_bits: desc.beta.to_bits(),
                            extra_hash: h.finish(),
                        }
                    }
                    RecordedCublasKind::Fp8GemmEx {
                        a_scale_ptr,
                        b_scale_ptr,
                        bias_ptr,
                        amax_d_ptr,
                        desc,
                    } => {
                        let base = desc.base;
                        let mut h = DefaultHasher::new();
                        desc.effective_b_dtype().hash(&mut h);
                        desc.fast_accum.hash(&mut h);
                        amax_d_ptr.unwrap_or(0).hash(&mut h);
                        BlasOpKey {
                            launch_index: op.launch_index,
                            a_ptr: op.a_ptr,
                            b_ptr: op.b_ptr,
                            a_scale_ptr,
                            b_scale_ptr,
                            bias_ptr: bias_ptr.unwrap_or(0),
                            c_ptr: op.c_ptr,
                            layout_tag: 32
                                | match base.layout {
                                    GemmLayout::Nt => 0,
                                    GemmLayout::Nn => 1,
                                    GemmLayout::Tn => 2,
                                },
                            in_dt_tag: desc.a_dtype() as u8,
                            out_dt_tag: base.out_dtype as u8,
                            m: base.m,
                            n: base.n,
                            k: base.k,
                            alpha_bits: base.alpha.to_bits(),
                            beta_bits: base.beta.to_bits(),
                            extra_hash: h.finish(),
                        }
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        if !prof {
            let cublaslt_ops = &self.storage.cublaslt_ops;
            let cublaslt = &self.cublaslt;
            let cuda_stream = &self.stream;
            let allow_tf32 = self.allow_tf32;
            let mut recorded = Recorded {
                launches: &self.storage.launches,
                param_offsets: &self.storage.param_offsets,
                args: &mut self.storage.args,
                op_order: &self.storage.op_order,
                blas_ops: &blas_keys,
                dag_events: &self.storage.dag_events,
                concurrent: self.concurrent,
            };
            let launched = self
                .graphs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .launch(&mut recorded, stream, |blas_idx| {
                    let op = cublaslt_ops[blas_idx];
                    // SAFETY: `stream` is a non-default stream bound to the active CUDA context;
                    // we bracket a single `cuBLASLt` call with thread-local capture and always
                    // call `cuStreamEndCapture` before returning.
                    #[allow(unsafe_code)]
                    unsafe {
                        sys::cuStreamBeginCapture_v2(
                            stream,
                            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                        )
                    }
                    .result()
                    .map_err(|err| {
                        BackendError::Execution(format!(
                            "cuStreamBeginCapture for cuBLASLt child graph failed: {err}"
                        ))
                    })?;
                    let call_res = (|| -> Result<()> {
                        let mut guard = cublaslt.lock().map_err(|_| {
                            BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
                        })?;
                        let handle = guard.as_mut().ok_or_else(|| {
                            BackendError::Execution(
                                "cublasLt handle unavailable during graph capture".to_owned(),
                            )
                        })?;
                        match op.kind {
                            RecordedCublasKind::Gemm {
                                a_scale_ptr,
                                b_scale_ptr,
                                bias_ptr,
                                desc,
                            } => handle.gemm_general(
                                cuda_stream,
                                0,
                                op.a_ptr,
                                op.b_ptr,
                                a_scale_ptr,
                                b_scale_ptr,
                                bias_ptr,
                                op.c_ptr,
                                desc,
                                allow_tf32,
                            ),
                            RecordedCublasKind::StridedBmm {
                                desc,
                                in_dtype,
                                out_dtype,
                            } => handle.strided_bmm_typed(
                                cuda_stream,
                                0,
                                op.a_ptr,
                                op.b_ptr,
                                op.c_ptr,
                                desc,
                                in_dtype,
                                out_dtype,
                                allow_tf32,
                            ),
                            RecordedCublasKind::Fp8GemmEx {
                                a_scale_ptr,
                                b_scale_ptr,
                                bias_ptr,
                                amax_d_ptr,
                                desc,
                            } => handle.fp8_gemm_ex(
                                cuda_stream,
                                0,
                                op.a_ptr,
                                op.b_ptr,
                                a_scale_ptr,
                                b_scale_ptr,
                                bias_ptr,
                                op.c_ptr,
                                amax_d_ptr,
                                desc,
                            ),
                        }
                    })();
                    let mut child_graph: sys::CUgraph = ptr::null_mut();
                    #[allow(unsafe_code)]
                    let end_res = unsafe { sys::cuStreamEndCapture(stream, &raw mut child_graph) }
                        .result()
                        .map_err(|err| {
                            BackendError::Execution(format!(
                                "cuStreamEndCapture for cuBLASLt child graph failed: {err}"
                            ))
                        });
                    if let Err(err) = call_res {
                        if !child_graph.is_null() {
                            #[allow(unsafe_code)]
                            unsafe {
                                let _ = result::graph::destroy(child_graph);
                            }
                        }
                        return Err(err);
                    }
                    end_res?;
                    if child_graph.is_null() {
                        return Err(BackendError::Execution(
                            "cuStreamEndCapture returned null child graph for cuBLASLt op"
                                .to_owned(),
                        ));
                    }
                    Ok(child_graph)
                })?;
            if launched {
                return Ok(());
            }
        }
        let mut capture_state: Option<(u64, Vec<BlasOpKey>)> = None;
        if !prof {
            let hash = StreamBatchKey::compute_hash(
                &self.storage.launches,
                &self.storage.param_offsets,
                &self.storage.args,
                &blas_keys,
                &self.storage.stream_events,
            );
            let action = self
                .graphs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .prepare_stream_graph(
                    hash,
                    &self.storage.launches,
                    &self.storage.param_offsets,
                    &self.storage.args,
                    &blas_keys,
                    &self.storage.stream_events,
                    stream,
                )?;
            match action {
                StreamGraphAction::Replayed => return Ok(()),
                StreamGraphAction::CaptureNow => {
                    // SAFETY: `stream` belongs to the bound CUDA context; thread-local capture
                    // isolates other host threads while recording kernels + cuBLASLt calls.
                    #[allow(unsafe_code)]
                    let begin_ok = unsafe {
                        sys::cuStreamBeginCapture_v2(
                            stream,
                            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                        )
                    }
                    .result()
                    .is_ok();
                    if begin_ok {
                        capture_state = Some((hash, blas_keys));
                    } else {
                        self.graphs
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .block_stream_graph(hash);
                    }
                }
                StreamGraphAction::RunEager => {}
            }
        }
        let issue_res = self.submit_eager(stream, prof);
        if let Some((hash, blas_keys)) = capture_state {
            let mut captured: sys::CUgraph = ptr::null_mut();
            // SAFETY: `cuStreamBeginCapture_v2` succeeded on `stream`; always end capture so the
            // stream never stays stuck in capture mode even if `submit_eager` returned an error.
            #[allow(unsafe_code)]
            let end_res = unsafe { sys::cuStreamEndCapture(stream, &raw mut captured) }.result();
            if issue_res.is_ok() && end_res.is_ok() && !captured.is_null() {
                let n_ops = self.storage.launches.len() + blas_keys.len();
                let key = StreamBatchKey {
                    hash,
                    launches: self.storage.launches.clone(),
                    param_offsets: self.storage.param_offsets.clone(),
                    args: self.storage.args.clone(),
                    blas_ops: blas_keys,
                    stream_events: self.storage.stream_events.clone(),
                };
                let reg_res = self
                    .graphs
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .register_and_launch_stream_graph(key, captured, stream);
                if let Err(err) = reg_res {
                    tracing::warn!(%err, "stream-captured CUDA graph launch failed; falling back to eager");
                    if std::env::var_os("TENSA_CUDA_GRAPH_DEBUG").is_some() {
                        #[allow(clippy::print_stderr)]
                        {
                            eprintln!(
                                "[tensa-graph] StreamGraph reg_res FAILED (ops={n_ops}, \
                                 hash={hash:#x}): {err}"
                            );
                        }
                    }
                    self.graphs
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .block_stream_graph(hash);
                    return self.submit_eager(stream, prof);
                }
                if std::env::var_os("TENSA_CUDA_GRAPH_DEBUG").is_some() {
                    #[allow(clippy::print_stderr)]
                    {
                        eprintln!(
                            "[tensa-graph] StreamGraph CAPTURED+LAUNCHED (ops={n_ops}, \
                             hash={hash:#x})"
                        );
                    }
                }
                return Ok(());
            }
            if std::env::var_os("TENSA_CUDA_GRAPH_DEBUG").is_some() {
                #[allow(clippy::print_stderr)]
                {
                    eprintln!(
                        "[tensa-graph] StreamGraph capture aborted (issue_ok={}, end_ok={}, \
                         null={})",
                        issue_res.is_ok(),
                        end_res.is_ok(),
                        captured.is_null()
                    );
                }
            }
            if !captured.is_null() {
                #[allow(unsafe_code)]
                unsafe {
                    let _ = result::graph::destroy(captured);
                }
            }
            self.graphs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .block_stream_graph(hash);
            return self.submit_eager(stream, prof);
        }
        issue_res
    }

    fn submit_eager(&mut self, stream: sys::CUstream, prof: bool) -> Result<()> {
        let base = self.storage.args.as_mut_ptr();
        let mut stack_params = [ptr::null_mut::<c_void>(); 32];
        let mut heap_params: Vec<*mut c_void> = Vec::new();
        let mut blas_cursor = 0_usize;
        let mut prof_stats: HashMap<String, (usize, f64)> = HashMap::new();
        let mut ev_start: sys::CUevent = ptr::null_mut();
        let mut ev_end: sys::CUevent = ptr::null_mut();
        if prof {
            #[allow(unsafe_code)]
            unsafe {
                let _ = sys::cuEventCreate(&raw mut ev_start, 0);
                let _ = sys::cuEventCreate(&raw mut ev_end, 0);
            }
        }

        let cublaslt_ops = &self.storage.cublaslt_ops;
        let stream_events = &self.storage.stream_events;
        let primary_stream = &self.stream;
        let branch_streams = &self.branch_streams;
        let allow_tf32 = self.allow_tf32;
        let mut blas_guard = if cublaslt_ops.is_empty() {
            None
        } else {
            Some(self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?)
        };

        let mut ev_cursor = 0_usize;
        let mut cur_slot = 0_usize;
        let mut in_branch = false;
        let mut used_aux_mask = 0_u8;

        let active_cuda_stream = |slot: usize| -> &CudaStream {
            if slot == 0 {
                primary_stream.as_ref()
            } else {
                branch_streams.aux[slot - 1].as_ref()
            }
        };

        let apply_stream_events = |l_idx: usize,
                                   b_idx: usize,
                                   ev_cursor: &mut usize,
                                   cur_slot: &mut usize,
                                   in_branch: &mut bool,
                                   used_aux_mask: &mut u8|
         -> Result<()> {
            while *ev_cursor < stream_events.len() {
                let (el, eb, ev) = stream_events[*ev_cursor];
                if el > l_idx || (el == l_idx && eb > b_idx) {
                    break;
                }
                *ev_cursor += 1;
                match ev {
                    DagEvent::BranchBegin => {
                        // SAFETY: `fork_event` and `stream` belong to this bound CUDA context;
                        // works identically in eager mode and during `cuStreamBeginCapture_v2`.
                        #[allow(unsafe_code)]
                        unsafe {
                            sys::cuEventRecord(branch_streams.fork_event, stream)
                                .result()
                                .map_err(|err| {
                                    BackendError::Execution(format!(
                                        "cuEventRecord(fork) failed: {err}"
                                    ))
                                })?;
                        }
                        *in_branch = true;
                        *cur_slot = 0;
                        *used_aux_mask = 0;
                    }
                    DagEvent::BranchNext => {
                        if *in_branch {
                            *cur_slot = (*cur_slot + 1) % 4;
                            if *cur_slot > 0 {
                                let aux_idx = *cur_slot - 1;
                                if (*used_aux_mask & (1_u8 << aux_idx)) == 0 {
                                    #[allow(unsafe_code)]
                                    unsafe {
                                        sys::cuStreamWaitEvent(
                                            branch_streams.aux[aux_idx].cu_stream(),
                                            branch_streams.fork_event,
                                            0,
                                        )
                                        .result()
                                        .map_err(
                                            |err| {
                                                BackendError::Execution(format!(
                                                    "cuStreamWaitEvent(aux) failed: {err}"
                                                ))
                                            },
                                        )?;
                                    }
                                    *used_aux_mask |= 1_u8 << aux_idx;
                                }
                            }
                        }
                    }
                    DagEvent::BranchJoin => {
                        if *in_branch {
                            for aux_idx in 0..3 {
                                if (*used_aux_mask & (1_u8 << aux_idx)) != 0 {
                                    #[allow(unsafe_code)]
                                    unsafe {
                                        sys::cuEventRecord(
                                            branch_streams.join_events[aux_idx],
                                            branch_streams.aux[aux_idx].cu_stream(),
                                        )
                                        .result()
                                        .map_err(
                                            |err| {
                                                BackendError::Execution(format!(
                                                    "cuEventRecord(join) failed: {err}"
                                                ))
                                            },
                                        )?;
                                        sys::cuStreamWaitEvent(
                                            stream,
                                            branch_streams.join_events[aux_idx],
                                            0,
                                        )
                                        .result()
                                        .map_err(
                                            |err| {
                                                BackendError::Execution(format!(
                                                    "cuStreamWaitEvent(join) failed: {err}"
                                                ))
                                            },
                                        )?;
                                    }
                                }
                            }
                            *in_branch = false;
                            *cur_slot = 0;
                            *used_aux_mask = 0;
                        }
                    }
                    DagEvent::Barrier => {}
                }
            }
            Ok(())
        };

        let mut flush_blas_at = |target_idx: usize,
                                 blas_cursor: &mut usize,
                                 ev_cursor: &mut usize,
                                 cur_slot: &mut usize,
                                 in_branch: &mut bool,
                                 used_aux_mask: &mut u8,
                                 prof_stats: &mut HashMap<String, (usize, f64)>|
         -> Result<()> {
            while *blas_cursor < cublaslt_ops.len()
                && cublaslt_ops[*blas_cursor].launch_index == target_idx
            {
                apply_stream_events(
                    target_idx,
                    *blas_cursor,
                    ev_cursor,
                    cur_slot,
                    in_branch,
                    used_aux_mask,
                )?;
                let op = cublaslt_ops[*blas_cursor];
                *blas_cursor += 1;
                let s_ref = active_cuda_stream(*cur_slot);
                let raw_s = s_ref.cu_stream();
                if prof {
                    #[allow(unsafe_code)]
                    unsafe {
                        let _ = sys::cuEventRecord(ev_start, raw_s);
                    }
                }
                {
                    let handle = blas_guard
                        .as_deref_mut()
                        .and_then(Option::as_mut)
                        .ok_or_else(|| {
                            BackendError::Execution(
                                "cublasLt handle unavailable at submit".to_owned(),
                            )
                        })?;
                    match op.kind {
                        RecordedCublasKind::Gemm {
                            a_scale_ptr,
                            b_scale_ptr,
                            bias_ptr,
                            desc,
                        } => handle.gemm_general(
                            s_ref,
                            *cur_slot,
                            op.a_ptr,
                            op.b_ptr,
                            a_scale_ptr,
                            b_scale_ptr,
                            bias_ptr,
                            op.c_ptr,
                            desc,
                            allow_tf32,
                        )?,
                        RecordedCublasKind::StridedBmm {
                            desc,
                            in_dtype,
                            out_dtype,
                        } => handle.strided_bmm_typed(
                            s_ref, *cur_slot, op.a_ptr, op.b_ptr, op.c_ptr, desc, in_dtype,
                            out_dtype, allow_tf32,
                        )?,
                        RecordedCublasKind::Fp8GemmEx {
                            a_scale_ptr,
                            b_scale_ptr,
                            bias_ptr,
                            amax_d_ptr,
                            desc,
                        } => handle.fp8_gemm_ex(
                            s_ref,
                            *cur_slot,
                            op.a_ptr,
                            op.b_ptr,
                            a_scale_ptr,
                            b_scale_ptr,
                            bias_ptr,
                            op.c_ptr,
                            amax_d_ptr,
                            desc,
                        )?,
                    }
                }
                if prof {
                    let mut ms: f32 = 0.0;
                    #[allow(unsafe_code)]
                    unsafe {
                        let _ = sys::cuEventRecord(ev_end, raw_s);
                        let _ = sys::cuEventSynchronize(ev_end);
                        let _ = sys::cuEventElapsedTime(&raw mut ms, ev_start, ev_end);
                    }
                    let (key, sum_key) = match op.kind {
                        RecordedCublasKind::Gemm { desc, .. } => (
                            format!(
                                "cublasLt({:?},m={},n={},k={},b={:.0})",
                                desc.layout, desc.m, desc.n, desc.k, desc.beta
                            ),
                            format!("cublasLt_ALL({:?})", desc.layout),
                        ),
                        RecordedCublasKind::StridedBmm {
                            desc,
                            in_dtype,
                            out_dtype,
                        } => (
                            format!(
                                "cublasLt_bmm({in_dtype:?}->{out_dtype:?},b={},h={},m={},n={},\
                                 k={})",
                                desc.batch, desc.heads, desc.m, desc.n, desc.k
                            ),
                            format!("cublasLt_ALL(StridedBmm_{in_dtype:?}->{out_dtype:?})"),
                        ),
                        RecordedCublasKind::Fp8GemmEx { desc, .. } => (
                            format!(
                                "cublasLt_fp8({:?},{:?}x{:?}->{:?},m={},n={},k={})",
                                desc.base.layout,
                                desc.a_dtype(),
                                desc.effective_b_dtype(),
                                desc.base.out_dtype,
                                desc.base.m,
                                desc.base.n,
                                desc.base.k
                            ),
                            format!("cublasLt_ALL_FP8({:?})", desc.base.layout),
                        ),
                    };
                    let e = prof_stats.entry(key).or_insert((0, 0.0));
                    e.0 += 1;
                    e.1 += f64::from(ms);
                    let se = prof_stats.entry(sum_key).or_insert((0, 0.0));
                    se.0 += 1;
                    se.1 += f64::from(ms);
                }
            }
            Ok(())
        };

        for (launch_idx, launch) in self.storage.launches.iter().enumerate() {
            flush_blas_at(
                launch_idx,
                &mut blas_cursor,
                &mut ev_cursor,
                &mut cur_slot,
                &mut in_branch,
                &mut used_aux_mask,
                &mut prof_stats,
            )?;
            apply_stream_events(
                launch_idx,
                blas_cursor,
                &mut ev_cursor,
                &mut cur_slot,
                &mut in_branch,
                &mut used_aux_mask,
            )?;
            let raw_s = active_cuda_stream(cur_slot).cu_stream();
            let offsets = self
                .storage
                .param_offsets
                .get(launch.params.clone())
                .unwrap_or_default();
            let params: &mut [*mut c_void] =
                if let Some(slice) = stack_params.get_mut(..offsets.len()) {
                    for (dst, &word) in slice.iter_mut().zip(offsets) {
                        // SAFETY: every offset was recorded by `push_*` and indexes
                        // `self.storage.args`, which is not resized while the pointers are in use.
                        #[allow(unsafe_code)]
                        {
                            *dst = unsafe { base.add(word) }.cast::<c_void>();
                        }
                    }
                    slice
                } else {
                    heap_params.clear();
                    for &word in offsets {
                        // SAFETY: see above.
                        #[allow(unsafe_code)]
                        heap_params.push(unsafe { base.add(word) }.cast::<c_void>());
                    }
                    &mut heap_params
                };
            if prof {
                #[allow(unsafe_code)]
                unsafe {
                    let _ = sys::cuEventRecord(ev_start, raw_s);
                }
            }
            if prof && trace_launch_enabled() {
                let name = self
                    .storage
                    .launch_names
                    .get(launch_idx)
                    .map_or("<unknown>", Arc::as_ref);
                #[allow(clippy::print_stderr)]
                {
                    eprintln!(
                        "[cuda-trace] #{launch_idx} {name} grid={:?} block={:?}",
                        launch.grid, launch.block
                    );
                }
            }
            // SAFETY: `function` belongs to a module kept loaded by `self.module` /
            // `self.extra_modules`; `params` holds one pointer per kernel parameter in declaration
            // order (grid, block offset, then the Metal buffer indices), each pointing at storage
            // of at least the parameter's size that outlives the call (the driver copies parameters
            // at launch). Buffer arguments are live device addresses kept alive by the caller or
            // `keep_alive`.
            #[allow(unsafe_code)]
            unsafe {
                result::launch_kernel(
                    launch.function,
                    launch.grid,
                    launch.block,
                    launch.shared_mem_bytes,
                    raw_s,
                    params,
                )
            }
            .map_err(|err| BackendError::Execution(format!("cuLaunchKernel failed: {err}")))?;
            if prof {
                let mut ms: f32 = 0.0;
                #[allow(unsafe_code)]
                let sync_rc = unsafe {
                    let _ = sys::cuEventRecord(ev_end, raw_s);
                    let rc = sys::cuEventSynchronize(ev_end);
                    if rc == sys::CUresult::CUDA_SUCCESS {
                        let _ = sys::cuEventElapsedTime(&raw mut ms, ev_start, ev_end);
                    }
                    rc
                };
                let name = self
                    .storage
                    .launch_names
                    .get(launch_idx)
                    .map_or("<unknown>", Arc::as_ref);
                if sync_rc != sys::CUresult::CUDA_SUCCESS {
                    #[allow(unsafe_code)]
                    unsafe {
                        if !ev_start.is_null() {
                            let _ = sys::cuEventDestroy_v2(ev_start);
                        }
                        if !ev_end.is_null() {
                            let _ = sys::cuEventDestroy_v2(ev_end);
                        }
                    }
                    return Err(BackendError::Execution(format!(
                        "CUDA kernel `{name}` (launch #{launch_idx}, grid={:?}, block={:?}) \
                         failed: {sync_rc:?}",
                        launch.grid, launch.block
                    )));
                }
                let e = prof_stats.entry(name.to_owned()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += f64::from(ms);
            }
        }
        flush_blas_at(
            self.storage.launches.len(),
            &mut blas_cursor,
            &mut ev_cursor,
            &mut cur_slot,
            &mut in_branch,
            &mut used_aux_mask,
            &mut prof_stats,
        )?;
        apply_stream_events(
            self.storage.launches.len(),
            blas_cursor,
            &mut ev_cursor,
            &mut cur_slot,
            &mut in_branch,
            &mut used_aux_mask,
        )?;
        if prof {
            #[allow(unsafe_code)]
            unsafe {
                if !ev_start.is_null() {
                    let _ = sys::cuEventDestroy_v2(ev_start);
                }
                if !ev_end.is_null() {
                    let _ = sys::cuEventDestroy_v2(ev_end);
                }
            }
            let total_ops = self.storage.launches.len() + self.storage.cublaslt_ops.len();
            if total_ops >= 40 {
                let mut rows: Vec<(String, usize, f64)> = prof_stats
                    .into_iter()
                    .map(|(k, (c, t))| (k, c, t))
                    .collect();
                rows.sort_by(|a, b| b.2.total_cmp(&a.2));
                let gpu_sum: f64 = rows
                    .iter()
                    .filter(|(k, _, _)| !k.starts_with("cublasLt_ALL"))
                    .map(|(_, _, t)| *t)
                    .sum();
                #[allow(clippy::print_stderr)]
                {
                    eprintln!(
                        "[cuda-prof] batch ops={total_ops} (kernels={}, blas={}) \
                         gpu_sum={gpu_sum:.2}ms:",
                        self.storage.launches.len(),
                        self.storage.cublaslt_ops.len()
                    );
                    for (name, cnt, ms) in rows.into_iter().take(25) {
                        eprintln!(
                            "  {ms:7.2}ms ({:5.1}%) | {cnt:4}x | avg={:6.1}us | {name}",
                            if gpu_sum > 0.0 {
                                ms * 100.0 / gpu_sum
                            } else {
                                0.0
                            },
                            ms * 1000.0 / (cnt.max(1) as f64)
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

impl KernelEncoder<CudaContext> for CommandBatch {
    fn set_kernel(&mut self, kernel: &CudaKernel) -> Result<()> {
        self.kernel = Some(kernel.cu_function());
        self.kernel_smem_cap = Some(Arc::clone(kernel.configured_dynamic_smem_bytes()));
        self.dynamic_smem_bytes = 0;
        if profile_kernels_enabled() {
            self.kernel_name = Some(Arc::from(kernel.name()));
        }
        let k_mod = kernel.module();
        match &self.module {
            Some(m) if Arc::ptr_eq(m, k_mod) => {}
            None => self.module = Some(Arc::clone(k_mod)),
            Some(_) => {
                if !self.extra_modules.iter().any(|m| Arc::ptr_eq(m, k_mod)) {
                    self.extra_modules.push(Arc::clone(k_mod));
                }
            }
        }
        Ok(())
    }

    fn set_buffer(&mut self, index: usize, view: CudaView<'_>) -> Result<()> {
        if self.retain {
            self.keep_alive.push(Arc::clone(view.allocation()));
        }
        self.track_host_mirror_rw(view.allocation());
        *self.slot_mut(index) = Slot::Ptr(view.device_ptr());
        Ok(())
    }

    fn use_buffer_rw(&mut self, view: CudaView<'_>) -> Result<()> {
        if self.retain {
            self.keep_alive.push(Arc::clone(view.allocation()));
        }
        self.track_host_mirror_rw(view.allocation());
        Ok(())
    }

    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = size_of::<T>();
        if len > MAX_UNIFORM_BYTES {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::set_bytes",
                reason: format!("uniform of {len} bytes exceeds {MAX_UNIFORM_BYTES} bytes"),
            });
        }
        let start = self.storage.uniforms.len();
        self.storage.uniforms.resize(start + len, 0);
        let dst = self.storage.uniforms.get_mut(start..).unwrap_or_default();
        // SAFETY: `T: Copy` has `len` initialized bytes (the Qwen4 uniforms are padding-free
        // `#[repr(C)]` structs and scalars); `dst` holds exactly `len` bytes and does not overlap
        // `value`.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref(value).cast::<u8>(),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        *self.slot_mut(index) = Slot::Bytes { start, len };
        Ok(())
    }

    fn set_dynamic_smem_bytes(&mut self, bytes: usize) -> Result<()> {
        let bytes_u32 = u32::try_from(bytes).map_err(|_| BackendError::InvalidArgs {
            kernel: "CommandBatch::set_dynamic_smem_bytes",
            reason: format!("dynamic shared memory {bytes} bytes exceeds u32::MAX"),
        })?;
        self.dynamic_smem_bytes = bytes_u32;
        if let (Some(func), Some(cap)) = (self.kernel, &self.kernel_smem_cap)
            && bytes > cap.load(Ordering::Acquire)
        {
            let bytes_i32 = i32::try_from(bytes).map_err(|_| BackendError::InvalidArgs {
                kernel: "CommandBatch::set_dynamic_smem_bytes",
                reason: format!("dynamic shared memory {bytes} bytes exceeds i32::MAX"),
            })?;
            self.stream.context().bind_to_thread().map_err(|err| {
                BackendError::Execution(format!("CUDA context bind failed: {err}"))
            })?;
            // SAFETY: `func` is a live `CUfunction` owned by a loaded module retained on `self`,
            // and the owning CUDA context was just bound to the current thread.
            #[allow(unsafe_code)]
            let rc = unsafe {
                let _ = sys::cuFuncSetAttribute(
                    func,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                );
                sys::cuFuncSetAttribute(
                    func,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes_i32,
                )
            };
            if rc != sys::CUresult::CUDA_SUCCESS {
                return Err(BackendError::Execution(format!(
                    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={bytes}) failed: {rc:?}"
                )));
            }
            cap.fetch_max(bytes, Ordering::AcqRel);
        }
        Ok(())
    }

    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let blocks = (
            grid.0.div_ceil(threadgroup.0.max(1)),
            grid.1.div_ceil(threadgroup.1.max(1)),
            grid.2.div_ceil(threadgroup.2.max(1)),
        );
        self.record(blocks, threadgroup, grid)
    }

    fn dispatch_threadgroups(
        &mut self,
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let invalid = || BackendError::InvalidArgs {
            kernel: "CommandBatch::dispatch_threadgroups",
            reason: format!("grid {threadgroups:?} x {threadgroup:?} overflows"),
        };
        let threads = (
            threadgroups
                .0
                .checked_mul(threadgroup.0)
                .ok_or_else(invalid)?,
            threadgroups
                .1
                .checked_mul(threadgroup.1)
                .ok_or_else(invalid)?,
            threadgroups
                .2
                .checked_mul(threadgroup.2)
                .ok_or_else(invalid)?,
        );
        self.record(threadgroups, threadgroup, threads)
    }

    fn encoder_barrier(&mut self) -> Result<()> {
        CommandList::barrier(self)
    }

    fn try_encode_gemm(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        desc: GemmDescriptor,
    ) -> Result<bool> {
        if !self.cublaslt_enabled || desc.m == 0 || desc.n == 0 || desc.k == 0 {
            return Ok(false);
        }
        let macs = (desc.m as u64)
            .saturating_mul(desc.n as u64)
            .saturating_mul(desc.k as u64);
        let dtype_ok = match (desc.in_dtype, desc.out_dtype) {
            (DType::BF16, DType::BF16 | DType::F32) => {
                // `cuBLASLt` col-major mapping has `ld = K` and `ld = N` while `M` is the outer
                // column count, so arbitrary `M >= 2` (non-multiple-of-8 prompt lengths and small
                // concurrent decode batches B=2, 4, 6, 8) executes at full Blackwell Tensor Core
                // speed without falling back to custom NVRTC kernels.
                self.compute_capability >= (8, 0)
                    && macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 8
                    && desc.k >= 8
                    && desc.n.is_multiple_of(8)
                    && desc.k.is_multiple_of(8)
            }
            (DType::F16, DType::F16 | DType::F32) => {
                self.compute_capability >= (7, 5)
                    && macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 8
                    && desc.k >= 8
                    && desc.n.is_multiple_of(8)
                    && desc.k.is_multiple_of(8)
            }
            (DType::F32, DType::F32) => {
                // `cuBLASLt` FP32/TF32 supports arbitrary (M, N, K) dimensions without
                // multiple-of-4 padding (essential for RGB c_in=3 k=27, c_out=3, LoRA rank=8).
                // Keep `m == 1` on `f32_gemv` for optimal memory-bound matvec bandwidth.
                desc.m >= 2 && macs >= CUBLASLT_F32_MIN_MACS
            }
            (DType::I8, DType::I32) => {
                // SM75+ INT8 Tensor Cores (`CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I`, `Nt` layout,
                // alpha=1.0, beta=0.0, no bias epilogue; rowwise rescaling + bias runs in a
                // separate epilogue kernel).
                self.compute_capability >= (7, 5)
                    && desc.layout == GemmLayout::Nt
                    && bias.is_none()
                    && (desc.alpha - 1.0).abs() == 0.0
                    && desc.beta == 0.0
                    && macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 4
                    && desc.n >= 4
                    && desc.k >= 4
                    && desc.n.is_multiple_of(4)
                    && desc.k.is_multiple_of(4)
            }
            _ => false,
        };
        if !dtype_ok {
            return Ok(false);
        }
        if bias.is_some() && desc.layout != GemmLayout::Nt {
            return Ok(false);
        }

        // Validate byte extents before recording.
        let in_b = desc.in_dtype.byte_size();
        let out_b = desc.out_dtype.byte_size();
        let a_need = desc.m.saturating_mul(desc.k).saturating_mul(in_b);
        let b_need = desc.n.saturating_mul(desc.k).saturating_mul(in_b);
        let c_need = desc.m.saturating_mul(desc.n).saturating_mul(out_b);
        if a.len_bytes() < a_need || b.len_bytes() < b_need || c.len_bytes() < c_need {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_gemm",
                reason: format!("buffer too small for {desc:?}"),
            });
        }
        if let Some(bv) = bias
            && bv.len_bytes() < desc.n.saturating_mul(out_b)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_gemm",
                reason: "bias buffer too small for cuBLASLt epilogue".to_owned(),
            });
        }

        // Ensure libcublasLt handle is initialized on the active CUDA context.
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }

        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
            if let Some(bv) = bias {
                self.keep_alive.push(Arc::clone(bv.allocation()));
            }
        }
        self.track_host_mirror_rw(c.allocation());
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::Gemm {
                a_scale_ptr: None,
                b_scale_ptr: None,
                bias_ptr: bias.map(|bv| bv.device_ptr()),
                desc,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }

    fn try_encode_strided_bmm(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        c: CudaView<'_>,
        desc: StridedBmmDescriptor,
    ) -> Result<bool> {
        self.try_encode_strided_bmm_typed(a, b, c, desc, DType::F32, DType::F32)
    }

    fn try_encode_strided_bmm_typed(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        c: CudaView<'_>,
        desc: StridedBmmDescriptor,
        in_dtype: DType,
        out_dtype: DType,
    ) -> Result<bool> {
        if !self.cublaslt_enabled
            || desc.batch == 0
            || desc.heads == 0
            || desc.m == 0
            || desc.n == 0
            || desc.k == 0
        {
            return Ok(false);
        }
        // Require valid leading dimensions and non-overlapping output slices.
        let a_inner_min = if desc.trans_a { desc.m } else { desc.k };
        let b_inner_min = if desc.trans_b { desc.k } else { desc.n };
        if desc.a_row_stride < a_inner_min
            || desc.b_row_stride < b_inner_min
            || desc.c_row_stride < desc.n
            || (desc.heads > 1 && desc.c_head_stride == 0)
            || (desc.batch > 1 && desc.c_batch_stride == 0)
        {
            return Ok(false);
        }
        let total_macs = (desc.batch as u64)
            .saturating_mul(desc.heads as u64)
            .saturating_mul(desc.m as u64)
            .saturating_mul(desc.n as u64)
            .saturating_mul(desc.k as u64);
        let dtype_ok = match (in_dtype, out_dtype) {
            (DType::F32, DType::F32) => total_macs >= CUBLASLT_F32_MIN_MACS,
            (DType::BF16, DType::BF16 | DType::F32) => {
                self.compute_capability >= (8, 0)
                    && total_macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 2
                    && desc.k >= 2
                    && desc.a_row_stride.is_multiple_of(2)
                    && desc.b_row_stride.is_multiple_of(2)
                    && desc.c_row_stride.is_multiple_of(2)
            }
            (DType::F16, DType::F16 | DType::F32) => {
                self.compute_capability >= (7, 5)
                    && total_macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 2
                    && desc.k >= 2
                    && desc.a_row_stride.is_multiple_of(2)
                    && desc.b_row_stride.is_multiple_of(2)
                    && desc.c_row_stride.is_multiple_of(2)
            }
            _ => false,
        };
        if !dtype_ok {
            return Ok(false);
        }

        // Exact element-span bounds verification.
        let in_b = in_dtype.byte_size();
        let out_b = out_dtype.byte_size();
        let span_bytes = |outer_b: usize,
                          outer_h: usize,
                          rows: usize,
                          cols: usize,
                          row_st: usize,
                          b_st: usize,
                          h_st: usize,
                          elem_bytes: usize|
         -> Option<usize> {
            let max_elem = outer_b
                .saturating_sub(1)
                .checked_mul(b_st)?
                .checked_add(outer_h.saturating_sub(1).checked_mul(h_st)?)?
                .checked_add(rows.saturating_sub(1).checked_mul(row_st)?)?
                .checked_add(cols)?;
            max_elem.checked_mul(elem_bytes)
        };
        let a_rows = if desc.trans_a { desc.k } else { desc.m };
        let a_cols = if desc.trans_a { desc.m } else { desc.k };
        let b_rows = if desc.trans_b { desc.n } else { desc.k };
        let b_cols = if desc.trans_b { desc.k } else { desc.n };
        let Some(a_need) = span_bytes(
            desc.batch,
            desc.heads,
            a_rows,
            a_cols,
            desc.a_row_stride,
            desc.a_batch_stride,
            desc.a_head_stride,
            in_b,
        ) else {
            return Ok(false);
        };
        let Some(b_need) = span_bytes(
            desc.batch,
            desc.heads,
            b_rows,
            b_cols,
            desc.b_row_stride,
            desc.b_batch_stride,
            desc.b_head_stride,
            in_b,
        ) else {
            return Ok(false);
        };
        let Some(c_need) = span_bytes(
            desc.batch,
            desc.heads,
            desc.m,
            desc.n,
            desc.c_row_stride,
            desc.c_batch_stride,
            desc.c_head_stride,
            out_b,
        ) else {
            return Ok(false);
        };
        if a.len_bytes() < a_need || b.len_bytes() < b_need || c.len_bytes() < c_need {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_strided_bmm_typed",
                reason: format!(
                    "buffer too small for {desc:?} ({in_dtype:?}->{out_dtype:?}, need a={a_need}, \
                     b={b_need}, c={c_need})"
                ),
            });
        }

        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }

        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
        }
        self.track_host_mirror_rw(c.allocation());
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::StridedBmm {
                desc,
                in_dtype,
                out_dtype,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }

    fn try_encode_fp8_gemm(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        a_scale: CudaView<'_>,
        b_scale: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        desc: GemmDescriptor,
    ) -> Result<bool> {
        if !self.cublaslt_enabled
            || self.compute_capability < (8, 9)
            || desc.layout != GemmLayout::Nt
            || desc.m < 16
            || desc.n < 16
            || desc.k < 16
            || !desc.m.is_multiple_of(16)
            || !desc.n.is_multiple_of(16)
            || !desc.k.is_multiple_of(16)
            || !matches!(desc.in_dtype, DType::F8E4M3 | DType::F8E5M2)
            || !matches!(desc.out_dtype, DType::BF16 | DType::F32)
        {
            return Ok(false);
        }
        let macs = (desc.m as u64)
            .saturating_mul(desc.n as u64)
            .saturating_mul(desc.k as u64);
        if macs < CUBLASLT_MIN_MACS {
            return Ok(false);
        }
        let out_b = desc.out_dtype.byte_size();
        if a.len_bytes() < desc.m.saturating_mul(desc.k)
            || b.len_bytes() < desc.n.saturating_mul(desc.k)
            || c.len_bytes() < desc.m.saturating_mul(desc.n).saturating_mul(out_b)
            || a_scale.len_bytes() < 4
            || b_scale.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_fp8_gemm",
                reason: format!("buffer too small for FP8 GEMM {desc:?}"),
            });
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }
        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(a_scale.allocation()));
            self.keep_alive.push(Arc::clone(b_scale.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
            if let Some(bv) = bias {
                self.keep_alive.push(Arc::clone(bv.allocation()));
            }
        }
        self.track_host_mirror_rw(c.allocation());
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::Gemm {
                a_scale_ptr: Some(a_scale.device_ptr()),
                b_scale_ptr: Some(b_scale.device_ptr()),
                bias_ptr: bias.map(|bv| bv.device_ptr()),
                desc,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }

    fn try_encode_fp8_gemm_ex(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        a_scale: CudaView<'_>,
        b_scale: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        amax_d: Option<CudaView<'_>>,
        desc: Fp8GemmDescriptor,
    ) -> Result<bool> {
        let base = desc.base;
        let a_dt = desc.a_dtype();
        let b_dt = desc.effective_b_dtype();
        if !self.cublaslt_enabled
            || self.compute_capability < (8, 9)
            || base.m < 16
            || base.n < 16
            || base.k < 16
            || !base.m.is_multiple_of(16)
            || !base.n.is_multiple_of(16)
            || !base.k.is_multiple_of(16)
            || !matches!(a_dt, DType::F8E4M3 | DType::F8E5M2)
            || !matches!(b_dt, DType::F8E4M3 | DType::F8E5M2)
            // Ada/Hopper cuBLASLt FP8 Tensor Cores do not support E5M2 x E5M2.
            || (a_dt == DType::F8E5M2 && b_dt == DType::F8E5M2)
            // Require non-FP8 output until D_SCALE_POINTER is plumbed, and only allow amax_d
            // when output is FP8 (unsupported on BF16/F16/F32 outputs in cuBLASLt).
            || !matches!(base.out_dtype, DType::BF16 | DType::F16 | DType::F32)
            || amax_d.is_some()
            // cuBLASLt FP8 Tensor Cores require 16-byte aligned A/B/C pointers.
            || !a.device_ptr().is_multiple_of(16)
            || !b.device_ptr().is_multiple_of(16)
            || !c.device_ptr().is_multiple_of(16)
        {
            return Ok(false);
        }
        // Ada/Hopper/Blackwell FP8 Tensor Cores require TN layout (row-major Nt) when both
        // operands are FP8; reject unsupported layouts cleanly so caller uses fused transpose.
        if base.layout != GemmLayout::Nt {
            return Ok(false);
        }
        let macs = (base.m as u64)
            .saturating_mul(base.n as u64)
            .saturating_mul(base.k as u64);
        if macs < CUBLASLT_MIN_MACS {
            return Ok(false);
        }
        let out_b = base.out_dtype.byte_size();
        if a.len_bytes() < base.m.saturating_mul(base.k)
            || b.len_bytes() < base.n.saturating_mul(base.k)
            || c.len_bytes() < base.m.saturating_mul(base.n).saturating_mul(out_b)
            || a_scale.len_bytes() < 4
            || b_scale.len_bytes() < 4
            || bias.is_some_and(|bv| bv.len_bytes() < base.n.saturating_mul(out_b))
            || amax_d.is_some_and(|am| am.len_bytes() < 4)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_fp8_gemm_ex",
                reason: format!("buffer too small for FP8 GEMM {desc:?}"),
            });
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }
        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(a_scale.allocation()));
            self.keep_alive.push(Arc::clone(b_scale.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
            if let Some(bv) = bias {
                self.keep_alive.push(Arc::clone(bv.allocation()));
            }
            if let Some(am) = amax_d {
                self.keep_alive.push(Arc::clone(am.allocation()));
            }
        }
        self.track_host_mirror_rw(c.allocation());
        if let Some(am) = amax_d {
            self.track_host_mirror_rw(am.allocation());
        }
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::Fp8GemmEx {
                a_scale_ptr: a_scale.device_ptr(),
                b_scale_ptr: b_scale.device_ptr(),
                bias_ptr: bias.map(|bv| bv.device_ptr()),
                amax_d_ptr: amax_d.map(|am| am.device_ptr()),
                desc,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }
}

impl CommandList for CommandBatch {
    type Pending = CommittedBatch;

    fn barrier(&mut self) -> Result<()> {
        // Direct submission runs launches in recording order anyway; graph replay of a concurrent
        // batch turns the barriers into DAG dependencies.
        let at = self.storage.op_order.len();
        if at > 0 && self.storage.dag_events.last() != Some(&(at, DagEvent::Barrier)) {
            self.storage.dag_events.push((at, DagEvent::Barrier));
        }
        Ok(())
    }

    fn parallel_branch_begin(&mut self) -> Result<()> {
        let at = self.storage.op_order.len();
        let launch_at = self.storage.launches.len();
        let blas_at = self.storage.cublaslt_ops.len();
        self.storage.dag_events.push((at, DagEvent::BranchBegin));
        self.storage
            .stream_events
            .push((launch_at, blas_at, DagEvent::BranchBegin));
        Ok(())
    }

    fn parallel_branch_next(&mut self) -> Result<()> {
        let at = self.storage.op_order.len();
        let launch_at = self.storage.launches.len();
        let blas_at = self.storage.cublaslt_ops.len();
        self.storage.dag_events.push((at, DagEvent::BranchNext));
        self.storage
            .stream_events
            .push((launch_at, blas_at, DagEvent::BranchNext));
        Ok(())
    }

    fn parallel_branch_join(&mut self) -> Result<()> {
        let at = self.storage.op_order.len();
        let launch_at = self.storage.launches.len();
        let blas_at = self.storage.cublaslt_ops.len();
        self.storage.dag_events.push((at, DagEvent::BranchJoin));
        self.storage
            .stream_events
            .push((launch_at, blas_at, DagEvent::BranchJoin));
        Ok(())
    }

    fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    fn commit_async(mut self) -> CommittedBatch {
        let capturing = self.step_capturing.load(Ordering::Acquire);
        let event = self.submit().and_then(|()| {
            if capturing {
                // Never record standalone events or synchronize during CUDA stream capture.
                Ok(None)
            } else {
                self.stream
                    .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                    .map(Some)
                    .map_err(|err| BackendError::Execution(format!("cuEventRecord failed: {err}")))
            }
        });
        CommittedBatch {
            event,
            _module: self.module.take(),
            _extra_modules: std::mem::take(&mut self.extra_modules),
            _keep_alive: std::mem::take(&mut self.keep_alive),
        }
    }

    fn commit_and_wait(self) -> Result<()> {
        self.commit_async().wait()
    }
}

/// Submitted CUDA work, tracked by an optional event recorded after its last launch (`None` when
/// submitted inside an active whole-step CUDA Graph stream capture).
pub struct CommittedBatch {
    event: Result<Option<CudaEvent>>,
    _module: Option<Arc<CudaModule>>,
    _extra_modules: Vec<Arc<CudaModule>>,
    _keep_alive: Vec<Arc<Allocation>>,
}

impl fmt::Debug for CommittedBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommittedBatch")
            .field("submitted", &self.event.is_ok())
            .finish_non_exhaustive()
    }
}

impl PendingWork for CommittedBatch {
    fn wait(self) -> Result<()> {
        if let Some(event) = self.event? {
            event
                .synchronize()
                .map_err(|err| BackendError::Execution(format!("CUDA batch failed: {err}")))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use tensa_core::CUDA_LAUNCH_PARAMS;

    use super::{BatchStorage, CommandBatch, Slot};

    #[test]
    fn test_should_pack_leading_launch_params_before_bound_slots() {
        let uniform = [1000_u32, 4, 250, 0];
        let mut storage = BatchStorage {
            uniforms: uniform.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            slots: vec![
                Slot::Ptr(0x1000),
                Slot::Ptr(0x2000),
                Slot::Bytes { start: 0, len: 16 },
            ],
            ..BatchStorage::default()
        };

        let params = storage.push_launch_params([1000, 2, 3], [0, 5, 6]);

        assert_eq!(params, 0..CUDA_LAUNCH_PARAMS.len() + storage.slots.len());
        // Two 16-byte `uint3` + pad words, two pointers, then the 16-byte uniform.
        assert_eq!(storage.param_offsets, [0, 2, 4, 5, 6]);
        let mut expected = Vec::new();
        let mut offsets = Vec::new();
        CommandBatch::push_u32x4(&mut expected, &mut offsets, [1000, 2, 3, 0]);
        CommandBatch::push_u32x4(&mut expected, &mut offsets, [0, 5, 6, 0]);
        expected.extend([0x1000, 0x2000]);
        CommandBatch::push_u32x4(&mut expected, &mut offsets, uniform);
        assert_eq!(storage.args, expected);
    }
}

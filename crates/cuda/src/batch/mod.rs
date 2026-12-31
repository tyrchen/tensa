//! Stream-ordered CUDA command lists (`clade:DES-439` §4.2).
//!
//! A [`CommandBatch`] records launches like a Metal compute encoder and submits them to the
//! context's stream on commit, so host writes made between recording and commit are visible to the
//! kernels exactly as on Metal. A batch whose launch sequence recurs is replayed as a CUDA graph
//! (see [`crate::graph`]); other batches issue their launches in order on the stream, which
//! satisfies every barrier the caller places.

mod encoder;
mod storage;
mod submit_eager;
mod submit_graph;

use std::{
    fmt,
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

use cudarc::driver::{CudaEvent, CudaModule, CudaStream, sys};
use tensa_core::{BackendError, BatchOptions, CommandList, PendingWork, Result};

pub(crate) use self::storage::BatchStorage;
use crate::{
    buffer::{Allocation, DirtyMirrorRegistry},
    context::BranchStreams,
    cublaslt::CublasLtFp8,
    graph::{DagEvent, GraphCache},
};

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

    use super::{
        CommandBatch,
        storage::{BatchStorage, Slot},
    };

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

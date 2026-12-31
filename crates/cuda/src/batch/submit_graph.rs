//! Kernel launch recording and CUDA Graph capture/replay submission path.

use std::{
    hash::{DefaultHasher, Hash, Hasher},
    ptr,
    sync::{Arc, PoisonError, atomic::Ordering},
};

use cudarc::driver::{result, sys};
use tensa_core::{BackendError, GemmLayout, Result};

use super::{
    CommandBatch,
    storage::{
        MAX_BLOCK_THREADS, MAX_GRID_X, MAX_GRID_YZ, RecordedCublasKind, Slot,
        profile_kernels_enabled,
    },
};
use crate::{
    buffer::Allocation,
    graph::{BlasOpKey, Launch, OpOrder, Recorded, StreamBatchKey, StreamGraphAction},
};

impl CommandBatch {
    #[inline]
    pub(super) fn slot_mut(&mut self, index: usize) -> &mut Slot {
        if index >= self.storage.slots.len() {
            self.storage.slots.resize(index + 1, Slot::Unbound);
        }
        // `resize` above guarantees the index exists.
        &mut self.storage.slots[index]
    }

    /// Records a Tier 2 `Placement::Host` allocation bound for read/write GPU execution so
    /// [`Self::submit`] marks its HBM state authoritative (`dev_dirty`) once launched.
    #[inline]
    pub(super) fn track_host_mirror_rw(&mut self, alloc: &Arc<Allocation>) {
        if alloc.is_host_mirror() {
            let id = Arc::as_ptr(alloc) as usize;
            if self.storage.tracked_mirror_ids.insert(id) {
                self.storage.tracked_mirrors_rw.push(Arc::clone(alloc));
            }
        }
    }

    /// Appends one `u64` scalar (pointer) as an 8-byte aligned kernel parameter.
    #[inline]
    pub(super) fn push_u64(args: &mut Vec<u64>, param_offsets: &mut Vec<usize>, word: u64) {
        param_offsets.push(args.len());
        args.push(word);
    }

    /// Appends a 16-byte `uint3` + pad parameter as two native-endian `u64` words.
    #[inline]
    pub(super) fn push_u32x4(args: &mut Vec<u64>, param_offsets: &mut Vec<usize>, words: [u32; 4]) {
        param_offsets.push(args.len());
        let lo = u64::from(words[0]) | (u64::from(words[1]) << 32);
        let hi = u64::from(words[2]) | (u64::from(words[3]) << 32);
        args.push(lo);
        args.push(hi);
    }

    /// Appends `bytes` as one 8-byte aligned kernel parameter and records its offset.
    pub(super) fn push_param(args: &mut Vec<u64>, param_offsets: &mut Vec<usize>, bytes: &[u8]) {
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
    pub(super) fn record(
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
    pub(super) fn submit(&mut self) -> Result<()> {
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
}

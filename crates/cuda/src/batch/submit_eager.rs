//! Direct stream-ordered eager submission path (and optional per-kernel profiling).

use std::{collections::HashMap, ffi::c_void, ptr, sync::Arc};

use cudarc::driver::{CudaStream, result, sys};
use tensa_core::{BackendError, Result};

use super::{
    CommandBatch,
    storage::{RecordedCublasKind, trace_launch_enabled},
};
use crate::graph::DagEvent;

impl CommandBatch {
    pub(super) fn submit_eager(&mut self, stream: sys::CUstream, prof: bool) -> Result<()> {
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

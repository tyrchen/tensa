//! Command batch recorder implementing [`CommandList`] and [`KernelEncoder`] for
//! [`crate::CpuContext`] (`clade:DES-497`).

use std::fmt;

use tensa_core::{BackendError, CommandList, DeviceView, KernelEncoder, PendingWork, Result};

use crate::{
    buffer::CpuView,
    context::{
        BoundArg, CpuContext, CpuDispatchArgs, CpuKernel, MAX_BINDING_SLOTS, MAX_INLINE_BYTES,
        STACK_INLINE_BYTES,
    },
};

/// Single recorded kernel launch inside a [`CpuCommandBatch`].
struct RecordedDispatch {
    kernel: CpuKernel,
    args: [Option<BoundArg>; MAX_BINDING_SLOTS],
    grid: (usize, usize, usize),
    threadgroups: (usize, usize, usize),
    threadgroup: (usize, usize, usize),
}

/// Records CPU kernel launches and executes them in submission order on commit.
///
/// The first launch is stored inline without heap allocation so single-dispatch CPU ops execute
/// with zero `Vec` allocations.
pub struct CpuCommandBatch {
    current_kernel: Option<CpuKernel>,
    current_args: [Option<BoundArg>; MAX_BINDING_SLOTS],
    first: Option<RecordedDispatch>,
    overflow: Vec<RecordedDispatch>,
    closed: bool,
}

impl fmt::Debug for CpuCommandBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = usize::from(self.first.is_some()) + self.overflow.len();
        f.debug_struct("CpuCommandBatch")
            .field("dispatches", &count)
            .field("closed", &self.closed)
            .finish()
    }
}

impl CpuCommandBatch {
    pub(crate) fn new() -> Self {
        Self {
            current_kernel: None,
            current_args: std::array::from_fn(|_| None),
            first: None,
            overflow: Vec::new(),
            closed: false,
        }
    }

    fn ensure_open(&self) -> Result<()> {
        if self.closed {
            return Err(BackendError::Execution(
                "CpuCommandBatch has already been committed".to_owned(),
            ));
        }
        Ok(())
    }

    fn record_launch(
        &mut self,
        grid: (usize, usize, usize),
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        self.ensure_open()?;
        let kernel = self
            .current_kernel
            .clone()
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuCommandBatch::dispatch",
                reason: "no kernel bound before dispatch".to_owned(),
            })?;
        let dispatch = RecordedDispatch {
            kernel,
            args: self.current_args.clone(),
            grid,
            threadgroups,
            threadgroup,
        };
        if self.first.is_none() {
            self.first = Some(dispatch);
        } else {
            self.overflow.push(dispatch);
        }
        Ok(())
    }

    fn execute_all(&mut self) -> Result<()> {
        self.ensure_open()?;
        self.closed = true;
        if let Some(d) = &self.first {
            let ctx = CpuDispatchArgs::new(
                d.kernel.name(),
                &d.args,
                d.grid,
                d.threadgroups,
                d.threadgroup,
            );
            d.kernel.run(&ctx)?;
        }
        for d in &self.overflow {
            let ctx = CpuDispatchArgs::new(
                d.kernel.name(),
                &d.args,
                d.grid,
                d.threadgroups,
                d.threadgroup,
            );
            d.kernel.run(&ctx)?;
        }
        Ok(())
    }
}

/// Handle to committed CPU batch work.
#[derive(Debug)]
pub struct CpuPendingWork {
    result: Result<()>,
}

impl PendingWork for CpuPendingWork {
    fn wait(self) -> Result<()> {
        self.result
    }
}

impl CommandList for CpuCommandBatch {
    type Pending = CpuPendingWork;

    fn barrier(&mut self) -> Result<()> {
        // CPU batch executes recorded dispatches in strict deterministic order on commit, so
        // barriers are naturally satisfied between consecutive launches.
        self.ensure_open()
    }

    fn dispatch_count(&self) -> usize {
        usize::from(self.first.is_some()) + self.overflow.len()
    }

    fn commit_async(mut self) -> Self::Pending {
        let result = self.execute_all();
        CpuPendingWork { result }
    }

    fn commit_and_wait(mut self) -> Result<()> {
        self.execute_all()
    }
}

impl KernelEncoder<CpuContext> for CpuCommandBatch {
    fn set_kernel(&mut self, kernel: &CpuKernel) -> Result<()> {
        self.ensure_open()?;
        self.current_kernel = Some(kernel.clone());
        Ok(())
    }

    fn set_buffer(&mut self, index: usize, view: CpuView<'_>) -> Result<()> {
        self.ensure_open()?;
        let slot = self
            .current_args
            .get_mut(index)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuCommandBatch::set_buffer",
                reason: format!("binding index {index} >= max slots {MAX_BINDING_SLOTS}"),
            })?;
        *slot = Some(BoundArg::Buffer {
            ptr: view.raw_ptr(),
            len_bytes: view.len_bytes(),
        });
        Ok(())
    }

    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        self.ensure_open()?;
        let size = std::mem::size_of::<T>();
        if size > MAX_INLINE_BYTES {
            return Err(BackendError::InvalidArgs {
                kernel: "CpuCommandBatch::set_bytes",
                reason: format!("inline uniform size {size} exceeds {MAX_INLINE_BYTES} bytes"),
            });
        }
        let slot = self
            .current_args
            .get_mut(index)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "CpuCommandBatch::set_bytes",
                reason: format!("binding index {index} >= max slots {MAX_BINDING_SLOTS}"),
            })?;
        if size <= STACK_INLINE_BYTES {
            let mut buf = [0_u8; STACK_INLINE_BYTES];
            if size > 0 {
                // SAFETY: `value` is a live `T: Copy` of `size` bytes; reading its raw
                // representation copies valid bytes into a stack-allocated array.
                #[allow(unsafe_code)]
                let raw =
                    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size) };
                buf[..size].copy_from_slice(raw);
            }
            *slot = Some(BoundArg::InlineBytes {
                buf,
                len: size as u16,
            });
        } else {
            let mut bytes = Vec::with_capacity(size);
            // SAFETY: `value` is a live `T: Copy` of `size` bytes; reading its raw representation
            // copies valid bytes into an owned buffer.
            #[allow(unsafe_code)]
            let raw = unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size) };
            bytes.extend_from_slice(raw);
            *slot = Some(BoundArg::HeapBytes(bytes));
        }
        Ok(())
    }

    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let tg_x = threadgroup.0.max(1);
        let tg_y = threadgroup.1.max(1);
        let tg_z = threadgroup.2.max(1);
        let threadgroups = (
            grid.0.div_ceil(tg_x),
            grid.1.div_ceil(tg_y),
            grid.2.div_ceil(tg_z),
        );
        self.record_launch(grid, threadgroups, threadgroup)
    }

    fn dispatch_threadgroups(
        &mut self,
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let grid = (
            threadgroups.0.saturating_mul(threadgroup.0),
            threadgroups.1.saturating_mul(threadgroup.1),
            threadgroups.2.saturating_mul(threadgroup.2),
        );
        self.record_launch(grid, threadgroups, threadgroup)
    }
}

//! Parameterized JIT Kernel Cache & Multi-Backend Graph Executor (`clade:DES-497`, M2-PR1).
//!
//! Compiles each fused subgraph ONCE per structural `blake3` key (independent of concrete tensor
//! shapes!) onto Apple Metal (via `MetalContext::compile_source`), NVIDIA CUDA (via NVRTC
//! `CudaContext::compile_source`), or multi-core CPU (`CpuFusedProgram`).
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex},
    time::Instant,
};

use tensa_core::{CommandList, DType, KernelEncoder, KernelLibrary};
use tensa_cpu::{CpuContext, CpuDispatchArgs, CpuKernel};
use tensa_tensor::{Device, Layout, PrimBackend, Shape, Tensor};

use crate::{
    codegen::{CpuFusedProgram, FusedUniforms, emit_cuda_source, emit_metal_msl},
    error::{GraphError, Result},
    fusion::{FusedKernelKind, FusedKernelSpec, FusedStage, FusionPlan, build_fusion_plan},
    ir::{Graph, NodeId},
};

/// Compilation & cache hit telemetry for [`JitCompiler`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitCacheStats {
    /// Number of fused kernels served directly from the in-memory cache (zero compile overhead).
    pub cache_hits: u64,
    /// Number of fused kernels freshly compiled for a new structural `blake3` key.
    pub cache_misses: u64,
    /// Cumulative JIT compilation time in microseconds.
    pub total_compile_us: u64,
}

/// Backend extension compiling a parameterized [`FusedKernelSpec`] into a live [`Backend::Kernel`].
pub trait JitBackend: PrimBackend {
    /// Compiles `spec` into an executable backend kernel taking `external_inputs` buffers,
    /// `out` buffer, and `FusedUniforms`.
    ///
    /// # Errors
    /// Propagates shader / NVRTC compilation errors.
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel>;
}

impl JitBackend for CpuContext {
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel> {
        let prog = Arc::new(CpuFusedProgram::compile(spec));
        let num_in = spec.external_inputs.len();
        let name: Arc<str> = Arc::from(format!("cpu_jit_{}", &spec.cache_key[..12]));
        Ok(CpuKernel::new(name, move |args: &CpuDispatchArgs<'_>| {
            let u: FusedUniforms = args.bytes_as(num_in + 1)?;
            let in_len = match prog.kind {
                FusedKernelKind::Elementwise => u.count as usize,
                FusedKernelKind::ElementwiseReduceLast { .. } => {
                    (u.rows as usize) * (u.cols as usize)
                }
            };
            let out_len = match prog.kind {
                FusedKernelKind::Elementwise => u.count as usize,
                FusedKernelKind::ElementwiseReduceLast { .. } => u.rows as usize,
            };
            let mut in_slices = Vec::with_capacity(num_in);
            for slot in 0..num_in {
                in_slices.push(args.buffer_slice::<f32>(slot, in_len)?);
            }
            let out = args.buffer_mut_slice::<f32>(num_in, out_len)?;
            prog.run(&in_slices, out, u.rows as usize, u.cols as usize);
            Ok(())
        }))
    }
}

#[cfg(target_os = "macos")]
impl JitBackend for tensa_metal::MetalContext {
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel> {
        let msl = emit_metal_msl(spec);
        let lib_name = format!("tensa_jit_{}", &spec.cache_key[..12]);
        let lib = self.compile_source(&lib_name, &msl)?;
        let pipe = lib.kernel("tensa_jit_kernel")?;
        Ok(pipe)
    }
}

#[cfg(feature = "cuda")]
impl JitBackend for tensa_cuda::CudaContext {
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel> {
        let src = emit_cuda_source(spec);
        let lib_name = format!("tensa_jit_{}.cu", &spec.cache_key[..12]);
        let lib = self.compile_source(&lib_name, &src)?;
        let kern = lib.kernel("tensa_jit_kernel")?;
        Ok(kern)
    }
}

/// Thread-safe parameterized JIT compiler & kernel cache shared across graphs on a [`Device`].
pub struct JitCompiler<B: JitBackend> {
    device: Device<B>,
    cache: Arc<Mutex<HashMap<String, Arc<B::Kernel>>>>,
    stats: Arc<Mutex<JitCacheStats>>,
}

impl<B: JitBackend> Clone for JitCompiler<B> {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            cache: Arc::clone(&self.cache),
            stats: Arc::clone(&self.stats),
        }
    }
}

impl<B: JitBackend> fmt::Debug for JitCompiler<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JitCompiler")
            .field("stats", &self.stats())
            .finish()
    }
}

impl<B: JitBackend> JitCompiler<B> {
    /// Creates a new [`JitCompiler`] bound to `device`.
    #[must_use]
    pub fn new(device: Device<B>) -> Self {
        Self {
            device,
            cache: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Mutex::new(JitCacheStats::default())),
        }
    }

    /// Underlying [`Device`].
    #[must_use]
    pub const fn device(&self) -> &Device<B> {
        &self.device
    }

    /// Current cache hit/miss and compile-time telemetry.
    #[must_use]
    pub fn stats(&self) -> JitCacheStats {
        *self
            .stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Runs DCE + fusion partitioning on `graph` and compiles/fetches every fused stage into a
    /// shape-polymorphic [`CompiledGraph`].
    ///
    /// # Errors
    /// Propagates shader / NVRTC compilation errors.
    pub fn compile(&self, graph: &Graph) -> Result<CompiledGraph<B>> {
        let plan = build_fusion_plan(graph);
        let mut compiled_stages = Vec::with_capacity(plan.stages.len());
        for stage in &plan.stages {
            match stage {
                FusedStage::Fused(spec) => {
                    let kernel = self.get_or_compile(spec)?;
                    compiled_stages.push(CompiledStage::Fused {
                        spec: spec.clone(),
                        kernel,
                    });
                }
                FusedStage::Matmul {
                    output,
                    lhs,
                    rhs,
                    trans_a,
                    trans_b,
                } => {
                    compiled_stages.push(CompiledStage::Matmul {
                        output: *output,
                        lhs: *lhs,
                        rhs: *rhs,
                        trans_a: *trans_a,
                        trans_b: *trans_b,
                    });
                }
                FusedStage::SoftmaxLast {
                    output,
                    input,
                    log_mode,
                } => {
                    compiled_stages.push(CompiledStage::SoftmaxLast {
                        output: *output,
                        input: *input,
                        log_mode: *log_mode,
                    });
                }
            }
        }
        let mut input_node_ids = vec![NodeId(0); graph.num_inputs()];
        for n in graph.nodes() {
            if let crate::ir::OpKind::Input { index } = n.op {
                input_node_ids[index] = n.id;
            }
        }
        Ok(CompiledGraph {
            device: self.device.clone(),
            input_node_ids,
            plan,
            stages: compiled_stages,
        })
    }

    fn get_or_compile(&self, spec: &FusedKernelSpec) -> Result<Arc<B::Kernel>> {
        {
            let guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(k) = guard.get(&spec.cache_key) {
                let mut st = self
                    .stats
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.cache_hits = st.cache_hits.saturating_add(1);
                return Ok(Arc::clone(k));
            }
        }
        let t0 = Instant::now();
        let kernel = Arc::new(self.device.backend().compile_fused_kernel(spec)?);
        let elapsed_us = t0.elapsed().as_micros() as u64;
        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(spec.cache_key.clone(), Arc::clone(&kernel));
        }
        {
            let mut st = self
                .stats
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.cache_misses = st.cache_misses.saturating_add(1);
            st.total_compile_us = st.total_compile_us.saturating_add(elapsed_us);
        }
        Ok(kernel)
    }

    /// Generates and returns the parameterized Metal MSL and CUDA C++ source strings for `spec`
    /// (useful for inspection, testing, and cross-backend diagnostics).
    #[must_use]
    pub fn inspect_generated_sources(spec: &FusedKernelSpec) -> (String, String) {
        (emit_metal_msl(spec), emit_cuda_source(spec))
    }
}

enum CompiledStage<B: JitBackend> {
    Fused {
        spec: FusedKernelSpec,
        kernel: Arc<B::Kernel>,
    },
    Matmul {
        output: NodeId,
        lhs: NodeId,
        rhs: NodeId,
        trans_a: bool,
        trans_b: bool,
    },
    SoftmaxLast {
        output: NodeId,
        input: NodeId,
        log_mode: bool,
    },
}

/// Shape-polymorphic compiled graph executable across arbitrary runtime tensor shapes with zero
/// recompilation.
pub struct CompiledGraph<B: JitBackend> {
    device: Device<B>,
    input_node_ids: Vec<NodeId>,
    plan: FusionPlan,
    stages: Vec<CompiledStage<B>>,
}

impl<B: JitBackend> fmt::Debug for CompiledGraph<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledGraph")
            .field("num_inputs", &self.input_node_ids.len())
            .field("original_ops", &self.plan.original_op_count)
            .field("fused_stages", &self.stages.len())
            .finish()
    }
}

impl<B: JitBackend> CompiledGraph<B> {
    /// Underlying [`FusionPlan`] inspection handle.
    #[must_use]
    pub const fn plan(&self) -> &FusionPlan {
        &self.plan
    }

    /// Executes the compiled graph on runtime `inputs`, returning one [`Tensor`] per declared
    /// graph output.
    ///
    /// Works seamlessly across arbitrary dynamic tensor shapes without recompiling any GPU kernel!
    ///
    /// # Errors
    /// Returns [`GraphError::InvalidGraph`] on input arity/shape mismatch or propagates execution
    /// errors.
    pub fn run(&self, inputs: &[&Tensor<B>]) -> Result<Vec<Tensor<B>>> {
        if inputs.len() != self.input_node_ids.len() {
            return Err(GraphError::InvalidGraph(format!(
                "expected {} inputs, got {}",
                self.input_node_ids.len(),
                inputs.len()
            )));
        }

        let mut env: HashMap<NodeId, Tensor<B>> = HashMap::new();
        for (&nid, &t) in self.input_node_ids.iter().zip(inputs) {
            let c = if t.dtype() == DType::F32 {
                t.contiguous()?
            } else {
                t.to_dtype(DType::F32)?.contiguous()?
            };
            env.insert(nid, c);
        }

        for stage in &self.stages {
            match stage {
                CompiledStage::Fused { spec, kernel } => {
                    let out = self.run_fused_stage(spec, kernel, &env)?;
                    env.insert(spec.output_node, out);
                }
                CompiledStage::Matmul {
                    output,
                    lhs,
                    rhs,
                    trans_a,
                    trans_b,
                } => {
                    let a = env.get(lhs).ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing matmul lhs {lhs:?}"))
                    })?;
                    let b = env.get(rhs).ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing matmul rhs {rhs:?}"))
                    })?;
                    let c = a.matmul_transposed(b, *trans_a, *trans_b)?;
                    env.insert(*output, c);
                }
                CompiledStage::SoftmaxLast {
                    output,
                    input,
                    log_mode,
                } => {
                    let a = env.get(input).ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing softmax input {input:?}"))
                    })?;
                    let y = if *log_mode {
                        a.log_softmax(-1)?
                    } else {
                        a.softmax(-1)?
                    };
                    env.insert(*output, y);
                }
            }
        }

        let mut outs = Vec::with_capacity(self.plan.outputs.len());
        for &oid in &self.plan.outputs {
            let t = env
                .get(&oid)
                .ok_or_else(|| GraphError::InvalidGraph(format!("missing output {oid:?}")))?
                .clone();
            outs.push(t);
        }
        Ok(outs)
    }

    fn run_fused_stage(
        &self,
        spec: &FusedKernelSpec,
        kernel: &B::Kernel,
        env: &HashMap<NodeId, Tensor<B>>,
    ) -> Result<Tensor<B>> {
        // Resolve input tensors & validate common shape (broadcasting scalar/smaller inputs if
        // needed)
        let mut raw_inputs = Vec::with_capacity(spec.external_inputs.len());
        let mut common_shape = Shape::scalar();
        for &eid in &spec.external_inputs {
            let t = env.get(&eid).ok_or_else(|| {
                GraphError::InvalidGraph(format!("missing fused input node {eid:?}"))
            })?;
            if common_shape.rank() == 0 {
                common_shape = t.shape().clone();
            } else {
                common_shape = Shape::broadcast(common_shape.dims(), t.dims())?;
            }
            raw_inputs.push(t);
        }
        let mut aligned = Vec::with_capacity(raw_inputs.len());
        for t in raw_inputs {
            if t.dims() == common_shape.dims() {
                aligned.push(t.contiguous()?);
            } else {
                aligned.push(t.broadcast_to(common_shape.dims())?.contiguous()?);
            }
        }

        let numel = common_shape.numel();
        let (out_shape, uniforms, is_reduce) = match spec.kind {
            FusedKernelKind::Elementwise => (
                common_shape.clone(),
                FusedUniforms {
                    count: numel as u32,
                    rows: 1,
                    cols: numel as u32,
                    _pad: 0,
                },
                false,
            ),
            FusedKernelKind::ElementwiseReduceLast { keepdim, .. } => {
                if common_shape.rank() == 0 {
                    return Err(GraphError::InvalidGraph(
                        "ReduceLast requires input rank >= 1".to_owned(),
                    ));
                }
                let cols = *common_shape.dims().last().unwrap_or(&1);
                let rows = numel / cols.max(1);
                let mut od = common_shape.dims()[..common_shape.rank() - 1].to_vec();
                if keepdim {
                    od.push(1);
                }
                (
                    Shape::new(od),
                    FusedUniforms {
                        count: numel as u32,
                        rows: rows as u32,
                        cols: cols as u32,
                        _pad: 0,
                    },
                    true,
                )
            }
        };

        let out_bytes = out_shape.numel() * std::mem::size_of::<f32>();
        let out_buf = Arc::new(
            self.device
                .allocator()
                .alloc(out_bytes, self.device.placement())?,
        );
        let out_tensor = Tensor::from_storage(
            self.device.clone(),
            out_buf,
            Layout::contiguous(out_shape),
            DType::F32,
        )?;

        if out_tensor.numel() == 0 {
            return Ok(out_tensor);
        }

        self.device.flush()?;
        let mut batch = self.device.backend().begin_batch()?;
        batch.set_kernel(kernel)?;
        for (slot, t) in aligned.iter().enumerate() {
            batch.set_buffer(slot, t.storage().view()?)?;
        }
        let out_slot = aligned.len();
        batch.set_buffer(out_slot, out_tensor.storage().view()?)?;
        batch.set_bytes(out_slot + 1, &uniforms)?;
        if is_reduce {
            batch.dispatch_threadgroups((uniforms.rows as usize, 1, 1), (256, 1, 1))?;
        } else {
            let n = uniforms.count as usize;
            batch.dispatch_threads((n, 1, 1), (256.min(n), 1, 1))?;
        }
        batch.commit_and_wait()?;

        Ok(out_tensor)
    }
}

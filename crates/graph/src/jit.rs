//! Parameterized JIT Kernel Cache & Multi-Backend Graph Executor (`clade:DES-497` M2-PR1,
//! `clade:DES-545` §3.2, `clade:PLAN-125` PR-6.1).
//!
//! Compiles each fused subgraph ONCE per `(structural blake3 key, DType)` onto Apple Metal
//! (`MetalContext::compile_source`), NVIDIA CUDA (NVRTC `CudaContext::compile_source`), or
//! multi-core CPU (`CpuFusedProgram`) with:
//! - Native `F32`, `BF16`, and `F16` storage I/O with FP32 internal register accumulation;
//! - Static [`LivenessPlan`] single-arena buffer reuse (`MemoryPlanner::plan`);
//! - Single-`CommandList` batching across contiguous fused stages (zero per-stage host stalls);
//! - Persistent `blake3`-keyed on-disk source cache (`~/.cache/tensa/jit/v1/`).
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fmt,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

static DISK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

use tensa_core::{CommandList, DType, KernelEncoder, KernelLibrary};
use tensa_cpu::{CpuContext, CpuDispatchArgs, CpuKernel};
use tensa_tensor::{Device, Layout, PooledBuffer, PrimBackend, Shape, Tensor};

use crate::{
    codegen::{
        CpuFusedProgram, FusedUniforms, emit_cuda_source, emit_cuda_source_for_dtype,
        emit_metal_msl, emit_metal_msl_for_dtype,
    },
    error::{GraphError, Result},
    fusion::{FusedKernelKind, FusedKernelSpec, FusedStage, FusionPlan, build_fusion_plan},
    ir::{Graph, NodeId},
    memory::{LivenessPlan, MemoryPlanner},
};

/// Compilation & cache hit telemetry for [`JitCompiler`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JitCacheStats {
    /// Number of fused kernels served directly from the in-memory cache (zero compile overhead).
    pub cache_hits: u64,
    /// Number of fused kernels freshly compiled for a new `(blake3 key, dtype)`.
    pub cache_misses: u64,
    /// Number of cold-start compilations whose generated kernel source was fetched from the
    /// persistent on-disk `blake3` cache (`~/.cache/tensa/jit/v1/`).
    pub disk_cache_hits: u64,
    /// Cumulative JIT compilation time in microseconds.
    pub total_compile_us: u64,
}

fn dtype_tag(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        _ => "f32",
    }
}

fn normalize_jit_dtype(dtype: DType) -> Result<DType> {
    match dtype {
        DType::F32 | DType::BF16 | DType::F16 => Ok(dtype),
        other => Err(GraphError::InvalidGraph(format!(
            "JitCompiler only supports F32/BF16/F16 storage dtypes, got {other:?}"
        ))),
    }
}

fn default_disk_cache_dir() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("TENSA_JIT_CACHE_DIR") {
        let trimmed = v.trim();
        if trimmed.is_empty() || trimmed == "0" {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return Some(PathBuf::from(xdg).join("tensa").join("jit").join("v1"));
    }
    let home = std::env::var("HOME").ok()?;
    if home.trim().is_empty() {
        return None;
    }
    Some(
        PathBuf::from(home)
            .join(".cache")
            .join("tensa")
            .join("jit")
            .join("v1"),
    )
}

fn is_valid_hex_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 128
        && key
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b'_' || b.is_ascii_lowercase())
}

/// Backend extension compiling a parameterized [`FusedKernelSpec`] into a live [`Backend::Kernel`].
pub trait JitBackend: PrimBackend {
    /// Compiles `spec` into an executable FP32 backend kernel taking `external_inputs` buffers,
    /// `out` buffer, and `FusedUniforms`.
    ///
    /// # Errors
    /// Propagates shader / NVRTC compilation errors.
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel>;

    /// Compiles `spec` for a specific storage `dtype` (`F32`, `BF16`, or `F16`) with FP32 internal
    /// accumulation (`clade:PLAN-125` PR-6.1).
    ///
    /// # Errors
    /// Propagates shader / NVRTC compilation errors.
    fn compile_fused_kernel_typed(
        &self,
        spec: &FusedKernelSpec,
        dtype: DType,
    ) -> Result<Self::Kernel> {
        if dtype == DType::F32 {
            self.compile_fused_kernel(spec)
        } else {
            Err(GraphError::InvalidGraph(format!(
                "backend {} does not implement typed JIT for {dtype:?}",
                Self::NAME
            )))
        }
    }

    /// Emits or compiles from pre-generated source text when supported (used with on-disk source
    /// cache). Returns `None` for CPU bytecode backends.
    fn emit_kernel_source(_spec: &FusedKernelSpec, _dtype: DType) -> Option<String> {
        None
    }

    /// Compiles from cached source string on GPU backends.
    ///
    /// # Errors
    /// Propagates shader / NVRTC compilation errors.
    fn compile_from_source(
        &self,
        spec: &FusedKernelSpec,
        dtype: DType,
        _source: &str,
    ) -> Result<Self::Kernel> {
        self.compile_fused_kernel_typed(spec, dtype)
    }
}

impl JitBackend for CpuContext {
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel> {
        self.compile_fused_kernel_typed(spec, DType::F32)
    }

    fn compile_fused_kernel_typed(
        &self,
        spec: &FusedKernelSpec,
        dtype: DType,
    ) -> Result<Self::Kernel> {
        let dtype = normalize_jit_dtype(dtype)?;
        let prog = Arc::new(CpuFusedProgram::compile(spec));
        let num_in = spec.external_inputs.len();
        let name: Arc<str> = Arc::from(format!(
            "cpu_jit_{}_{}",
            dtype_tag(dtype),
            &spec.cache_key[..12.min(spec.cache_key.len())]
        ));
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
            if dtype == DType::F32 {
                let mut in_slices = Vec::with_capacity(num_in);
                for slot in 0..num_in {
                    in_slices.push(args.buffer_slice::<f32>(slot, in_len)?);
                }
                let out = args.buffer_mut_slice::<f32>(num_in, out_len)?;
                prog.run(&in_slices, out, u.rows as usize, u.cols as usize);
            } else {
                let mut in_slices = Vec::with_capacity(num_in);
                for slot in 0..num_in {
                    in_slices.push(args.buffer_slice::<u16>(slot, in_len)?);
                }
                let out = args.buffer_mut_slice::<u16>(num_in, out_len)?;
                prog.run_u16(&in_slices, out, u.rows as usize, u.cols as usize, dtype);
            }
            Ok(())
        }))
    }
}

#[cfg(target_os = "macos")]
impl JitBackend for tensa_metal::MetalContext {
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel> {
        self.compile_fused_kernel_typed(spec, DType::F32)
    }

    fn compile_fused_kernel_typed(
        &self,
        spec: &FusedKernelSpec,
        dtype: DType,
    ) -> Result<Self::Kernel> {
        let msl = emit_metal_msl_for_dtype(spec, dtype);
        self.compile_from_source(spec, dtype, &msl)
    }

    fn emit_kernel_source(spec: &FusedKernelSpec, dtype: DType) -> Option<String> {
        Some(emit_metal_msl_for_dtype(spec, dtype))
    }

    fn compile_from_source(
        &self,
        spec: &FusedKernelSpec,
        dtype: DType,
        source: &str,
    ) -> Result<Self::Kernel> {
        let lib_name = format!(
            "tensa_jit_{}_{}",
            dtype_tag(dtype),
            &spec.cache_key[..12.min(spec.cache_key.len())]
        );
        let lib = self.compile_source(&lib_name, source)?;
        let pipe = lib.kernel("tensa_jit_kernel")?;
        Ok(pipe)
    }
}

#[cfg(feature = "cuda")]
impl JitBackend for tensa_cuda::CudaContext {
    fn compile_fused_kernel(&self, spec: &FusedKernelSpec) -> Result<Self::Kernel> {
        self.compile_fused_kernel_typed(spec, DType::F32)
    }

    fn compile_fused_kernel_typed(
        &self,
        spec: &FusedKernelSpec,
        dtype: DType,
    ) -> Result<Self::Kernel> {
        let src = emit_cuda_source_for_dtype(spec, dtype);
        self.compile_from_source(spec, dtype, &src)
    }

    fn emit_kernel_source(spec: &FusedKernelSpec, dtype: DType) -> Option<String> {
        Some(emit_cuda_source_for_dtype(spec, dtype))
    }

    fn compile_from_source(
        &self,
        spec: &FusedKernelSpec,
        dtype: DType,
        source: &str,
    ) -> Result<Self::Kernel> {
        let lib_name = format!(
            "tensa_jit_{}_{}.cu",
            dtype_tag(dtype),
            &spec.cache_key[..12.min(spec.cache_key.len())]
        );
        let lib = self.compile_source(&lib_name, source)?;
        let kern = lib.kernel("tensa_jit_kernel")?;
        Ok(kern)
    }
}

/// Thread-safe parameterized JIT compiler & kernel cache shared across graphs on a [`Device`].
pub struct JitCompiler<B: JitBackend> {
    device: Device<B>,
    cache: Arc<Mutex<HashMap<String, Arc<B::Kernel>>>>,
    stats: Arc<Mutex<JitCacheStats>>,
    disk_cache_dir: Option<PathBuf>,
}

impl<B: JitBackend> Clone for JitCompiler<B> {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            cache: Arc::clone(&self.cache),
            stats: Arc::clone(&self.stats),
            disk_cache_dir: self.disk_cache_dir.clone(),
        }
    }
}

impl<B: JitBackend> fmt::Debug for JitCompiler<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JitCompiler")
            .field("stats", &self.stats())
            .field("disk_cache_dir", &self.disk_cache_dir)
            .finish()
    }
}

impl<B: JitBackend> JitCompiler<B> {
    /// Creates a new [`JitCompiler`] bound to `device` with default on-disk cache
    /// (`~/.cache/tensa/jit/v1/`).
    #[must_use]
    pub fn new(device: Device<B>) -> Self {
        Self {
            device,
            cache: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Mutex::new(JitCacheStats::default())),
            disk_cache_dir: default_disk_cache_dir(),
        }
    }

    /// Overrides (or disables with `None`) the persistent `blake3`-keyed on-disk JIT cache
    /// directory.
    #[must_use]
    pub fn with_disk_cache_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.disk_cache_dir = dir;
        self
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

    /// Runs DCE + fusion partitioning on `graph` and compiles/fetches every fused stage in FP32
    /// into a shape-polymorphic [`CompiledGraph`].
    ///
    /// # Errors
    /// Propagates shader / NVRTC compilation errors.
    pub fn compile(&self, graph: &Graph) -> Result<CompiledGraph<B>> {
        self.compile_for_dtype(graph, DType::F32)
    }

    /// Runs DCE + fusion partitioning on `graph` and compiles/fetches every fused stage for
    /// `dtype` (`F32`, `BF16`, or `F16`, with FP32 internal accumulation).
    ///
    /// # Errors
    /// Returns [`GraphError::InvalidGraph`] for unsupported dtypes or propagates shader / NVRTC
    /// compilation errors.
    pub fn compile_for_dtype(&self, graph: &Graph, dtype: DType) -> Result<CompiledGraph<B>> {
        let dtype = normalize_jit_dtype(dtype)?;
        let plan = build_fusion_plan(graph);
        let mut compiled_stages = Vec::with_capacity(plan.stages.len());
        for stage in &plan.stages {
            match stage {
                FusedStage::Fused(spec) => {
                    let kernel = self.get_or_compile(spec, dtype)?;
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
            dtype,
            input_node_ids,
            plan,
            stages: compiled_stages,
            last_liveness: Mutex::new(None),
        })
    }

    fn disk_cache_path(&self, full_key: &str) -> Option<PathBuf> {
        let dir = self.disk_cache_dir.as_ref()?;
        if !is_valid_hex_key(full_key) {
            return None;
        }
        Some(dir.join(format!("{full_key}.src")))
    }

    #[allow(clippy::disallowed_methods)]
    fn get_or_compile(&self, spec: &FusedKernelSpec, dtype: DType) -> Result<Arc<B::Kernel>> {
        let backend_tag = B::NAME.to_ascii_lowercase();
        let full_key = format!("{backend_tag}_{}_{}", dtype_tag(dtype), spec.cache_key);
        {
            let guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(k) = guard.get(&full_key) {
                let mut st = self
                    .stats
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.cache_hits = st.cache_hits.saturating_add(1);
                return Ok(Arc::clone(k));
            }
        }

        let t0 = Instant::now();
        let mut hit_disk = false;
        let kernel = if let Some(path) = self.disk_cache_path(&full_key) {
            if let Ok(cached_src) = std::fs::read_to_string(&path)
                && !cached_src.is_empty()
            {
                hit_disk = true;
                Arc::new(
                    self.device
                        .backend()
                        .compile_from_source(spec, dtype, &cached_src)?,
                )
            } else {
                let emitted = B::emit_kernel_source(spec, dtype);
                let seq = DISK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
                let compiled = if let Some(ref src) = emitted {
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    if std::fs::write(&tmp, src).is_ok() {
                        if std::fs::rename(&tmp, &path).is_err() {
                            let _ = std::fs::remove_file(&tmp);
                        }
                    } else {
                        let _ = std::fs::remove_file(&tmp);
                    }
                    self.device
                        .backend()
                        .compile_from_source(spec, dtype, src)?
                } else {
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let marker = format!("cpu_jit:{full_key}\n");
                    if std::fs::write(&tmp, marker).is_ok() {
                        if std::fs::rename(&tmp, &path).is_err() {
                            let _ = std::fs::remove_file(&tmp);
                        }
                    } else {
                        let _ = std::fs::remove_file(&tmp);
                    }
                    self.device
                        .backend()
                        .compile_fused_kernel_typed(spec, dtype)?
                };
                Arc::new(compiled)
            }
        } else {
            Arc::new(
                self.device
                    .backend()
                    .compile_fused_kernel_typed(spec, dtype)?,
            )
        };
        let elapsed_us = t0.elapsed().as_micros() as u64;
        {
            let mut guard = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(full_key, Arc::clone(&kernel));
        }
        {
            let mut st = self
                .stats
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.cache_misses = st.cache_misses.saturating_add(1);
            if hit_disk {
                st.disk_cache_hits = st.disk_cache_hits.saturating_add(1);
            }
            st.total_compile_us = st.total_compile_us.saturating_add(elapsed_us);
        }
        Ok(kernel)
    }

    /// Generates and returns the parameterized Metal MSL and CUDA C++ source strings for `spec`
    /// in FP32.
    #[must_use]
    pub fn inspect_generated_sources(spec: &FusedKernelSpec) -> (String, String) {
        (emit_metal_msl(spec), emit_cuda_source(spec))
    }

    /// Generates and returns the parameterized Metal MSL and CUDA C++ source strings for `spec`
    /// in `dtype` (`F32`, `BF16`, or `F16`).
    #[must_use]
    pub fn inspect_generated_sources_for_dtype(
        spec: &FusedKernelSpec,
        dtype: DType,
    ) -> (String, String) {
        (
            emit_metal_msl_for_dtype(spec, dtype),
            emit_cuda_source_for_dtype(spec, dtype),
        )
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
/// recompilation, single-arena [`LivenessPlan`] buffer reuse, and single-batch command encoding.
pub struct CompiledGraph<B: JitBackend> {
    device: Device<B>,
    dtype: DType,
    input_node_ids: Vec<NodeId>,
    plan: FusionPlan,
    stages: Vec<CompiledStage<B>>,
    last_liveness: Mutex<Option<LivenessPlan>>,
}

impl<B: JitBackend> fmt::Debug for CompiledGraph<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledGraph")
            .field("dtype", &self.dtype)
            .field("num_inputs", &self.input_node_ids.len())
            .field("original_ops", &self.plan.original_op_count)
            .field("fused_stages", &self.stages.len())
            .finish()
    }
}

fn infer_stage_shapes<B: JitBackend>(
    stages: &[CompiledStage<B>],
    input_shapes: &HashMap<NodeId, Shape>,
) -> Result<HashMap<NodeId, Shape>> {
    let mut shapes = input_shapes.clone();
    for stage in stages {
        match stage {
            CompiledStage::Fused { spec, .. } => {
                let mut common = Shape::scalar();
                for &eid in &spec.external_inputs {
                    let s = shapes.get(&eid).ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing fused input node {eid:?}"))
                    })?;
                    common = if common.rank() == 0 {
                        s.clone()
                    } else {
                        Shape::broadcast(common.dims(), s.dims())?
                    };
                }
                let out_shape = match spec.kind {
                    FusedKernelKind::Elementwise => common,
                    FusedKernelKind::ElementwiseReduceLast { keepdim, .. } => {
                        if common.rank() == 0 {
                            return Err(GraphError::InvalidGraph(
                                "ReduceLast requires input rank >= 1".to_owned(),
                            ));
                        }
                        let mut od = common.dims()[..common.rank() - 1].to_vec();
                        if keepdim {
                            od.push(1);
                        }
                        Shape::new(od)
                    }
                };
                shapes.insert(spec.output_node, out_shape);
            }
            CompiledStage::Matmul {
                output,
                lhs,
                rhs,
                trans_a,
                trans_b,
            } => {
                let a = shapes.get(lhs).ok_or_else(|| {
                    GraphError::InvalidGraph(format!("missing matmul lhs {lhs:?}"))
                })?;
                let b = shapes.get(rhs).ok_or_else(|| {
                    GraphError::InvalidGraph(format!("missing matmul rhs {rhs:?}"))
                })?;
                if a.rank() < 2 || b.rank() < 2 {
                    return Err(GraphError::InvalidGraph(
                        "Matmul inputs must have rank >= 2".to_owned(),
                    ));
                }
                let m = if *trans_a {
                    a.dims()[a.rank() - 1]
                } else {
                    a.dims()[a.rank() - 2]
                };
                let n = if *trans_b {
                    b.dims()[b.rank() - 2]
                } else {
                    b.dims()[b.rank() - 1]
                };
                let batch_shape =
                    Shape::broadcast(&a.dims()[..a.rank() - 2], &b.dims()[..b.rank() - 2])?;
                let mut od = batch_shape.dims().to_vec();
                od.push(m);
                od.push(n);
                shapes.insert(*output, Shape::new(od));
            }
            CompiledStage::SoftmaxLast { output, input, .. } => {
                let s = shapes
                    .get(input)
                    .ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing softmax input {input:?}"))
                    })?
                    .clone();
                shapes.insert(*output, s);
            }
        }
    }
    Ok(shapes)
}

fn tensor_slice_view<B: PrimBackend>(t: &Tensor<B>) -> Result<B::View<'_>> {
    let elem_bytes = t.dtype().byte_size();
    let byte_off = t.layout().offset_elems().saturating_mul(elem_bytes);
    let byte_len = t.numel().saturating_mul(elem_bytes);
    Ok(t.storage().slice(byte_off, byte_len)?)
}

impl<B: JitBackend> CompiledGraph<B> {
    /// Underlying [`FusionPlan`] inspection handle.
    #[must_use]
    pub const fn plan(&self) -> &FusionPlan {
        &self.plan
    }

    /// Storage [`DType`] this graph was compiled for (`F32`, `BF16`, or `F16`).
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the most recent [`LivenessPlan`] computed during [`Self::run`].
    #[must_use]
    pub fn last_liveness_plan(&self) -> Option<LivenessPlan> {
        self.last_liveness
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Executes the compiled graph on runtime `inputs`, binding all intermediate fused outputs to
    /// a single [`LivenessPlan`]-packed arena buffer and encoding contiguous fused stages into one
    /// single [`CommandList`] batch (`clade:PLAN-125` PR-6.1).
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

        let elem_bytes = self.dtype.byte_size();
        let mut env: HashMap<NodeId, Tensor<B>> = HashMap::new();
        let mut input_shapes: HashMap<NodeId, Shape> = HashMap::new();
        for (&nid, &t) in self.input_node_ids.iter().zip(inputs) {
            let c = if t.dtype() == self.dtype {
                t.contiguous()?
            } else {
                t.to_dtype(self.dtype)?.contiguous()?
            };
            input_shapes.insert(nid, c.shape().clone());
            env.insert(nid, c);
        }

        // 1. Shape inference + static liveness arena planning (single PooledBuffer allocation).
        let stage_shapes = infer_stage_shapes(&self.stages, &input_shapes)?;
        let node_byte_sizes: HashMap<NodeId, usize> = stage_shapes
            .iter()
            .map(|(&nid, sh)| (nid, sh.numel().saturating_mul(elem_bytes)))
            .collect();
        let liveness = MemoryPlanner::plan_fused_only(&self.plan, &node_byte_sizes);
        let arena: Option<Arc<PooledBuffer<B>>> = if liveness.arena_bytes > 0 {
            Some(Arc::new(
                self.device
                    .allocator()
                    .alloc(liveness.arena_bytes, self.device.placement())?,
            ))
        } else {
            None
        };
        if let Ok(mut guard) = self.last_liveness.lock() {
            *guard = Some(liveness.clone());
        }

        // 2. Single-batch encoding across contiguous fused stages.
        self.device.flush()?;
        let mut active_batch: Option<B::Batch> = None;
        let mut keep_alive_broadcasts: Vec<Tensor<B>> = Vec::new();

        let async_stream = self.device.backend().supports_whole_step_graph();
        let flush_active_batch =
            |batch_slot: &mut Option<B::Batch>, keep: &mut Vec<Tensor<B>>| -> Result<()> {
                if let Some(b) = batch_slot.take() {
                    if async_stream {
                        let _pending = b.commit_async();
                    } else {
                        b.commit_and_wait()?;
                    }
                    keep.clear();
                }
                Ok(())
            };

        for stage in &self.stages {
            match stage {
                CompiledStage::Fused { spec, kernel } => {
                    let mut raw_inputs = Vec::with_capacity(spec.external_inputs.len());
                    let mut common_shape = Shape::scalar();
                    for &eid in &spec.external_inputs {
                        let t = env.get(&eid).ok_or_else(|| {
                            GraphError::InvalidGraph(format!("missing fused input node {eid:?}"))
                        })?;
                        common_shape = if common_shape.rank() == 0 {
                            t.shape().clone()
                        } else {
                            Shape::broadcast(common_shape.dims(), t.dims())?
                        };
                        raw_inputs.push(t.clone());
                    }

                    // If broadcasting materializes a new tensor via `device.enqueue`, flush any
                    // open batch first so stream ordering is preserved.
                    let needs_broadcast = raw_inputs
                        .iter()
                        .any(|t| t.dims() != common_shape.dims() || !t.is_contiguous());
                    if needs_broadcast {
                        flush_active_batch(&mut active_batch, &mut keep_alive_broadcasts)?;
                    }
                    let mut aligned = Vec::with_capacity(raw_inputs.len());
                    for t in raw_inputs {
                        if t.dims() == common_shape.dims() && t.is_contiguous() {
                            aligned.push(t);
                        } else {
                            let materialized = t.broadcast_to(common_shape.dims())?.contiguous()?;
                            aligned.push(materialized);
                        }
                    }
                    if needs_broadcast {
                        self.device.flush()?;
                    }

                    let numel = common_shape.numel();
                    let count_u32 = u32::try_from(numel).map_err(|_| {
                        GraphError::InvalidGraph(format!(
                            "JIT stage numel={numel} exceeds u32::MAX"
                        ))
                    })?;
                    let (out_shape, uniforms, is_reduce) = match spec.kind {
                        FusedKernelKind::Elementwise => (
                            common_shape.clone(),
                            FusedUniforms {
                                count: count_u32,
                                rows: 1,
                                cols: count_u32,
                                _pad: 0,
                            },
                            false,
                        ),
                        FusedKernelKind::ElementwiseReduceLast { keepdim, .. } => {
                            let cols = *common_shape.dims().last().unwrap_or(&1);
                            let rows = numel / cols.max(1);
                            let rows_u32 = u32::try_from(rows).map_err(|_| {
                                GraphError::InvalidGraph(format!(
                                    "JIT reduce rows={rows} exceeds u32::MAX"
                                ))
                            })?;
                            let cols_u32 = u32::try_from(cols).map_err(|_| {
                                GraphError::InvalidGraph(format!(
                                    "JIT reduce cols={cols} exceeds u32::MAX"
                                ))
                            })?;
                            let mut od = common_shape.dims()[..common_shape.rank() - 1].to_vec();
                            if keepdim {
                                od.push(1);
                            }
                            (
                                Shape::new(od),
                                FusedUniforms {
                                    count: count_u32,
                                    rows: rows_u32,
                                    cols: cols_u32,
                                    _pad: 0,
                                },
                                true,
                            )
                        }
                    };

                    // Bind output directly into the pre-allocated single LivenessPlan arena!
                    let out_tensor = if let (Some(arena_buf), Some(slot)) =
                        (&arena, liveness.slots.get(&spec.output_node))
                    {
                        let offset_elems = slot.offset_bytes / elem_bytes;
                        let strides = out_shape.contiguous_strides();
                        let layout = Layout::from_parts(out_shape, strides, offset_elems)?;
                        Tensor::from_storage(
                            self.device.clone(),
                            Arc::clone(arena_buf),
                            layout,
                            self.dtype,
                        )?
                    } else {
                        let out_bytes = out_shape.numel() * elem_bytes;
                        let out_buf = Arc::new(
                            self.device
                                .allocator()
                                .alloc(out_bytes, self.device.placement())?,
                        );
                        Tensor::from_storage(
                            self.device.clone(),
                            out_buf,
                            Layout::contiguous(out_shape),
                            self.dtype,
                        )?
                    };

                    if out_tensor.numel() > 0 {
                        let batch = match active_batch.as_mut() {
                            Some(b) => {
                                b.barrier()?;
                                b
                            }
                            None => {
                                active_batch = Some(self.device.backend().begin_batch()?);
                                active_batch.as_mut().ok_or_else(|| {
                                    GraphError::InvalidGraph("failed to open JIT batch".to_owned())
                                })?
                            }
                        };
                        batch.set_kernel(kernel)?;
                        for (slot, t) in aligned.iter().enumerate() {
                            batch.set_buffer(slot, tensor_slice_view(t)?)?;
                        }
                        let out_slot = aligned.len();
                        batch.set_buffer(out_slot, tensor_slice_view(&out_tensor)?)?;
                        batch.set_bytes(out_slot + 1, &uniforms)?;
                        if is_reduce {
                            batch.dispatch_threadgroups(
                                (uniforms.rows as usize, 1, 1),
                                (256, 1, 1),
                            )?;
                        } else {
                            let n = uniforms.count as usize;
                            batch.dispatch_threads((n, 1, 1), (256.min(n), 1, 1))?;
                        }
                        keep_alive_broadcasts.extend(aligned);
                    }
                    env.insert(spec.output_node, out_tensor);
                }
                CompiledStage::Matmul {
                    output,
                    lhs,
                    rhs,
                    trans_a,
                    trans_b,
                } => {
                    flush_active_batch(&mut active_batch, &mut keep_alive_broadcasts)?;
                    let a = env.get(lhs).ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing matmul lhs {lhs:?}"))
                    })?;
                    let b = env.get(rhs).ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing matmul rhs {rhs:?}"))
                    })?;
                    let c = a.matmul_transposed(b, *trans_a, *trans_b)?;
                    self.device.flush()?;
                    env.insert(*output, c);
                }
                CompiledStage::SoftmaxLast {
                    output,
                    input,
                    log_mode,
                } => {
                    flush_active_batch(&mut active_batch, &mut keep_alive_broadcasts)?;
                    let a = env.get(input).ok_or_else(|| {
                        GraphError::InvalidGraph(format!("missing softmax input {input:?}"))
                    })?;
                    let y = if *log_mode {
                        a.log_softmax(-1)?
                    } else {
                        a.softmax(-1)?
                    };
                    self.device.flush()?;
                    env.insert(*output, y);
                }
            }
        }
        flush_active_batch(&mut active_batch, &mut keep_alive_broadcasts)?;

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
}

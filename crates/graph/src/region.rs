//! Transparent Autograd Region Compilation (`compile_region`) bridging `tensa-autograd`
//! [`Variable`]s with [`JitCompiler`] (`clade:DES-545` §3.2, `clade:PLAN-125` PR-6.1).
//!
//! Compiles a pure fused forward region once per `(region_key, dtype)` via [`JitCompiler`],
//! caches the resulting shape-polymorphic [`CompiledGraph`], executes it in a single arena/batch,
//! and hooks seamlessly into reverse-mode autograd via [`tensa_autograd::apply_custom`].
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex},
};

use tensa_autograd::{AutogradError, CustomFunction, FunctionCtx, Variable, apply_custom};
use tensa_core::DType;
use tensa_tensor::Tensor;

use crate::{
    error::{GraphError, Result},
    ir::{GraphBuilder, NodeId},
    jit::{CompiledGraph, JitBackend, JitCompiler},
};

type RegionCacheMap<B> = HashMap<(String, DType, usize), Arc<CompiledGraph<B>>>;

/// Cached region compiler pairing [`JitCompiler`] with a `(key, dtype)` -> [`CompiledGraph`]
/// registry for zero-overhead repeated forward/backward execution across dynamic shapes.
pub struct RegionCompiler<B: JitBackend> {
    jit: JitCompiler<B>,
    regions: Mutex<RegionCacheMap<B>>,
}

impl<B: JitBackend> fmt::Debug for RegionCompiler<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.regions.lock().map_or(0, |guard| guard.len());
        f.debug_struct("RegionCompiler")
            .field("jit", &self.jit)
            .field("cached_regions", &count)
            .finish()
    }
}

impl<B: JitBackend> RegionCompiler<B> {
    /// Creates a [`RegionCompiler`] backed by `jit`.
    #[must_use]
    pub fn new(jit: JitCompiler<B>) -> Self {
        Self {
            jit,
            regions: Mutex::new(HashMap::new()),
        }
    }

    /// Underlying [`JitCompiler`] (for cache statistics inspection).
    #[must_use]
    pub const fn jit(&self) -> &JitCompiler<B> {
        &self.jit
    }

    /// Compiles (once per `(key, dtype)`) and executes a fused forward region on `inputs`,
    /// attaching `backward_fn` to the autograd tape whenever any input requires grad.
    ///
    /// - `build_ir` constructs the forward [`Graph`] given a fresh [`GraphBuilder`] and input
    ///   [`NodeId`] slice matching `inputs.len()`.
    /// - `backward_fn` computes `d_inputs` given `(saved_inputs, grad_out)` (can itself invoke a
    ///   compiled backward region or fused ops).
    ///
    /// # Errors
    /// Propagates JIT compilation, graph execution, or autograd errors.
    pub fn compile_region<F, G>(
        &self,
        key: &str,
        inputs: &[&Variable<B>],
        build_ir: F,
        backward_fn: G,
    ) -> Result<Variable<B>>
    where
        F: FnOnce(&mut GraphBuilder, &[NodeId]) -> NodeId,
        G: Fn(&[Tensor<B>], &Variable<B>) -> tensa_autograd::Result<Vec<Option<Variable<B>>>>
            + Send
            + Sync
            + 'static,
    {
        if inputs.is_empty() {
            return Err(GraphError::InvalidGraph(
                "compile_region requires at least one input variable".to_owned(),
            ));
        }
        let dtype = inputs[0].data().dtype();
        let compiled = self.get_or_build(key, dtype, inputs.len(), build_ir)?;
        let op = CompiledRegionOp {
            compiled,
            backward_fn,
        };
        apply_custom(op, inputs)
            .map_err(|e| GraphError::InvalidGraph(format!("compile_region failed: {e}")))
    }

    fn get_or_build<F>(
        &self,
        key: &str,
        dtype: DType,
        num_inputs: usize,
        build_ir: F,
    ) -> Result<Arc<CompiledGraph<B>>>
    where
        F: FnOnce(&mut GraphBuilder, &[NodeId]) -> NodeId,
    {
        let cache_key = (key.to_owned(), dtype, num_inputs);
        {
            let guard = self
                .regions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(cg) = guard.get(&cache_key) {
                return Ok(Arc::clone(cg));
            }
        }
        let mut gb = GraphBuilder::new();
        let mut in_ids = Vec::with_capacity(num_inputs);
        for _ in 0..num_inputs {
            in_ids.push(gb.input(dtype));
        }
        let out_id = build_ir(&mut gb, &in_ids);
        let graph = gb.finish(vec![out_id]);
        let compiled = Arc::new(self.jit.compile_for_dtype(&graph, dtype)?);
        {
            let mut guard = self
                .regions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(cache_key, Arc::clone(&compiled));
        }
        Ok(compiled)
    }
}

struct CompiledRegionOp<B: JitBackend, G> {
    compiled: Arc<CompiledGraph<B>>,
    backward_fn: G,
}

impl<B: JitBackend, G> fmt::Debug for CompiledRegionOp<B, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledRegionOp")
            .field("compiled", &self.compiled)
            .finish_non_exhaustive()
    }
}

impl<B, G> CustomFunction<B> for CompiledRegionOp<B, G>
where
    B: JitBackend,
    G: Fn(&[Tensor<B>], &Variable<B>) -> tensa_autograd::Result<Vec<Option<Variable<B>>>>
        + Send
        + Sync
        + 'static,
{
    fn name(&self) -> &'static str {
        "CompiledRegion"
    }

    fn forward(
        &self,
        ctx: &mut FunctionCtx<B>,
        inputs: &[Tensor<B>],
    ) -> tensa_autograd::Result<Tensor<B>> {
        ctx.save_for_backward(inputs.to_vec());
        let refs: Vec<&Tensor<B>> = inputs.iter().collect();
        let mut outs = self
            .compiled
            .run(&refs)
            .map_err(|e| AutogradError::InvalidGrad(format!("compiled region run failed: {e}")))?;
        if outs.len() != 1 {
            return Err(AutogradError::InvalidGrad(format!(
                "compile_region expects single-output graph, got {} outputs",
                outs.len()
            )));
        }
        Ok(outs.remove(0))
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> tensa_autograd::Result<Vec<Option<Variable<B>>>> {
        (self.backward_fn)(ctx.saved_tensors(), grad_output)
    }
}

/// Convenience one-shot wrapper compiling (or reusing from `compiler`) and running a fused
/// autograd region on `inputs` (`clade:PLAN-125` PR-6.1).
///
/// # Errors
/// Propagates compilation, execution, or autograd errors.
pub fn compile_region<B, F, G>(
    compiler: &RegionCompiler<B>,
    key: &str,
    inputs: &[&Variable<B>],
    build_ir: F,
    backward_fn: G,
) -> Result<Variable<B>>
where
    B: JitBackend,
    F: FnOnce(&mut GraphBuilder, &[NodeId]) -> NodeId,
    G: Fn(&[Tensor<B>], &Variable<B>) -> tensa_autograd::Result<Vec<Option<Variable<B>>>>
        + Send
        + Sync
        + 'static,
{
    compiler.compile_region(key, inputs, build_ir, backward_fn)
}

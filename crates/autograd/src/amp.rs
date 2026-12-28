//! Autocast Automatic Mixed Precision integration with step-scoped `AutocastEpoch` weight-cast
//! view caching (`clade:DES-545` §3.1, `clade:PLAN-125` PR-3.2).
//!
//! Reads the active thread-local [`tensa_core::amp::current_autocast`] policy without creating a
//! cyclic dependency on `tensa-graph`, casts `F32` GEMM/Conv/Attention operands to `BF16`/`F16`
//! while reusing cached weight casts within the same optimizer step (`AutocastEpoch`), and keeps
//! reductions/norms/losses numerically stable in `F32`.
#![forbid(unsafe_code)]

use std::{
    any::Any,
    cell::RefCell,
    collections::HashMap,
    sync::{Arc, Weak},
};

use tensa_core::{
    DType,
    amp::{
        AutocastEpoch, AutocastPolicy, current_autocast, current_autocast_epoch,
        register_autocast_exit_hook,
    },
};
use tensa_tensor::{PooledBuffer, PrimBackend, Tensor};

use crate::{error::Result, variable::Variable};

const MAX_WEIGHT_CAST_CACHE_ENTRIES: usize = 512;

type CastCacheKey = (usize, usize, DType, AutocastEpoch);

struct CachedCast<B: PrimBackend> {
    source: Weak<PooledBuffer<B>>,
    dims: Vec<usize>,
    casted: Tensor<B>,
}

struct WeightCastCache {
    epoch: AutocastEpoch,
    entries: HashMap<CastCacheKey, Box<dyn Any>>,
}

impl WeightCastCache {
    fn new() -> Self {
        Self {
            epoch: AutocastEpoch::default(),
            entries: HashMap::new(),
        }
    }
}

thread_local! {
    static WEIGHT_CAST_CACHE: RefCell<WeightCastCache> = RefCell::new(WeightCastCache::new());
}

/// Returns the active autocast compute [`DType`] (`Some(BF16)` or `Some(F16)`) when an
/// [`tensa_core::amp::AutocastGuard`] is active on the current thread, or `None` when disabled.
#[must_use]
pub fn autocast_compute_dtype() -> Option<DType> {
    match current_autocast() {
        AutocastPolicy::Bf16 => Some(DType::BF16),
        AutocastPolicy::Fp16 => Some(DType::F16),
        AutocastPolicy::Off | AutocastPolicy::Fp8E4M3 => None,
    }
}

/// Casts `tensor` to `target` using the thread-local step-scoped [`AutocastEpoch`] cache when
/// `tensor` is contiguous and `F32`, avoiding repeated per-step weight casts for frozen/master
/// parameters while auto-invalidating whenever `AutocastEpoch` advances or the outermost
/// [`tensa_core::amp::AutocastGuard`] exits.
///
/// Each entry holds a [`Weak`] reference to the source [`PooledBuffer`] alongside its element
/// offset and shape so recycled allocator addresses can never suffer ABA aliasing.
///
/// # Errors
/// Propagates dtype conversion errors.
pub fn cached_autocast_tensor<B: PrimBackend>(
    tensor: &Tensor<B>,
    target: DType,
) -> Result<Tensor<B>> {
    if tensor.dtype() == target || tensor.dtype() != DType::F32 {
        return Ok(tensor.clone());
    }
    if !tensor.is_contiguous() {
        return Ok(tensor.to_dtype(target)?);
    }
    register_autocast_exit_hook(clear_autocast_cache);
    let epoch = current_autocast_epoch();
    let offset = tensor.layout().offset_elems();
    let key: CastCacheKey = (
        Arc::as_ptr(tensor.storage()) as usize,
        offset,
        target,
        epoch,
    );

    let cached = WEIGHT_CAST_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.epoch != epoch {
            cache.entries.clear();
            cache.epoch = epoch;
            return None;
        }
        let hit = cache
            .entries
            .get(&key)
            .and_then(|b| b.downcast_ref::<CachedCast<B>>())
            .filter(|e| e.source.upgrade().is_some() && e.dims.as_slice() == tensor.dims())
            .map(|e| e.casted.clone());
        if hit.is_none() {
            cache.entries.remove(&key);
        }
        hit
    });
    if let Some(hit) = cached {
        return Ok(hit);
    }

    let casted = tensor.to_dtype(target)?;
    let entry = CachedCast {
        source: Arc::downgrade(tensor.storage()),
        dims: tensor.dims().to_vec(),
        casted: casted.clone(),
    };
    WEIGHT_CAST_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.epoch != epoch {
            cache.entries.clear();
            cache.epoch = epoch;
        }
        if cache.entries.len() >= MAX_WEIGHT_CAST_CACHE_ENTRIES {
            cache.entries.clear();
        }
        cache.entries.insert(key, Box::new(entry));
    });
    Ok(casted)
}

/// Casts a [`Variable`] to `target` dtype for autocast GEMM/Conv/Attention ops while preserving
/// exact autograd backward propagation back to the original master dtype (`F32`).
///
/// Only trainable leaf parameters (`v.is_leaf() && v.requires_grad()`) populate the step-scoped
/// weight-cast cache; transient activations are cast directly so they are immediately reclaimable.
///
/// # Errors
/// Propagates dtype cast errors.
pub fn autocast_var<B: PrimBackend>(v: &Variable<B>, target: DType) -> Result<Variable<B>> {
    if v.dtype() == target || v.dtype() != DType::F32 {
        return Ok(v.clone());
    }
    let casted_t = if v.is_leaf() && v.requires_grad() {
        cached_autocast_tensor(v.data(), target)?
    } else {
        v.data().to_dtype(target)?
    };
    let orig_dtype = v.dtype();
    let gnode = (crate::context::is_grad_enabled() && v.requires_grad()).then(|| {
        Arc::new(crate::variable::GradNode::new(
            "autocast_cast",
            vec![v.clone()],
            move |g| {
                let g_back = if g.dtype() == orig_dtype {
                    g.clone()
                } else {
                    g.to_dtype(orig_dtype)?
                };
                Ok(vec![Some(g_back)])
            },
        ))
    });
    Ok(Variable::from_op(casted_t, gnode))
}

/// Clears the thread-local autocast weight-cast cache (useful in tests or device teardown).
pub fn clear_autocast_cache() {
    WEIGHT_CAST_CACHE.with(|cell| {
        cell.borrow_mut().entries.clear();
    });
}

//! Dynamic reverse-mode automatic differentiation with arbitrary-order gradients
//! (`create_graph = true`), gradient hooks, and `retain_grad` (`clade:DES-497`, `clade:DES-504`).
#![forbid(unsafe_code)]

mod engine;
mod ops_linalg_loss;
mod ops_math;
mod ops_view;

use std::{
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

pub use engine::{grad, unbroadcast_var};
use tensa_core::{Backend, DType};
use tensa_tensor::{Device, Shape, Tensor};

use crate::error::Result;

static NEXT_VAR_ID: AtomicU64 = AtomicU64::new(1);

/// Unique runtime identifier for a [`Variable`] node in the dynamic autograd graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VarId(u64);

impl VarId {
    fn next() -> Self {
        Self(NEXT_VAR_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Raw numeric identifier.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Callback invoked whenever a gradient is computed for a [`Variable`], allowing gradient
/// inspection, clipping, or custom transformation in place.
pub type GradHook<B> = Arc<dyn Fn(&Tensor<B>) -> Result<Tensor<B>> + Send + Sync>;

type BackwardFn<B> = Box<dyn Fn(&Variable<B>) -> Result<Vec<Option<Variable<B>>>> + Send + Sync>;

/// Reverse-mode differentiation node stored on non-leaf [`Variable`]s.
pub struct GradNode<B: Backend> {
    op_name: &'static str,
    inputs: Vec<Variable<B>>,
    backward_fn: BackwardFn<B>,
}

impl<B: Backend> fmt::Debug for GradNode<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GradNode")
            .field("op_name", &self.op_name)
            .field("num_inputs", &self.inputs.len())
            .finish()
    }
}

impl<B: Backend> GradNode<B> {
    /// Creates a new custom [`GradNode`] linking `inputs` to a backward closure.
    #[must_use]
    pub fn new(
        op_name: &'static str,
        inputs: Vec<Variable<B>>,
        backward_fn: impl Fn(&Variable<B>) -> Result<Vec<Option<Variable<B>>>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            op_name,
            inputs,
            backward_fn: Box::new(backward_fn),
        }
    }

    /// Human-readable operation name.
    #[must_use]
    pub const fn op_name(&self) -> &'static str {
        self.op_name
    }
}

pub(crate) struct VarInner<B: Backend> {
    pub(crate) id: VarId,
    pub(crate) data: Tensor<B>,
    pub(crate) requires_grad: bool,
    is_leaf: bool,
    pub(crate) retain_grad: AtomicBool,
    pub(crate) grad: Mutex<Option<Tensor<B>>>,
    hook: Mutex<Option<GradHook<B>>>,
    pub(crate) grad_fn: Mutex<Option<Arc<GradNode<B>>>>,
    pub(crate) forward_location: Option<&'static std::panic::Location<'static>>,
}

/// Differentiable tensor node in Tensa's dynamic autograd graph.
///
/// Cloning a `Variable` is O(1) (reference-counted handle sharing the same identity, gradient slot,
/// and tape lineage).
pub struct Variable<B: Backend> {
    pub(crate) inner: Arc<VarInner<B>>,
}

impl<B: Backend> Clone for Variable<B> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<B: Backend> fmt::Debug for Variable<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Variable")
            .field("id", &self.inner.id)
            .field("shape", self.inner.data.shape())
            .field("dtype", &self.inner.data.dtype())
            .field("requires_grad", &self.inner.requires_grad)
            .field("is_leaf", &self.inner.is_leaf)
            .field(
                "grad_fn",
                &self
                    .inner
                    .grad_fn
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_ref()
                    .map(|g| g.op_name),
            )
            .finish()
    }
}

impl<B: Backend> Variable<B> {
    /// Wraps a [`Tensor`] as a leaf [`Variable`].
    #[track_caller]
    #[must_use]
    pub fn new(data: Tensor<B>, requires_grad: bool) -> Self {
        let forward_location = if crate::anomaly::is_anomaly_detection_enabled() {
            Some(std::panic::Location::caller())
        } else {
            None
        };
        Self {
            inner: Arc::new(VarInner {
                id: VarId::next(),
                data,
                requires_grad,
                is_leaf: true,
                retain_grad: AtomicBool::new(false),
                grad: Mutex::new(None),
                hook: Mutex::new(None),
                grad_fn: Mutex::new(None),
                forward_location,
            }),
        }
    }

    /// Wraps a [`Tensor`] as a constant leaf (`requires_grad = false`).
    #[track_caller]
    #[must_use]
    pub fn constant(data: Tensor<B>) -> Self {
        Self::new(data, false)
    }

    /// Wraps a [`Tensor`] as a trainable leaf parameter (`requires_grad = true`).
    #[track_caller]
    #[must_use]
    pub fn param(data: Tensor<B>) -> Self {
        Self::new(data, true)
    }

    /// Creates a non-leaf [`Variable`] attached to `grad_fn` (used by ops &
    /// [`crate::CustomFunction`]), capturing the caller's source location when `--detect-anomaly`
    /// is enabled.
    #[track_caller]
    #[must_use]
    pub fn from_op(data: Tensor<B>, grad_fn: Option<Arc<GradNode<B>>>) -> Self {
        let requires_grad = grad_fn.is_some();
        let forward_location = if crate::anomaly::is_anomaly_detection_enabled() {
            Some(std::panic::Location::caller())
        } else {
            None
        };
        Self {
            inner: Arc::new(VarInner {
                id: VarId::next(),
                data,
                requires_grad,
                is_leaf: !requires_grad,
                retain_grad: AtomicBool::new(false),
                grad: Mutex::new(None),
                hook: Mutex::new(None),
                grad_fn: Mutex::new(grad_fn),
                forward_location,
            }),
        }
    }

    /// Unique runtime variable ID.
    #[must_use]
    pub fn id(&self) -> VarId {
        self.inner.id
    }

    /// Underlying [`Tensor`] value.
    #[must_use]
    pub fn data(&self) -> &Tensor<B> {
        &self.inner.data
    }

    /// Number of live handles referencing this [`Variable`] node (used by `Parameter` to detect
    /// whether an active leaf variable is still retained by an autograd graph or external clone).
    #[must_use]
    pub fn inner_strong_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// Owning compute [`Device`].
    #[must_use]
    pub fn device(&self) -> &Device<B> {
        self.inner.data.device()
    }

    /// Shape of the underlying tensor.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        self.inner.data.shape()
    }

    /// Dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.inner.data.dims()
    }

    /// Tensor rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.inner.data.rank()
    }

    /// Total element count.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.inner.data.numel()
    }

    /// Element [`DType`].
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.inner.data.dtype()
    }

    /// Whether this variable tracks gradients.
    #[must_use]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    /// Whether this variable is a leaf node (created directly by the user).
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.inner.is_leaf
    }

    /// Name of the producing op, if non-leaf.
    #[must_use]
    pub fn grad_fn_name(&self) -> Option<&'static str> {
        self.inner
            .grad_fn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|g| g.op_name)
    }

    /// Returns a detached leaf sharing storage with `self` (`requires_grad = false`).
    #[must_use]
    pub fn detach(&self) -> Self {
        Self::constant(self.inner.data.clone())
    }

    /// Enables retaining the gradient on a non-leaf intermediate variable during
    /// [`Self::backward`].
    pub fn retain_grad(&self) {
        self.inner.retain_grad.store(true, Ordering::Relaxed);
    }

    /// Registers a gradient hook invoked on this variable's gradient during [`Self::backward`].
    pub fn register_hook(&self, hook: GradHook<B>) {
        let mut guard = self
            .inner
            .hook
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(hook);
    }

    /// Returns the accumulated gradient [`Tensor`] if populated by [`Self::backward`].
    #[must_use]
    pub fn grad(&self) -> Option<Tensor<B>> {
        self.inner
            .grad
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Clears the accumulated gradient slot on this variable.
    pub fn zero_grad(&self) {
        let mut guard = self
            .inner
            .grad
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
    }

    /// Manually sets the gradient slot (primarily for optimizer / custom backward glue).
    pub fn set_grad(&self, g: Option<Tensor<B>>) {
        let mut guard = self
            .inner
            .grad
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = g;
    }
}

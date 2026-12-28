//! Core [`Parameter`], [`StateDict`], and [`Module`] abstractions with 1:1 HuggingFace / PyTorch
//! Safetensors serialization (`clade:DES-497`, M3-PR2).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt,
    path::Path,
    sync::{Arc, Mutex},
};

use tensa_autograd::Variable;
use tensa_core::Backend;
use tensa_tensor::{Device, PrimBackend, Shape, Tensor};

use crate::error::{NnError, Result};

struct ParamInner<B: Backend> {
    data: Tensor<B>,
    requires_grad: bool,
    active_var: Option<Variable<B>>,
}

/// Mutable, reference-counted trainable parameter handle supporting ergonomic PyTorch-style
/// `forward -> backward -> optimizer.step -> zero_grad` loops without borrow conflicts.
pub struct Parameter<B: Backend> {
    inner: Arc<Mutex<ParamInner<B>>>,
}

impl<B: Backend> Clone for Parameter<B> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<B: Backend> fmt::Debug for Parameter<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("Parameter")
            .field("shape", g.data.shape())
            .field("dtype", &g.data.dtype())
            .field("requires_grad", &g.requires_grad)
            .finish()
    }
}

impl<B: Backend> Parameter<B> {
    /// Wraps `data` as a trainable parameter (`requires_grad = true`).
    #[must_use]
    pub fn new(data: Tensor<B>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ParamInner {
                data,
                requires_grad: true,
                active_var: None,
            })),
        }
    }

    /// Wraps `data` with explicit `requires_grad` flag (e.g. frozen base weights in LoRA/DoRA).
    #[must_use]
    pub fn with_requires_grad(data: Tensor<B>, requires_grad: bool) -> Self {
        Self {
            inner: Arc::new(Mutex::new(ParamInner {
                data,
                requires_grad,
                active_var: None,
            })),
        }
    }

    /// Returns a cloned snapshot of the current parameter [`Tensor`].
    #[must_use]
    pub fn data(&self) -> Tensor<B> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .data
            .clone()
    }

    /// Replaces the parameter's data tensor (called by optimizers, `Ema::copy_to`, and
    /// `load_state_dict`), invalidating any cached leaf variable so subsequent forwards always
    /// observe the updated weights immediately even before `zero_grad()`.
    pub fn set_data(&self, new_data: Tensor<B>) {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.data = new_data;
        g.active_var = None;
    }

    /// Parameter shape.
    #[must_use]
    pub fn shape(&self) -> Shape {
        self.data().shape().clone()
    }

    /// Element count.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.data().numel()
    }

    /// Whether this parameter participates in gradient computation.
    #[must_use]
    pub fn requires_grad(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .requires_grad
    }

    /// Freezes or unfreezes this parameter.
    pub fn set_requires_grad(&self, requires_grad: bool) {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .requires_grad = requires_grad;
    }

    /// Returns a [`Variable`] bound to this parameter for the current forward pass.
    ///
    /// Reuses the active leaf variable within the same accumulation window (until
    /// [`Self::zero_grad`] is called) so gradient accumulation across micro-batches sums cleanly
    /// onto the same leaf!
    #[must_use]
    pub fn var(&self) -> Variable<B> {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref v) = g.active_var
            && v.requires_grad() == g.requires_grad
        {
            return v.clone();
        }
        let v = Variable::new(g.data.clone(), g.requires_grad);
        g.active_var = Some(v.clone());
        v
    }

    /// Returns the accumulated gradient tensor from the most recent `.backward()` pass(es).
    #[must_use]
    pub fn grad(&self) -> Option<Tensor<B>> {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        g.active_var.as_ref().and_then(Variable::grad)
    }

    /// Number of backing-storage references owned exclusively by this [`Parameter`] (`1` for
    /// `data`, plus `1` if `active_var` shares the same storage and is not cloned by any retained
    /// autograd graph or external [`Variable`] handle).
    ///
    /// Optimizers use this to distinguish unaliased in-place updates from external aliases (e.g.,
    /// EMA shadows, `state_dict` snapshots, or `backward_retain_graph` tapes, `clade:DES-539` §2B).
    #[must_use]
    pub fn exclusive_storage_refs(&self) -> usize
    where
        B: PrimBackend,
    {
        let g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let exclusive_var = g
            .active_var
            .as_ref()
            .is_some_and(|v| v.inner_strong_count() == 1 && v.data().shares_storage(&g.data));
        1 + usize::from(exclusive_var)
    }

    /// Clears the accumulated gradient and detaches the active leaf variable so the next forward
    /// pass binds the updated weights.
    pub fn zero_grad(&self) {
        let mut g = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref v) = g.active_var {
            v.zero_grad();
        }
        g.active_var = None;
    }
}

/// Ordered parameter/buffer map compatible with PyTorch / HuggingFace Safetensors checkpoints.
pub type StateDict<B> = BTreeMap<String, Tensor<B>>;

/// Core neural network module trait mirroring `torch.nn.Module`.
pub trait Module<B: PrimBackend>: fmt::Debug {
    /// Collects all named trainable parameters under `prefix` (dot-separated, PyTorch-exact).
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>);

    /// Collects non-trainable persistent buffers (e.g. BatchNorm `running_mean` / `running_var`).
    fn named_buffers(&self, _prefix: &str, _out: &mut BTreeMap<String, Tensor<B>>) {}

    /// Loads matching persistent buffers from `state`.
    ///
    /// # Errors
    /// Propagates shape mismatch errors.
    fn load_buffers(&self, _prefix: &str, _state: &StateDict<B>) -> Result<()> {
        Ok(())
    }

    /// Toggles training vs evaluation mode (affects Dropout, BatchNorm).
    fn set_training(&self, _training: bool) {}

    /// Flat list of all parameters belonging to this module.
    fn parameters(&self) -> Vec<Parameter<B>> {
        let mut map = BTreeMap::new();
        self.named_parameters("", &mut map);
        map.into_values().collect()
    }

    /// Total scalar count of trainable parameters (`requires_grad == true`).
    fn num_trainable_params(&self) -> usize {
        self.parameters()
            .into_iter()
            .filter(Parameter::requires_grad)
            .map(|p| p.numel())
            .sum()
    }

    /// Clears gradients on all parameters.
    fn zero_grad(&self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }

    /// Exports a full PyTorch/HF-compatible [`StateDict`] (parameters + persistent buffers).
    fn state_dict(&self) -> StateDict<B> {
        let mut params = BTreeMap::new();
        self.named_parameters("", &mut params);
        let mut sd = BTreeMap::new();
        for (k, p) in params {
            sd.insert(k, p.data());
        }
        self.named_buffers("", &mut sd);
        sd
    }

    /// Loads weights from `state` (`strict = true` requires every parameter key to match shape).
    ///
    /// # Errors
    /// Returns [`NnError::InvalidModule`] on missing keys (when `strict`) or shape mismatches.
    fn load_state_dict(&self, state: &StateDict<B>, strict: bool) -> Result<()> {
        let mut params = BTreeMap::new();
        self.named_parameters("", &mut params);
        if strict {
            let mut bufs = BTreeMap::new();
            self.named_buffers("", &mut bufs);
            for key in state.keys() {
                if !params.contains_key(key) && !bufs.contains_key(key) {
                    return Err(NnError::InvalidModule(format!(
                        "unexpected key '{key}' in state_dict"
                    )));
                }
            }
        }
        for (name, param) in params {
            match state.get(&name) {
                Some(src) => {
                    if src.dims() != param.shape().dims() {
                        return Err(NnError::InvalidModule(format!(
                            "state_dict shape mismatch for '{name}': expected {:?}, got {:?}",
                            param.shape().dims(),
                            src.dims()
                        )));
                    }
                    param.set_data(src.deep_copy()?);
                    param.zero_grad();
                }
                None if strict => {
                    return Err(NnError::InvalidModule(format!(
                        "missing parameter '{name}' in state_dict"
                    )));
                }
                None => {}
            }
        }
        self.load_buffers("", state)
    }

    /// Saves the module's full [`StateDict`] directly to a Safetensors file.
    ///
    /// # Errors
    /// Propagates Safetensors serialization / I/O errors.
    fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let sd = self.state_dict();
        let pairs: Vec<(&str, &Tensor<B>)> = sd.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_safetensors(path, &pairs)?;
        Ok(())
    }

    /// Loads a Safetensors checkpoint file onto `device` and applies it to `self`.
    ///
    /// # Errors
    /// Propagates I/O or state-dict mismatch errors.
    fn load_safetensors(
        &self,
        device: &Device<B>,
        path: impl AsRef<Path>,
        strict: bool,
    ) -> Result<()> {
        let sd = Tensor::load_safetensors(device, path)?;
        self.load_state_dict(&sd, strict)
    }
}

/// Joins a parent prefix and child name with PyTorch dot notation (`"blocks.0.weight"`).
#[must_use]
pub fn join_prefix(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{prefix}.{name}")
    }
}

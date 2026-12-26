//! Normalization (`LayerNorm`, `RmsNorm`, `GroupNorm`, `BatchNorm`) and `Dropout` layers
//! (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::{Variable, batch_norm, group_norm, layer_norm, rms_norm};
use tensa_core::DType;
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::Result,
    init,
    module::{Module, Parameter, StateDict, join_prefix},
};

/// Layer Normalization over the trailing axis.
#[derive(Debug, Clone)]
pub struct LayerNorm<B: PrimBackend> {
    /// Scale parameter `[dim]`.
    pub weight: Parameter<B>,
    /// Shift parameter `[dim]`.
    pub bias: Parameter<B>,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> LayerNorm<B> {
    /// Creates a unit-scale, zero-bias [`LayerNorm`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: Parameter::new(init::ones(dev, [dim])?),
            bias: Parameter::new(init::zeros(dev, [dim])?),
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(layer_norm(
            x,
            Some(&self.weight.var()),
            Some(&self.bias.var()),
            self.eps,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for LayerNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }
}

/// RMS Normalization over the trailing axis.
#[derive(Debug, Clone)]
pub struct RmsNorm<B: PrimBackend> {
    /// Scale parameter `[dim]`.
    pub weight: Parameter<B>,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> RmsNorm<B> {
    /// Creates a unit-scale [`RmsNorm`].
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, dim: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: Parameter::new(init::ones(dev, [dim])?),
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(rms_norm(x, Some(&self.weight.var()), self.eps)?)
    }
}

impl<B: PrimBackend> Module<B> for RmsNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
    }
}

/// Group Normalization over `[N, C, ...]`.
#[derive(Debug, Clone)]
pub struct GroupNorm<B: PrimBackend> {
    /// Number of groups dividing `num_channels`.
    pub num_groups: usize,
    /// Per-channel scale `[C]`.
    pub weight: Parameter<B>,
    /// Per-channel bias `[C]`.
    pub bias: Parameter<B>,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> GroupNorm<B> {
    /// Creates a [`GroupNorm`] layer.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, num_groups: usize, num_channels: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            num_groups,
            weight: Parameter::new(init::ones(dev, [num_channels])?),
            bias: Parameter::new(init::zeros(dev, [num_channels])?),
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(group_norm(
            x,
            self.num_groups,
            Some(&self.weight.var()),
            Some(&self.bias.var()),
            self.eps,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for GroupNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }
}

/// N-D Batch Normalization (`[N, C, ...]`) with persistent `running_mean` & `running_var` buffers.
#[derive(Debug, Clone)]
pub struct BatchNorm<B: PrimBackend> {
    /// Scale `[C]`.
    pub weight: Parameter<B>,
    /// Bias `[C]`.
    pub bias: Parameter<B>,
    running_mean: Arc<Mutex<Tensor<B>>>,
    running_var: Arc<Mutex<Tensor<B>>>,
    training: Arc<AtomicBool>,
    /// EMA momentum (PyTorch default `0.1`).
    pub momentum: f32,
    /// Stability epsilon.
    pub eps: f32,
}

impl<B: PrimBackend> BatchNorm<B> {
    /// Creates a [`BatchNorm`] layer initialized with `running_mean = 0`, `running_var = 1`.
    ///
    /// # Errors
    /// Propagates allocation errors.
    pub fn new(dev: &Device<B>, num_features: usize, momentum: f32, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: Parameter::new(init::ones(dev, [num_features])?),
            bias: Parameter::new(init::zeros(dev, [num_features])?),
            running_mean: Arc::new(Mutex::new(Tensor::zeros(dev, [num_features], DType::F32)?)),
            running_var: Arc::new(Mutex::new(Tensor::ones(dev, [num_features], DType::F32)?)),
            training: Arc::new(AtomicBool::new(true)),
            momentum,
            eps,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let mut rm = self
            .running_mean
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut rv = self
            .running_var
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_train = self.training.load(Ordering::Relaxed);
        Ok(batch_norm(
            x,
            &mut rm,
            &mut rv,
            Some(&self.weight.var()),
            Some(&self.bias.var()),
            is_train,
            self.momentum,
            self.eps,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for BatchNorm<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        out.insert(join_prefix(prefix, "bias"), self.bias.clone());
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        let rm = self
            .running_mean
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let rv = self
            .running_var
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        out.insert(join_prefix(prefix, "running_mean"), rm);
        out.insert(join_prefix(prefix, "running_var"), rv);
    }

    fn load_buffers(&self, prefix: &str, state: &StateDict<B>) -> Result<()> {
        let expected = self.weight.shape();
        let rm_key = join_prefix(prefix, "running_mean");
        if let Some(rm) = state.get(&rm_key) {
            if rm.dims() != expected.dims() {
                return Err(crate::NnError::InvalidModule(format!(
                    "state_dict buffer shape mismatch for '{rm_key}': expected {:?}, got {:?}",
                    expected.dims(),
                    rm.dims()
                )));
            }
            *self
                .running_mean
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = rm.clone();
        }
        let rv_key = join_prefix(prefix, "running_var");
        if let Some(rv) = state.get(&rv_key) {
            if rv.dims() != expected.dims() {
                return Err(crate::NnError::InvalidModule(format!(
                    "state_dict buffer shape mismatch for '{rv_key}': expected {:?}, got {:?}",
                    expected.dims(),
                    rv.dims()
                )));
            }
            *self
                .running_var
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = rv.clone();
        }
        Ok(())
    }

    fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }
}

/// Inverted Dropout module with deterministic Philox-4x32-10 PRNG checkpointing.
#[derive(Debug, Clone)]
pub struct Dropout {
    /// Drop probability in `[0, 1)`.
    pub prob: f32,
    training: Arc<AtomicBool>,
}

impl Dropout {
    /// Creates a [`Dropout`] layer (initially in training mode).
    #[must_use]
    pub fn new(prob: f32) -> Self {
        Self {
            prob,
            training: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates RNG/execution errors.
    pub fn forward<B: PrimBackend>(&self, x: &Variable<B>) -> Result<Variable<B>> {
        Ok(x.dropout(self.prob, self.training.load(Ordering::Relaxed))?)
    }

    /// Toggles training vs eval mode.
    pub fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }
}

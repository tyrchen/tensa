//! Native trainable [`ImportedModule`] executing PyTorch `torch.export` ATen Core IR graphs
//! directly through `tensa-autograd`, `tensa-tensor`, and `tensa-nn` (`clade:DES-497`, M5-PR1,
//! `clade:PLAN-125` PR-7.2).
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use tensa_autograd::Variable;
use tensa_nn::{Module, Parameter, join_prefix};
use tensa_tensor::{Device, PrimBackend, Tensor};

use crate::{
    error::{ImportError, Result},
    ops_eval::eval_aten_node,
    schema::ExportedProgram,
};

/// Output tuple returned by [`ImportedModule::forward_with_trace`]:
/// `(declared_outputs, per_node_trace_map)`.
pub type ForwardTrace<B> = (Vec<Variable<B>>, BTreeMap<String, Variable<B>>);

/// Native Rust trainable module loaded from a PyTorch `torch.export` ATen Core IR JSON graph and
/// Safetensors weights.
///
/// Implements [`tensa_nn::Module`] so all imported trainable parameters plug directly into
/// `tensa_optim` optimizers (`AdamW`, `Muon`, `Sgd`, `Ema`, `Lbfgs`), gradient clipping, and
/// Safetensors checkpoint export. Stateful buffers (such as `batch_norm` `running_mean` and
/// `running_var`) are stored behind [`RwLock`] handles so in-place EMA updates persist across
/// training steps, eval mode, and `save_weights()`.
#[derive(Debug)]
pub struct ImportedModule<B: PrimBackend> {
    program: ExportedProgram,
    params: BTreeMap<String, Parameter<B>>,
    buffers: BTreeMap<String, Arc<RwLock<Tensor<B>>>>,
    training: Arc<AtomicBool>,
}

impl<B: PrimBackend> Clone for ImportedModule<B> {
    fn clone(&self) -> Self {
        Self {
            program: self.program.clone(),
            params: self.params.clone(),
            buffers: self.buffers.clone(),
            training: Arc::clone(&self.training),
        }
    }
}

impl<B: PrimBackend> ImportedModule<B> {
    /// Builds an [`ImportedModule`] from a validated [`ExportedProgram`] and an in-memory weight
    /// map (keyed by each parameter/buffer's Safetensors key).
    ///
    /// # Errors
    /// Returns [`ImportError::MissingTensor`] if any declared parameter or buffer is absent.
    pub fn from_program_and_weights(
        program: ExportedProgram,
        weights: &BTreeMap<String, Tensor<B>>,
    ) -> Result<Self> {
        program.validate()?;
        let mut params = BTreeMap::new();
        for p in &program.params {
            let t = weights
                .get(p.key())
                .ok_or_else(|| ImportError::MissingTensor(p.key().to_owned()))?;
            if t.dims() != p.shape.as_slice() {
                return Err(ImportError::InvalidSchema(format!(
                    "parameter '{}' shape {:?} != declared {:?}",
                    p.name,
                    t.dims(),
                    p.shape
                )));
            }
            params.insert(
                p.name.clone(),
                Parameter::with_requires_grad(t.clone(), p.requires_grad),
            );
        }
        let mut buffers = BTreeMap::new();
        for b in &program.buffers {
            let t = weights
                .get(b.key())
                .ok_or_else(|| ImportError::MissingTensor(b.key().to_owned()))?;
            if t.dims() != b.shape.as_slice() {
                return Err(ImportError::InvalidSchema(format!(
                    "buffer '{}' shape {:?} != declared {:?}",
                    b.name,
                    t.dims(),
                    b.shape
                )));
            }
            buffers.insert(b.name.clone(), Arc::new(RwLock::new(t.clone())));
        }
        Ok(Self {
            program,
            params,
            buffers,
            training: Arc::new(AtomicBool::new(true)),
        })
    }

    /// Loads an [`ImportedModule`] directly from a `.tensa_ir.json` graph file and a
    /// `.safetensors` weights file onto `dev`.
    ///
    /// # Errors
    /// Propagates file I/O, JSON validation, Safetensors decoding, or shape errors.
    pub fn load_from_files(
        dev: &Device<B>,
        ir_json_path: &Path,
        safetensors_path: &Path,
    ) -> Result<Self> {
        let program = ExportedProgram::from_json_file(ir_json_path)?;
        let loaded = Tensor::load_safetensors(dev, safetensors_path)?;
        Self::from_program_and_weights(program, &loaded)
    }

    /// Initializes all declared parameters randomly (`N(0, 0.05^2)`) and buffers to zeros (or ones
    /// for `running_var`) when running synthetic benchmarks or architecture prototyping without a
    /// pre-existing checkpoint.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn from_program_random_init(dev: &Device<B>, program: ExportedProgram) -> Result<Self> {
        program.validate()?;
        let mut weights = BTreeMap::new();
        for p in &program.params {
            let t = if p.shape.len() == 1 && (p.name.contains("weight") || p.name.contains("gamma"))
            {
                Tensor::ones(dev, p.shape.clone(), tensa_core::DType::F32)?
            } else if p.shape.len() == 1 && (p.name.contains("bias") || p.name.contains("beta")) {
                Tensor::zeros(dev, p.shape.clone(), tensa_core::DType::F32)?
            } else {
                Tensor::randn_scaled(dev, p.shape.clone(), 0.0, 0.05)?
            };
            weights.insert(p.key().to_owned(), t);
        }
        for b in &program.buffers {
            let t = if b.name.contains("running_var") {
                Tensor::ones(dev, b.shape.clone(), tensa_core::DType::F32)?
            } else {
                Tensor::zeros(dev, b.shape.clone(), tensa_core::DType::F32)?
            };
            weights.insert(b.key().to_owned(), t);
        }
        Self::from_program_and_weights(program, &weights)
    }

    /// Returns the underlying [`ExportedProgram`] IR.
    #[must_use]
    pub const fn program(&self) -> &ExportedProgram {
        &self.program
    }

    /// Returns the map of named parameters on this module.
    #[must_use]
    pub const fn params_map(&self) -> &BTreeMap<String, Parameter<B>> {
        &self.params
    }

    /// Returns a snapshot map of named buffers on this module (reflecting any in-place
    /// `batch_norm` running statistics updates).
    #[must_use]
    pub fn buffers_map(&self) -> BTreeMap<String, Tensor<B>> {
        self.buffers
            .iter()
            .map(|(k, lock)| {
                let guard = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                (k.clone(), guard.clone())
            })
            .collect()
    }

    /// Toggles training vs eval mode (governs `aten.dropout` and `aten.batch_norm`).
    pub fn set_training(&self, training: bool) {
        self.training.store(training, Ordering::Relaxed);
    }

    /// Saves all live parameters and buffers back to a standard `.safetensors` checkpoint using
    /// their original PyTorch Safetensors keys.
    ///
    /// # Errors
    /// Propagates Safetensors export errors.
    pub fn save_weights(&self, path: &Path) -> Result<()> {
        let mut map: BTreeMap<String, Tensor<B>> = BTreeMap::new();
        for p in &self.program.params {
            if let Some(param) = self.params.get(&p.name) {
                map.insert(p.key().to_owned(), param.data());
            }
        }
        for b in &self.program.buffers {
            if let Some(lock) = self.buffers.get(&b.name) {
                let guard = lock
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                map.insert(b.key().to_owned(), guard.clone());
            }
        }
        let pairs: Vec<(&str, &Tensor<B>)> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_safetensors(path, &pairs)?;
        Ok(())
    }

    /// Executes the imported ATen Core IR graph forward with full autograd tape recording,
    /// returning the declared output [`Variable`]s in order.
    ///
    /// # Errors
    /// Propagates missing-input, shape, or autograd execution errors.
    pub fn forward(
        &self,
        inputs: &BTreeMap<String, Variable<B>>,
        int_inputs: &BTreeMap<String, Tensor<B>>,
    ) -> Result<Vec<Variable<B>>> {
        let (outs, _) = self.forward_with_trace(inputs, int_inputs)?;
        Ok(outs)
    }

    /// Executes the imported ATen Core IR graph forward and returns both the declared outputs
    /// and a per-node trace map (`node.name -> Variable`) for layer-by-layer verification
    /// (`clade:PLAN-125` PR-7.2).
    ///
    /// # Errors
    /// Propagates missing-input, shape, or autograd execution errors.
    pub fn forward_with_trace(
        &self,
        inputs: &BTreeMap<String, Variable<B>>,
        int_inputs: &BTreeMap<String, Tensor<B>>,
    ) -> Result<ForwardTrace<B>> {
        let mut env: HashMap<String, Variable<B>> = HashMap::new();
        for inp in &self.program.inputs {
            if inp.dtype == "i32" || inp.dtype == "i64" || inp.dtype == "int64" {
                if !int_inputs.contains_key(&inp.name) && !inputs.contains_key(&inp.name) {
                    return Err(ImportError::MissingTensor(inp.name.clone()));
                }
                if let Some(v) = inputs.get(&inp.name) {
                    env.insert(inp.name.clone(), v.clone());
                }
            } else {
                let v = inputs
                    .get(&inp.name)
                    .ok_or_else(|| ImportError::MissingTensor(inp.name.clone()))?;
                env.insert(inp.name.clone(), v.clone());
            }
        }
        for (name, p) in &self.params {
            env.insert(name.clone(), p.var());
        }
        for (name, lock) in &self.buffers {
            let guard = lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            env.insert(name.clone(), Variable::constant(guard.clone()));
        }

        let is_train = self.training.load(Ordering::Relaxed);
        let mut trace = BTreeMap::new();
        for node in &self.program.nodes {
            let out = eval_aten_node(node, &env, int_inputs, &self.buffers, is_train)?;
            trace.insert(node.name.clone(), out.clone());
            env.insert(node.name.clone(), out);
        }

        let mut outs = Vec::with_capacity(self.program.outputs.len());
        for out_name in &self.program.outputs {
            let v = env
                .get(out_name)
                .ok_or_else(|| ImportError::MissingTensor(out_name.clone()))?;
            outs.push(v.clone());
        }
        Ok((outs, trace))
    }

    /// Convenience helper when the imported graph has a single float input and single output.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn forward_single(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let inp = self
            .program
            .inputs
            .first()
            .ok_or_else(|| ImportError::InvalidSchema("program has no inputs".to_owned()))?;
        let mut inputs = BTreeMap::new();
        inputs.insert(inp.name.clone(), x.clone());
        let outs = self.forward(&inputs, &BTreeMap::new())?;
        outs.into_iter()
            .next()
            .ok_or_else(|| ImportError::InvalidSchema("program has no outputs".to_owned()))
    }
}

impl<B: PrimBackend> Module<B> for ImportedModule<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        for (k, p) in &self.params {
            out.insert(join_prefix(prefix, k), p.clone());
        }
    }

    fn named_buffers(&self, prefix: &str, out: &mut BTreeMap<String, Tensor<B>>) {
        for (k, lock) in &self.buffers {
            let guard = lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out.insert(join_prefix(prefix, k), guard.clone());
        }
    }
}

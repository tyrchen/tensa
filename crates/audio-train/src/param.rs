//! GPU parameter, gradient, and AdamW state containers (`clade:DES-481`).
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{collections::BTreeMap, path::Path};

use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use tensa_core::{Backend, CommandList, DeviceBuffer, KernelEncoder, Placement};
use tensa_ops::{AdamWStepParams, AudioAdamWParams, SharedAudioOps, SharedTrainOps};

use crate::error::{AudioTrainError, Result};

/// A trainable FP32 GPU parameter with co-located gradient and AdamW first/second moments.
pub struct GpuParam<B: Backend> {
    /// Canonical parameter name (matches PyTorch `state_dict` keys).
    pub name: String,
    /// Logical tensor shape.
    pub shape: Vec<usize>,
    /// Number of FP32 elements.
    pub len: usize,
    /// FP32 weight buffer on GPU.
    pub w: B::Buffer,
    /// FP32 gradient buffer on GPU.
    pub g: B::Buffer,
    /// AdamW first moment `m` on GPU.
    pub m: B::Buffer,
    /// AdamW second moment `v` on GPU.
    pub v: B::Buffer,
    /// Whether weight decay applies (false for biases, norms, gammas).
    pub weight_decay: bool,
}

impl<B: Backend> std::fmt::Debug for GpuParam<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuParam")
            .field("name", &self.name)
            .field("shape", &self.shape)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GpuParam<B> {
    /// Allocates a trainable GPU parameter initialized from `init` with zeroed grad/moments.
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on shape mismatch or GPU allocation failure.
    pub fn new(
        dev: &B,
        name: impl Into<String>,
        shape: Vec<usize>,
        init: &[f32],
        weight_decay: bool,
    ) -> Result<Self> {
        let len: usize = shape.iter().product();
        if init.len() != len {
            return Err(AudioTrainError::InvalidArg(format!(
                "param init len {} != shape product {}",
                init.len(),
                len
            )));
        }
        let zeros = vec![0.0f32; len.max(1)];
        let bytes = len.max(1) * std::mem::size_of::<f32>();
        Ok(Self {
            name: name.into(),
            shape,
            len,
            w: dev.buffer_from_slice(init)?,
            g: dev.buffer_from_slice(&zeros)?,
            m: dev.alloc_zeroed_buffer(bytes, Placement::Device)?,
            v: dev.alloc_zeroed_buffer(bytes, Placement::Device)?,
            weight_decay,
        })
    }

    /// Overwrites GPU weights from host `data`.
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on length mismatch or upload failure.
    pub fn load_host(&mut self, dev: &B, data: &[f32]) -> Result<()> {
        if data.len() != self.len {
            return Err(AudioTrainError::InvalidArg(format!(
                "param {} expected {} floats, got {}",
                self.name,
                self.len,
                data.len()
            )));
        }
        self.w = dev.buffer_from_slice(data)?;
        Ok(())
    }

    /// Zeroes the GPU gradient buffer.
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on upload failure.
    pub fn zero_grad(&mut self, dev: &B) -> Result<()> {
        self.g = dev.buffer_from_slice(&vec![0.0f32; self.len.max(1)])?;
        Ok(())
    }

    /// Reads weights back to host.
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on GPU readback failure.
    pub fn read_w(&self) -> Result<Vec<f32>> {
        let mut v: Vec<f32> = self.w.to_vec()?;
        v.truncate(self.len);
        Ok(v)
    }

    /// Reads gradients back to host.
    ///
    /// # Errors
    /// Returns [`AudioTrainError`] on GPU readback failure.
    pub fn read_g(&self) -> Result<Vec<f32>> {
        let mut v: Vec<f32> = self.g.to_vec()?;
        v.truncate(self.len);
        Ok(v)
    }
}

/// Pre-allocated GPU scratch buffers for zero-allocation [`AdamWWorkspace::step`].
pub struct AdamWWorkspace<B: Backend> {
    partial_bufs: Vec<B::Buffer>,
    dummy_bf16: B::Buffer,
}

impl<B: Backend> std::fmt::Debug for AdamWWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdamWWorkspace")
            .field("num_params", &self.partial_bufs.len())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> AdamWWorkspace<B> {
    /// Pre-allocates grad-norm partial reduction buffers once for a fixed parameter set.
    ///
    /// # Errors
    /// Propagates GPU buffer allocation errors.
    pub fn new(dev: &B, params: &[&GpuParam<B>]) -> Result<Self> {
        let partial_bufs: Vec<B::Buffer> = params
            .iter()
            .map(|p| {
                let n_blk = p.len.div_ceil(256).max(1);
                dev.buffer_from_slice(&vec![0.0f32; n_blk])
            })
            .collect::<tensa_core::Result<_>>()?;
        let dummy_bf16 = dev.buffer_from_slice(&[0u16; 4])?;
        Ok(Self {
            partial_bufs,
            dummy_bf16,
        })
    }

    /// Runs fused GPU grad-norm clip + AdamW step with zero per-step GPU buffer allocations.
    ///
    /// # Errors
    /// Propagates GPU dispatch or synchronization errors.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        dev: &B,
        train_ops: &SharedTrainOps<B>,
        params: &mut [&mut GpuParam<B>],
        step: u64,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
    ) -> Result<f32> {
        {
            let mut enc = dev.begin_batch()?;
            for (p, pb) in params.iter().zip(self.partial_bufs.iter()) {
                let n_blk = p.len.div_ceil(256).max(1);
                train_ops.grad_norm_sq_f32(&mut enc, p.g.view(), pb.view(), p.len, n_blk)?;
            }
            enc.commit_and_wait()?;
        }
        let mut norm_sq = 0.0f64;
        for pb in &self.partial_bufs {
            let vals: Vec<f32> = pb.to_vec()?;
            norm_sq += vals.iter().map(|&x| f64::from(x)).sum::<f64>();
        }
        let grad_norm = norm_sq.sqrt() as f32;
        if !grad_norm.is_finite() {
            return Ok(grad_norm);
        }
        let grad_scale = if max_grad_norm > 0.0 && grad_norm > max_grad_norm {
            max_grad_norm / (grad_norm + 1e-6)
        } else {
            1.0
        };
        let t = step.max(1) as f32;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);
        {
            let mut enc = dev.begin_batch()?;
            for p in params.iter() {
                let ap = AdamWStepParams {
                    count: p.len as u32,
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay: if p.weight_decay { wd } else { 0.0 },
                    grad_scale,
                    bc1,
                    bc2,
                    zero_grad: 1,
                    sync_bf16: 0,
                    _pad: 0,
                };
                train_ops.adamw_step_f32(
                    &mut enc,
                    p.w.view(),
                    p.g.view(),
                    p.m.view(),
                    p.v.view(),
                    self.dummy_bf16.view(),
                    &ap,
                )?;
            }
            enc.commit_and_wait()?;
        }
        Ok(grad_norm)
    }
}

/// Device-side zero-sync AdamW + global grad-norm clip workspace (`clade:DES-481`).
///
/// Executes per-parameter norm reduction, global clip scale computation, and fused AdamW +
/// `zero_grad` inside the caller's existing command buffer with **zero host readbacks and zero
/// mid-step synchronization stalls**.
pub struct DeviceAdamWWorkspace<B: Backend> {
    param_norms: B::Buffer,
    scale_buf: B::Buffer,
    num_params: usize,
}

impl<B: Backend> std::fmt::Debug for DeviceAdamWWorkspace<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceAdamWWorkspace")
            .field("num_params", &self.num_params)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> DeviceAdamWWorkspace<B> {
    /// Pre-allocates tiny device-side norm & scale buffers for `num_params` parameters.
    ///
    /// # Errors
    /// Propagates GPU buffer allocation errors.
    pub fn new(dev: &B, num_params: usize) -> Result<Self> {
        let param_norms = dev.alloc_buffer(
            num_params.max(1) * std::mem::size_of::<f32>(),
            Placement::Device,
        )?;
        let scale_buf = dev.buffer_from_slice(&[1.0f32, 0.0f32])?;
        Ok(Self {
            param_norms,
            scale_buf,
            num_params,
        })
    }

    /// Encodes global grad-norm clipping + AdamW update + `zero_grad = 1` directly into `enc`
    /// without any CPU synchronization.
    ///
    /// # Errors
    /// Propagates GPU dispatch errors or parameter count mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_step<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        audio: &SharedAudioOps<B>,
        params: &[&GpuParam<B>],
        step: u64,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        max_grad_norm: f32,
    ) -> Result<()> {
        if params.len() > self.num_params {
            return Err(AudioTrainError::InvalidArg(format!(
                "DeviceAdamWWorkspace capacity {} < {} params",
                self.num_params,
                params.len()
            )));
        }
        for (slot, p) in params.iter().enumerate() {
            audio.param_norm_sq(enc, p.g.view(), self.param_norms.view(), p.len, slot)?;
        }
        audio.grad_scale_compute(
            enc,
            self.param_norms.view(),
            self.scale_buf.view(),
            params.len(),
            max_grad_norm,
        )?;
        let t = step.max(1) as f32;
        let bc1 = 1.0 - beta1.powf(t);
        let bc2 = 1.0 - beta2.powf(t);
        for p in params {
            let ap = AudioAdamWParams {
                count: p.len as u32,
                lr,
                beta1,
                beta2,
                eps,
                weight_decay: if p.weight_decay { wd } else { 0.0 },
                bc1,
                bc2,
            };
            audio.adamw_devscale(
                enc,
                p.w.view(),
                p.g.view(),
                p.m.view(),
                p.v.view(),
                self.scale_buf.view(),
                ap,
            )?;
        }
        Ok(())
    }

    /// Reads the last computed global gradient L2 norm after the command buffer completes.
    ///
    /// # Errors
    /// Propagates GPU readback errors.
    pub fn read_last_grad_norm(&self) -> Result<f32> {
        Ok(self.scale_buf.to_vec::<f32>()?[1])
    }
}

/// Runs a single fused GPU AdamW + global grad-norm clip step over `params`.
///
/// # Errors
/// Returns [`AudioTrainError`] on GPU dispatch or synchronization failure.
#[allow(clippy::too_many_arguments)]
pub fn adamw_clip_step<B: Backend>(
    dev: &B,
    train_ops: &SharedTrainOps<B>,
    params: &mut [&mut GpuParam<B>],
    step: u64,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    max_grad_norm: f32,
) -> Result<f32> {
    let refs: Vec<&GpuParam<B>> = params.iter().map(|p| &**p).collect();
    let ws = AdamWWorkspace::new(dev, &refs)?;
    ws.step(
        dev,
        train_ops,
        params,
        step,
        lr,
        beta1,
        beta2,
        eps,
        wd,
        max_grad_norm,
    )
}

/// Saves a named list of [`GpuParam`] weights into a `.safetensors` file.
///
/// # Errors
/// Returns [`AudioTrainError`] on GPU readback, serialization, or I/O error.
pub fn save_params_safetensors<B: Backend>(path: &Path, params: &[&GpuParam<B>]) -> Result<()> {
    let mut raw_bytes: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(params.len());
    for p in params {
        let data = p.read_w()?;
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        raw_bytes.push((p.name.clone(), p.shape.clone(), bytes));
    }
    let mut map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    for (name, shape, bytes) in &raw_bytes {
        let tv = TensorView::new(Dtype::F32, shape.clone(), bytes)
            .map_err(|e| AudioTrainError::SafeTensors(e.to_string()))?;
        map.insert(name.clone(), tv);
    }
    let serialized = safetensors::serialize(&map, None)
        .map_err(|e| AudioTrainError::SafeTensors(e.to_string()))?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serialized)?;
    Ok(())
}

/// Loads an FP32 tensor by `key` from a parsed [`SafeTensors`] archive.
///
/// # Errors
/// Returns [`AudioTrainError`] if the tensor is missing or not FP32.
pub fn read_f32_tensor(st: &SafeTensors<'_>, key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(key)
        .map_err(|e| AudioTrainError::SafeTensors(format!("missing tensor '{key}': {e}")))?;
    if view.dtype() != Dtype::F32 {
        return Err(AudioTrainError::SafeTensors(format!(
            "tensor '{key}' expected F32, got {:?}",
            view.dtype()
        )));
    }
    let shape = view.shape().to_vec();
    let data = view.data();
    let mut out = Vec::with_capacity(data.len() / 4);
    for chunk in data.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok((shape, out))
}

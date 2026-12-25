//! 1:1 Safetensors serialization and device loading (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::Path,
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::DType;

use super::{Device, Tensor};
use crate::{
    error::{Result, TensorError},
    layout::Shape,
    prim_ops::PrimBackend,
};

impl<B: PrimBackend> Tensor<B> {
    // ---- Safetensors I/O ----

    /// Serializes a named map of tensors to a Safetensors file (`F32`, `BF16`, `F16`, `I32`).
    ///
    /// # Errors
    /// Propagates serialization, dtype, or filesystem I/O errors.
    #[allow(clippy::disallowed_types)] // Synchronous checkpoint I/O API outside async runtime.
    pub fn save_safetensors(path: impl AsRef<Path>, tensors: &[(&str, &Self)]) -> Result<()> {
        let mut raw_bufs: Vec<(&str, StDtype, Vec<usize>, Vec<u8>)> =
            Vec::with_capacity(tensors.len());
        for &(name, t) in tensors {
            let dims = t.dims().to_vec();
            let (st_dtype, bytes) = match t.dtype {
                DType::F32 => {
                    let v = t.to_vec_f32()?;
                    let mut b = Vec::with_capacity(v.len() * 4);
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    (StDtype::F32, b)
                }
                DType::BF16 => {
                    let v = t.to_vec_bf16()?;
                    let mut b = Vec::with_capacity(v.len() * 2);
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    (StDtype::BF16, b)
                }
                DType::F16 => {
                    let c = t.contiguous()?;
                    t.device.flush()?;
                    let mut raw_bytes = vec![0_u8; c.numel() * 2];
                    t.device
                        .backend
                        .read_device_bytes_at(c.storage.buffer(), 0, &mut raw_bytes)?;
                    let mut b = Vec::with_capacity(c.numel() * 2);
                    for &chunk in raw_bytes.as_chunks::<2>().0 {
                        b.extend_from_slice(&f16::from_ne_bytes(chunk).to_le_bytes());
                    }
                    (StDtype::F16, b)
                }
                DType::I32 => {
                    let v = t.to_vec_i32()?;
                    let mut b = Vec::with_capacity(v.len() * 4);
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    (StDtype::I32, b)
                }
                other => {
                    return Err(TensorError::DType {
                        expected: "F32, BF16, F16, or I32 for safetensors export",
                        got: other,
                    });
                }
            };
            raw_bufs.push((name, st_dtype, dims, bytes));
        }
        let mut views = Vec::with_capacity(raw_bufs.len());
        for (name, st_dtype, dims, bytes) in &raw_bufs {
            let tv = TensorView::new(*st_dtype, dims.clone(), bytes)
                .map_err(|e| TensorError::InvalidArg(format!("safetensors view error: {e}")))?;
            views.push((*name, tv));
        }
        let encoded = safetensors::serialize(views, None)
            .map_err(|e| TensorError::InvalidArg(format!("safetensors serialize error: {e}")))?;
        let mut file = File::create(path.as_ref()).map_err(|e| {
            TensorError::InvalidArg(format!("failed to create safetensors file: {e}"))
        })?;
        file.write_all(&encoded).map_err(|e| {
            TensorError::InvalidArg(format!("failed to write safetensors file: {e}"))
        })?;
        Ok(())
    }

    /// Loads all tensors from a Safetensors file onto `device`.
    ///
    /// # Errors
    /// Propagates file I/O, parsing, or unsupported dtype errors.
    #[allow(clippy::disallowed_types)] // Synchronous checkpoint I/O API outside async runtime.
    pub fn load_safetensors(
        device: &Device<B>,
        path: impl AsRef<Path>,
    ) -> Result<BTreeMap<String, Self>> {
        let mut file = File::open(path.as_ref()).map_err(|e| {
            TensorError::InvalidArg(format!("failed to open safetensors file: {e}"))
        })?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(|e| {
            TensorError::InvalidArg(format!("failed to read safetensors file: {e}"))
        })?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| TensorError::InvalidArg(format!("safetensors deserialize error: {e}")))?;
        let mut map = BTreeMap::new();
        for (name, view) in st.tensors() {
            let shape = Shape::new(view.shape().to_vec());
            let data = view.data();
            let tensor = match view.dtype() {
                StDtype::F32 => {
                    let vals: Vec<f32> = data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect();
                    Self::from_slice_f32(device, &vals, shape)?
                }
                StDtype::BF16 => {
                    let vals: Vec<bf16> = data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| bf16::from_le_bytes(b))
                        .collect();
                    Self::from_slice_bf16(device, &vals, shape)?
                }
                StDtype::F16 => {
                    let vals: Vec<f16> = data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16::from_le_bytes(b))
                        .collect();
                    Self::from_slice_f16(device, &vals, shape)?
                }
                StDtype::I32 => {
                    let vals: Vec<i32> = data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| i32::from_le_bytes(b))
                        .collect();
                    Self::from_slice_i32(device, &vals, shape)?
                }
                other => {
                    return Err(TensorError::InvalidArg(format!(
                        "unsupported safetensors dtype {other:?} for tensor '{name}'"
                    )));
                }
            };
            map.insert(name, tensor);
        }
        Ok(map)
    }
}

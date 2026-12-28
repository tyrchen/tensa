//! 1:1 Safetensors serialization and device loading (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::Path,
    sync::Arc,
};

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::DType;

use super::{Device, Tensor};
use crate::{
    error::{Result, TensorError},
    layout::{Layout, Shape},
    prim_ops::PrimBackend,
};

impl<B: PrimBackend> Tensor<B> {
    // ---- Safetensors I/O ----

    /// Serializes a named map of tensors to a Safetensors file (`F32`, `BF16`, `F16`, `I32`,
    /// `I64`, `U32`, `I8`, `U8`).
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
                DType::I64 => {
                    let c = t.contiguous()?;
                    t.device.flush()?;
                    let mut raw_bytes = vec![0_u8; c.numel() * 8];
                    t.device
                        .backend
                        .read_device_bytes_at(c.storage.buffer(), 0, &mut raw_bytes)?;
                    let mut b = Vec::with_capacity(c.numel() * 8);
                    for &chunk in raw_bytes.as_chunks::<8>().0 {
                        b.extend_from_slice(&i64::from_ne_bytes(chunk).to_le_bytes());
                    }
                    (StDtype::I64, b)
                }
                DType::U32 => {
                    let c = t.contiguous()?;
                    t.device.flush()?;
                    let mut raw_bytes = vec![0_u8; c.numel() * 4];
                    t.device
                        .backend
                        .read_device_bytes_at(c.storage.buffer(), 0, &mut raw_bytes)?;
                    let mut b = Vec::with_capacity(c.numel() * 4);
                    for &chunk in raw_bytes.as_chunks::<4>().0 {
                        b.extend_from_slice(&u32::from_ne_bytes(chunk).to_le_bytes());
                    }
                    (StDtype::U32, b)
                }
                DType::I8 => {
                    let c = t.contiguous()?;
                    t.device.flush()?;
                    let mut b = vec![0_u8; c.numel()];
                    t.device
                        .backend
                        .read_device_bytes_at(c.storage.buffer(), 0, &mut b)?;
                    (StDtype::I8, b)
                }
                DType::U8 => {
                    let c = t.contiguous()?;
                    t.device.flush()?;
                    let mut b = vec![0_u8; c.numel()];
                    t.device
                        .backend
                        .read_device_bytes_at(c.storage.buffer(), 0, &mut b)?;
                    (StDtype::U8, b)
                }
                other => {
                    return Err(TensorError::DType {
                        expected: "F32, BF16, F16, I32, I64, U32, I8, or U8 for safetensors export",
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
                StDtype::I64 => {
                    let mut ne_bytes = Vec::with_capacity(data.len());
                    for &b in data.as_chunks::<8>().0 {
                        ne_bytes.extend_from_slice(&i64::from_le_bytes(b).to_ne_bytes());
                    }
                    let mut pb = device
                        .allocator()
                        .alloc_zeroed(ne_bytes.len(), device.placement())?;
                    if !ne_bytes.is_empty() {
                        device
                            .backend()
                            .write_device_bytes_at(pb.buffer_mut(), 0, &ne_bytes)?;
                    }
                    Self::from_storage(
                        device.clone(),
                        Arc::new(pb),
                        Layout::contiguous(shape),
                        DType::I64,
                    )?
                }
                StDtype::U32 => {
                    let mut ne_bytes = Vec::with_capacity(data.len());
                    for &b in data.as_chunks::<4>().0 {
                        ne_bytes.extend_from_slice(&u32::from_le_bytes(b).to_ne_bytes());
                    }
                    let mut pb = device
                        .allocator()
                        .alloc_zeroed(ne_bytes.len(), device.placement())?;
                    if !ne_bytes.is_empty() {
                        device
                            .backend()
                            .write_device_bytes_at(pb.buffer_mut(), 0, &ne_bytes)?;
                    }
                    Self::from_storage(
                        device.clone(),
                        Arc::new(pb),
                        Layout::contiguous(shape),
                        DType::U32,
                    )?
                }
                StDtype::I8 => {
                    let mut pb = device
                        .allocator()
                        .alloc_zeroed(data.len(), device.placement())?;
                    if !data.is_empty() {
                        device
                            .backend()
                            .write_device_bytes_at(pb.buffer_mut(), 0, data)?;
                    }
                    Self::from_storage(
                        device.clone(),
                        Arc::new(pb),
                        Layout::contiguous(shape),
                        DType::I8,
                    )?
                }
                StDtype::U8 => {
                    let mut pb = device
                        .allocator()
                        .alloc_zeroed(data.len(), device.placement())?;
                    if !data.is_empty() {
                        device
                            .backend()
                            .write_device_bytes_at(pb.buffer_mut(), 0, data)?;
                    }
                    Self::from_storage(
                        device.clone(),
                        Arc::new(pb),
                        Layout::contiguous(shape),
                        DType::U8,
                    )?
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

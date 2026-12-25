//! Safe, zero-pickle safetensors weight loader, Rank-32 LoRA merger, and Spectral-Norm folding
//! for `tensa-fontdiffuser` (`clade:DES-491`).

use std::{collections::HashMap, fs, path::Path};

use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use tensa_core::{Backend, DeviceBuffer, KernelEncoder};
use tensa_ops::{Conv2dSpec, SharedVisionOps, VisionActivation};

use crate::error::{FontDiffuserError, Result};

/// Owned FP32 tensor in CPU memory prior to GPU upload.
#[derive(Debug, Clone)]
pub struct CpuTensor {
    /// Tensor shape.
    pub shape: Vec<usize>,
    /// Row-major FP32 elements.
    pub data: Vec<f32>,
}

/// In-memory map of model weights loaded from `fontdiffuser_base_fp32.safetensors`, supporting
/// zero-overhead in-place LoRA merging (`W_eff = W + (B @ A) * (scale * lora_scale)`).
#[derive(Debug, Clone)]
pub struct WeightStore {
    tensors: HashMap<String, CpuTensor>,
}

impl WeightStore {
    /// Loads a safetensors checkpoint file into FP32 CPU tensors.
    ///
    /// # Errors
    ///
    /// Returns [`FontDiffuserError::Io`] or [`FontDiffuserError::Safetensors`] on failure.
    #[allow(clippy::disallowed_methods)] // Synchronous model loader; async callers use `spawn_blocking`.
    pub fn from_safetensors_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|source| FontDiffuserError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_safetensors_bytes(&bytes)
    }

    /// Parses safetensors bytes into FP32 CPU tensors.
    ///
    /// # Errors
    ///
    /// Returns [`FontDiffuserError::Safetensors`] or [`FontDiffuserError::InvalidTensor`] on
    /// unsupported dtype.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::deserialize(bytes)?;
        let mut tensors = HashMap::with_capacity(st.len());
        for (name, view) in st.tensors() {
            let shape = view.shape().to_vec();
            let raw = view.data();
            let data = decode_tensor_to_f32(&name, view.dtype(), raw)?;
            tensors.insert(name, CpuTensor { shape, data });
        }
        Ok(Self { tensors })
    }

    /// Returns `true` if `key` is present in this store.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    /// Merges a Stage 9 Rank-32 LoRA `.safetensors` file in-place into matching `unet.*` and
    /// `style.*` weights (`delta = (B @ A) * (scale * lora_scale)`).
    ///
    /// # Errors
    ///
    /// Returns an error if the LoRA file cannot be read or tensor dimensions mismatch.
    pub fn merge_lora_file(&mut self, path: &Path, lora_scale: f32) -> Result<usize> {
        if lora_scale == 0.0 {
            return Ok(0);
        }
        let lora = Self::from_safetensors_file(path)?;
        self.merge_lora_store(&lora, lora_scale)
    }

    /// Merges an already-parsed LoRA [`WeightStore`] into this base store.
    ///
    /// # Errors
    ///
    /// Returns [`FontDiffuserError::InvalidTensor`] on shape mismatch.
    pub fn merge_lora_store(&mut self, lora: &Self, lora_scale: f32) -> Result<usize> {
        if lora_scale == 0.0 {
            return Ok(0);
        }
        let mut prefixes: Vec<String> = lora
            .tensors
            .keys()
            .filter_map(|k| k.strip_suffix(".lora_A").map(str::to_owned))
            .collect();
        prefixes.sort();

        let mut merged_count = 0_usize;
        for pfx in prefixes {
            let weight_key = format!("{pfx}.weight");
            let Some(base_t) = self.tensors.get_mut(&weight_key) else {
                continue;
            };
            let a = lora.get(&format!("{pfx}.lora_A"))?;
            let b = lora.get(&format!("{pfx}.lora_B"))?;
            let scale_val = lora
                .tensors
                .get(&format!("{pfx}.scale"))
                .and_then(|t| t.data.first().copied())
                .unwrap_or(1.0);
            let coeff = scale_val * lora_scale;

            let rank = *a
                .shape
                .first()
                .ok_or_else(|| FontDiffuserError::InvalidTensor {
                    key: format!("{pfx}.lora_A"),
                    reason: "empty rank dimension".to_owned(),
                })?;
            let out_dim = *b
                .shape
                .first()
                .ok_or_else(|| FontDiffuserError::InvalidTensor {
                    key: format!("{pfx}.lora_B"),
                    reason: "empty out dimension".to_owned(),
                })?;
            let in_flat = a.data.len() / rank;
            if out_dim * in_flat != base_t.data.len() {
                return Err(FontDiffuserError::InvalidTensor {
                    key: weight_key,
                    reason: format!(
                        "LoRA delta shape ({out_dim}x{in_flat}) does not match base len {}",
                        base_t.data.len()
                    ),
                });
            }

            for o in 0..out_dim {
                let b_row = &b.data[o * rank..(o + 1) * rank];
                let w_row = &mut base_t.data[o * in_flat..(o + 1) * in_flat];
                for (r_idx, &bv) in b_row.iter().enumerate() {
                    let s = bv * coeff;
                    let a_row = &a.data[r_idx * in_flat..(r_idx + 1) * in_flat];
                    for (dst, &av) in w_row.iter_mut().zip(a_row.iter()) {
                        *dst += s * av;
                    }
                }
            }
            merged_count += 1;
        }
        Ok(merged_count)
    }

    /// Returns a reference to tensor `key`.
    ///
    /// # Errors
    ///
    /// Returns [`FontDiffuserError::MissingTensor`] if `key` does not exist.
    pub fn get(&self, key: &str) -> Result<&CpuTensor> {
        self.tensors
            .get(key)
            .ok_or_else(|| FontDiffuserError::MissingTensor {
                key: key.to_owned(),
            })
    }

    /// Computes Spectral-Norm folded weight `W / sv0` matching FontDiffuser `SN.W_()` in eval mode
    /// (1 step of power iteration from stored `u0`, `eps = 1e-12`).
    ///
    /// # Errors
    ///
    /// Returns [`FontDiffuserError::MissingTensor`] if `.weight` or `.u0` is missing.
    pub fn sn_folded_weight(&self, prefix: &str) -> Result<CpuTensor> {
        let w = self.get(&format!("{prefix}.weight"))?;
        let u0 = self.get(&format!("{prefix}.u0"))?;
        let out_c = *w
            .shape
            .first()
            .ok_or_else(|| FontDiffuserError::InvalidTensor {
                key: format!("{prefix}.weight"),
                reason: "empty shape".to_owned(),
            })?;
        let in_flat = w.data.len() / out_c;
        if u0.data.len() != out_c {
            return Err(FontDiffuserError::InvalidTensor {
                key: format!("{prefix}.u0"),
                reason: format!("expected {out_c} elements, got {}", u0.data.len()),
            });
        }

        // v = normalize(u0 @ W_mat)
        let mut v = vec![0.0_f64; in_flat];
        for (o, &uo) in u0.data.iter().enumerate() {
            let uo64 = f64::from(uo);
            let row = &w.data[o * in_flat..(o + 1) * in_flat];
            for (vj, &wij) in v.iter_mut().zip(row.iter()) {
                *vj += uo64 * f64::from(wij);
            }
        }
        let v_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
        for vj in &mut v {
            *vj /= v_norm;
        }

        // u_new = normalize(v @ W_mat^T), then sv = dot(v @ W_mat^T, u_new)
        let mut wu = vec![0.0_f64; out_c];
        for (o, dst) in wu.iter_mut().enumerate() {
            let row = &w.data[o * in_flat..(o + 1) * in_flat];
            let mut acc = 0.0_f64;
            for (&vj, &wij) in v.iter().zip(row.iter()) {
                acc += vj * f64::from(wij);
            }
            *dst = acc;
        }
        let u_norm = wu.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
        let mut sv = 0.0_f64;
        for &val in &wu {
            sv += val * (val / u_norm);
        }
        let inv_sv = (1.0 / sv) as f32;
        let data = w.data.iter().map(|&x| x * inv_sv).collect();
        Ok(CpuTensor {
            shape: w.shape.clone(),
            data,
        })
    }

    /// Uploads a raw FP32 slice to a GPU device buffer.
    ///
    /// # Errors
    ///
    /// Propagates GPU allocation/upload errors.
    pub fn upload_slice<B: Backend>(dev: &B, data: &[f32]) -> Result<B::Buffer> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Ok(dev.device_buffer_from_slice(&bytes)?)
    }

    /// Uploads a named tensor from the store to GPU memory.
    ///
    /// # Errors
    ///
    /// Returns [`FontDiffuserError::MissingTensor`] or GPU upload errors.
    pub fn upload<B: Backend>(&self, dev: &B, key: &str) -> Result<B::Buffer> {
        let t = self.get(key)?;
        Self::upload_slice(dev, &t.data)
    }
}

fn decode_tensor_to_f32(name: &str, dtype: Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect()),
        other => Err(FontDiffuserError::InvalidTensor {
            key: name.to_owned(),
            reason: format!("unsupported dtype {other:?}"),
        }),
    }
}

/// GPU-resident 2D convolution parameters (`NCHW`).
#[derive(Debug)]
pub struct GpuConv2d<B: Backend> {
    /// Weight tensor `[Cout, Cin, kh, kw]` in row-major order.
    pub weight: B::Buffer,
    /// Optional bias tensor `[Cout]`.
    pub bias: Option<B::Buffer>,
    /// Input channels.
    pub c_in: usize,
    /// Output channels.
    pub c_out: usize,
    /// Kernel height.
    pub kh: usize,
    /// Kernel width.
    pub kw: usize,
    /// Stride.
    pub stride: usize,
    /// Zero padding.
    pub pad: usize,
}

impl<B: Backend> GpuConv2d<B> {
    /// Loads a standard `nn.Conv2d` (`<prefix>.weight` + optional `<prefix>.bias`) to GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if the weight is missing or not 4D.
    pub fn load(
        dev: &B,
        store: &WeightStore,
        prefix: &str,
        stride: usize,
        pad: usize,
    ) -> Result<Self> {
        let w = store.get(&format!("{prefix}.weight"))?;
        Self::from_cpu(
            dev,
            w,
            store.tensors.get(&format!("{prefix}.bias")),
            stride,
            pad,
        )
    }

    /// Loads an `SNConv2d` (`<prefix>.weight`, `<prefix>.u0`, `<prefix>.bias`), folding Spectral
    /// Norm.
    ///
    /// # Errors
    ///
    /// Returns an error if weight or `u0` is missing.
    pub fn load_sn(
        dev: &B,
        store: &WeightStore,
        prefix: &str,
        stride: usize,
        pad: usize,
    ) -> Result<Self> {
        let w = store.sn_folded_weight(prefix)?;
        Self::from_cpu(
            dev,
            &w,
            store.tensors.get(&format!("{prefix}.bias")),
            stride,
            pad,
        )
    }

    fn from_cpu(
        dev: &B,
        w: &CpuTensor,
        bias: Option<&CpuTensor>,
        stride: usize,
        pad: usize,
    ) -> Result<Self> {
        if w.shape.len() != 4 {
            return Err(FontDiffuserError::InvalidTensor {
                key: "conv2d.weight".to_owned(),
                reason: format!("expected 4D shape, got {:?}", w.shape),
            });
        }
        let weight = WeightStore::upload_slice(dev, &w.data)?;
        let bias_buf = match bias {
            Some(b) => Some(WeightStore::upload_slice(dev, &b.data)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias: bias_buf,
            c_out: w.shape[0],
            c_in: w.shape[1],
            kh: w.shape[2],
            kw: w.shape[3],
            stride,
            pad,
        })
    }

    /// Dispatches this 2D convolution onto `enc`.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch or geometry errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<E: KernelEncoder<B>>(
        &self,
        ops: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        scratch_col: B::View<'_>,
        scratch_gemm: B::View<'_>,
        batch: usize,
        h_in: usize,
        w_in: usize,
        act: VisionActivation,
    ) -> Result<(usize, usize)> {
        let spec = Conv2dSpec {
            batch,
            c_in: self.c_in,
            c_out: self.c_out,
            h_in,
            w_in,
            kh: self.kh,
            kw: self.kw,
            sh: self.stride,
            sw: self.stride,
            ph: self.pad,
            pw: self.pad,
        };
        let hw = spec.output_hw()?;
        ops.conv2d_nchw_f32(
            enc,
            x,
            self.weight.view(),
            self.bias.as_ref().map(DeviceBuffer::view),
            y,
            scratch_col,
            scratch_gemm,
            spec,
            act,
        )?;
        Ok(hw)
    }
}

/// GPU-resident `nn.Linear` parameters (`[N, K]`).
#[derive(Debug)]
pub struct GpuLinear<B: Backend> {
    /// Weight matrix `[out_features, in_features]`.
    pub weight: B::Buffer,
    /// Optional bias vector `[out_features]`.
    pub bias: Option<B::Buffer>,
    /// Input feature dimension `K`.
    pub in_features: usize,
    /// Output feature dimension `N`.
    pub out_features: usize,
}

impl<B: Backend> GpuLinear<B> {
    /// Loads `<prefix>.weight` and optional `<prefix>.bias` to GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if weight is missing or not 2D.
    pub fn load(dev: &B, store: &WeightStore, prefix: &str) -> Result<Self> {
        let w = store.get(&format!("{prefix}.weight"))?;
        if w.shape.len() != 2 {
            return Err(FontDiffuserError::InvalidTensor {
                key: format!("{prefix}.weight"),
                reason: format!("expected 2D shape, got {:?}", w.shape),
            });
        }
        let weight = WeightStore::upload_slice(dev, &w.data)?;
        let bias = match store.tensors.get(&format!("{prefix}.bias")) {
            Some(b) => Some(WeightStore::upload_slice(dev, &b.data)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            out_features: w.shape[0],
            in_features: w.shape[1],
        })
    }

    /// Dispatches `Y[M, out_features] = X[M, in_features] @ W^T + bias`.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    pub fn forward<E: KernelEncoder<B>>(
        &self,
        ops: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
    ) -> Result<()> {
        ops.linear_f32(
            enc,
            x,
            self.weight.view(),
            self.bias.as_ref().map(DeviceBuffer::view),
            y,
            rows,
            self.in_features,
            self.out_features,
        )?;
        Ok(())
    }
}

/// GPU-resident `nn.GroupNorm` affine parameters.
#[derive(Debug)]
pub struct GpuGroupNorm<B: Backend> {
    /// Affine scale `[channels]`.
    pub weight: B::Buffer,
    /// Affine shift `[channels]`.
    pub bias: B::Buffer,
    /// Channel count.
    pub channels: usize,
    /// Group count.
    pub num_groups: usize,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl<B: Backend> GpuGroupNorm<B> {
    /// Loads `<prefix>.weight` and `<prefix>.bias` to GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if tensors are missing.
    pub fn load(
        dev: &B,
        store: &WeightStore,
        prefix: &str,
        num_groups: usize,
        eps: f32,
    ) -> Result<Self> {
        let w = store.get(&format!("{prefix}.weight"))?;
        let b = store.get(&format!("{prefix}.bias"))?;
        Ok(Self {
            weight: WeightStore::upload_slice(dev, &w.data)?,
            bias: WeightStore::upload_slice(dev, &b.data)?,
            channels: w.data.len(),
            num_groups,
            eps,
        })
    }

    /// Dispatches GroupNorm with optional fused activation.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<E: KernelEncoder<B>>(
        &self,
        ops: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        batch: usize,
        hw: usize,
        act: VisionActivation,
    ) -> Result<()> {
        ops.group_norm_f32(
            enc,
            x,
            Some(self.weight.view()),
            Some(self.bias.view()),
            y,
            batch,
            self.channels,
            hw,
            self.num_groups,
            self.eps,
            act,
        )?;
        Ok(())
    }
}

/// GPU-resident `nn.LayerNorm` affine parameters (`eps = 1e-5`).
#[derive(Debug)]
pub struct GpuLayerNorm<B: Backend> {
    /// Affine weight `[cols]`.
    pub weight: B::Buffer,
    /// Affine bias `[cols]`.
    pub bias: B::Buffer,
    /// Feature width `cols`.
    pub cols: usize,
}

impl<B: Backend> GpuLayerNorm<B> {
    /// Loads `<prefix>.weight` and `<prefix>.bias` to GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if tensors are missing.
    pub fn load(dev: &B, store: &WeightStore, prefix: &str) -> Result<Self> {
        let w = store.get(&format!("{prefix}.weight"))?;
        let b = store.get(&format!("{prefix}.bias"))?;
        Ok(Self {
            weight: WeightStore::upload_slice(dev, &w.data)?,
            bias: WeightStore::upload_slice(dev, &b.data)?,
            cols: w.data.len(),
        })
    }

    /// Dispatches LayerNorm over `[rows, cols]`.
    ///
    /// # Errors
    ///
    /// Propagates GPU dispatch errors.
    pub fn forward<E: KernelEncoder<B>>(
        &self,
        ops: &SharedVisionOps<B>,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
    ) -> Result<()> {
        ops.layernorm_f32(
            enc,
            x,
            Some(self.weight.view()),
            Some(self.bias.view()),
            y,
            rows,
            self.cols,
            1e-5,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_fold_spectral_norm_weight_with_one_power_iteration() -> Result<()> {
        // Diagonal 2x2 matrix diag(4.0, 2.0) -> top singular value = 4.0 when u0 = [1, 0].
        let mut tensors = HashMap::new();
        tensors.insert(
            "conv.weight".to_owned(),
            CpuTensor {
                shape: vec![2, 2, 1, 1],
                data: vec![4.0, 0.0, 0.0, 2.0],
            },
        );
        tensors.insert(
            "conv.u0".to_owned(),
            CpuTensor {
                shape: vec![1, 2],
                data: vec![1.0, 0.0],
            },
        );
        let store = WeightStore { tensors };
        let folded = store.sn_folded_weight("conv")?;
        assert_eq!(folded.shape, vec![2, 2, 1, 1]);
        assert!((folded.data[0] - 1.0).abs() < 1e-6);
        assert!(folded.data[1].abs() < 1e-6);
        assert!(folded.data[2].abs() < 1e-6);
        assert!((folded.data[3] - 0.5).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn test_should_decode_f16_and_bf16_tensors_to_f32() -> Result<()> {
        let f16_bytes: Vec<u8> = [1.5_f32, -2.25_f32]
            .into_iter()
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
            .collect();
        let dec_f16 = decode_tensor_to_f32("t_f16", Dtype::F16, &f16_bytes)?;
        assert_eq!(dec_f16, vec![1.5, -2.25]);

        let bf16_bytes: Vec<u8> = [0.5_f32, -4.0_f32]
            .into_iter()
            .flat_map(|v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let dec_bf16 = decode_tensor_to_f32("t_bf16", Dtype::BF16, &bf16_bytes)?;
        assert_eq!(dec_bf16, vec![0.5, -4.0]);
        Ok(())
    }
}

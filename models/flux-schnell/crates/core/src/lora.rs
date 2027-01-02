//! Runtime `.safetensors` LoRA adapter loader and zero-overhead linear weight merger
//! (`W' = W + sum_k (scale_k * alpha_k / rank_k) * (B_k @ A_k)`).
//!
//! Supports both Diffusers (`*.lora_A.weight` / `*.lora_B.weight`) and Kohya/ComfyUI
//! (`*.lora_down.weight` / `*.lora_up.weight` + optional `*.alpha`) naming conventions across
//! `F32`, `BF16`, and `F16` tensors.

use std::{collections::HashMap, path::Path};

use half::bf16;
use safetensors::SafeTensors;
use tensa_core::Backend;
use tensa_ops::RuntimeLoraOverlay;

use crate::{FluxError, Result, vae::decode_vae_tensor_f32};

/// Single low-rank adapter pair `(A, B)` targeting one linear weight matrix `[out_dim, in_dim]`.
#[derive(Debug, Clone)]
pub struct LoraLayer {
    /// Down-projection matrix `A` with shape `[rank, in_dim]` in FP32.
    pub a: Vec<f32>,
    /// Up-projection matrix `B` with shape `[out_dim, rank]` in FP32.
    pub b: Vec<f32>,
    /// LoRA rank `r`.
    pub rank: usize,
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Effective scaling factor `alpha / rank`.
    pub alpha_over_rank: f32,
}

/// Loaded `.safetensors` LoRA adapter keyed by normalized base layer name.
#[derive(Debug, Clone, Default)]
pub struct LoraAdapter {
    /// Map from canonical layer prefix (e.g. `"double_blocks.0.img_attn.qkv"`) to [`LoraLayer`].
    pub layers: HashMap<String, LoraLayer>,
}

impl LoraAdapter {
    /// Loads a `.safetensors` LoRA file from disk.
    ///
    /// # Errors
    /// Returns [`FluxError::Io`] or [`FluxError::Safetensors`] if the file or tensor shapes are
    /// invalid.
    pub fn load(path: &Path) -> Result<Self> {
        #[allow(clippy::disallowed_methods)]
        let bytes = std::fs::read(path)?;
        Self::from_safetensors_bytes(&bytes)
    }

    /// Parses a `.safetensors` LoRA buffer in memory.
    ///
    /// # Errors
    /// Returns [`FluxError::Safetensors`] if parsing or shape validation fails.
    #[allow(clippy::cast_precision_loss)]
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self> {
        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| FluxError::Safetensors(format!("invalid LoRA safetensors: {e}")))?;

        let mut a_map: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
        let mut b_map: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
        let mut alpha_map: HashMap<String, f32> = HashMap::new();

        for name in st.names() {
            let view = st
                .tensor(name)
                .map_err(|e| FluxError::Safetensors(format!("tensor '{name}': {e}")))?;
            if let Some(prefix) = strip_lora_a_suffix(name) {
                let data = decode_vae_tensor_f32(view.dtype(), view.data())?;
                a_map.insert(canonical_prefix(prefix), (data, view.shape().to_vec()));
            } else if let Some(prefix) = strip_lora_b_suffix(name) {
                let data = decode_vae_tensor_f32(view.dtype(), view.data())?;
                b_map.insert(canonical_prefix(prefix), (data, view.shape().to_vec()));
            } else if let Some(prefix) = name.strip_suffix(".alpha") {
                let data = decode_vae_tensor_f32(view.dtype(), view.data())?;
                if let Some(&v) = data.first() {
                    alpha_map.insert(canonical_prefix(prefix), v);
                }
            }
        }

        let mut layers = HashMap::with_capacity(a_map.len());
        for (prefix, (a, a_shape)) in a_map {
            let Some((b, b_shape)) = b_map.remove(&prefix) else {
                continue;
            };
            if a_shape.len() != 2 || b_shape.len() != 2 {
                return Err(FluxError::Safetensors(format!(
                    "LoRA '{prefix}' expected 2D A/B matrices, got {a_shape:?} and {b_shape:?}"
                )));
            }
            let (rank, in_dim) = (a_shape[0], a_shape[1]);
            let (out_dim, b_rank) = (b_shape[0], b_shape[1]);
            if rank == 0 || rank != b_rank {
                return Err(FluxError::Safetensors(format!(
                    "LoRA '{prefix}' rank mismatch: A={a_shape:?}, B={b_shape:?}"
                )));
            }
            let alpha = alpha_map.get(&prefix).copied().unwrap_or(rank as f32);
            layers.insert(
                prefix,
                LoraLayer {
                    a,
                    b,
                    rank,
                    in_dim,
                    out_dim,
                    alpha_over_rank: alpha / rank as f32,
                },
            );
        }

        Ok(Self { layers })
    }

    /// Number of target linear layers covered by this LoRA adapter.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` if the adapter contains zero layer pairs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// Merges one or more `(LoraAdapter, scale)` pairs in-place into a BF16 row-major weight matrix
/// `base_bf16[out_dim, in_dim]` for `layer_key`, incurring zero runtime inference overhead.
///
/// # Errors
/// Returns [`FluxError::InvalidConfig`] if dimensions mismatch.
pub fn merge_loras_into_bf16(
    base_bf16: &mut [bf16],
    out_dim: usize,
    in_dim: usize,
    layer_key: &str,
    adapters: &[(&LoraAdapter, f32)],
) -> Result<usize> {
    if base_bf16.len() != out_dim * in_dim {
        return Err(FluxError::InvalidConfig(format!(
            "base weight len {} != {out_dim}*{in_dim}",
            base_bf16.len()
        )));
    }
    let key = canonical_prefix(layer_key);
    let mut applied = 0usize;

    for &(adapter, scale) in adapters {
        if scale == 0.0 {
            continue;
        }
        let Some(layer) = adapter.layers.get(&key) else {
            continue;
        };
        if layer.out_dim != out_dim || layer.in_dim != in_dim {
            return Err(FluxError::InvalidConfig(format!(
                "LoRA '{key}' shape [{}x{}] != base [{out_dim}x{in_dim}]",
                layer.out_dim, layer.in_dim
            )));
        }
        let coeff = scale * layer.alpha_over_rank;
        let r = layer.rank;
        for o in 0..out_dim {
            let b_row = &layer.b[o * r..(o + 1) * r];
            let w_row = &mut base_bf16[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                let mut dot = 0.0_f32;
                for k in 0..r {
                    dot += b_row[k] * layer.a[k * in_dim + i];
                }
                w_row[i] = bf16::from_f32(w_row[i].to_f32() + coeff * dot);
            }
        }
        applied += 1;
    }

    Ok(applied)
}

fn strip_lora_a_suffix(name: &str) -> Option<&str> {
    name.strip_suffix(".lora_A.weight")
        .or_else(|| name.strip_suffix(".lora_down.weight"))
}

fn strip_lora_b_suffix(name: &str) -> Option<&str> {
    name.strip_suffix(".lora_B.weight")
        .or_else(|| name.strip_suffix(".lora_up.weight"))
}

impl LoraLayer {
    /// Uploads this layer as a zero-overhead [`RuntimeLoraOverlay<B>`] onto `dev` with effective
    /// scaling `scale * self.alpha_over_rank`.
    ///
    /// # Errors
    /// Returns [`FluxError::InvalidConfig`] on invalid geometry or device upload failure.
    pub fn to_runtime_overlay<B: Backend>(
        &self,
        dev: &B,
        scale: f32,
    ) -> Result<RuntimeLoraOverlay<B>> {
        RuntimeLoraOverlay::from_f32_slices(
            dev,
            &self.a,
            &self.b,
            self.out_dim,
            self.in_dim,
            self.rank,
            scale * self.alpha_over_rank,
        )
        .map_err(|e| FluxError::InvalidConfig(format!("failed to upload RuntimeLoraOverlay: {e}")))
    }
}

fn canonical_prefix(raw: &str) -> String {
    raw.trim_start_matches("transformer.")
        .trim_start_matches("diffusion_model.")
        .trim_start_matches("lora_unet_")
        .to_owned()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use safetensors::{Dtype, tensor::TensorView};

    use super::*;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn loads_and_merges_multiple_safetensors_loras_accurately() {
        // Layer: out_dim = 2, in_dim = 3, rank = 2
        // LoRA 1 (Diffusers style): A = [[1,0,0],[0,1,0]], B = [[2,0],[0,3]], alpha = 4 -> coeff =
        // 2*scale
        let a1 = f32_bytes(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let b1 = f32_bytes(&[2.0, 0.0, 0.0, 3.0]);
        let alpha1 = f32_bytes(&[4.0]);
        let st1 = safetensors::serialize(
            [
                (
                    "transformer.double_blocks.0.img_attn.qkv.lora_A.weight",
                    TensorView::new(Dtype::F32, vec![2, 3], &a1).unwrap(),
                ),
                (
                    "transformer.double_blocks.0.img_attn.qkv.lora_B.weight",
                    TensorView::new(Dtype::F32, vec![2, 2], &b1).unwrap(),
                ),
                (
                    "transformer.double_blocks.0.img_attn.qkv.alpha",
                    TensorView::new(Dtype::F32, vec![1], &alpha1).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();

        // LoRA 2 (Kohya style): A = [[0,0,1]], B = [[1],[1]], default alpha=rank=1 -> coeff = scale
        let a2 = f32_bytes(&[0.0, 0.0, 1.0]);
        let b2 = f32_bytes(&[1.0, 1.0]);
        let st2 = safetensors::serialize(
            [
                (
                    "double_blocks.0.img_attn.qkv.lora_down.weight",
                    TensorView::new(Dtype::F32, vec![1, 3], &a2).unwrap(),
                ),
                (
                    "double_blocks.0.img_attn.qkv.lora_up.weight",
                    TensorView::new(Dtype::F32, vec![2, 1], &b2).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();

        let lora1 = LoraAdapter::from_safetensors_bytes(&st1).unwrap();
        let lora2 = LoraAdapter::from_safetensors_bytes(&st2).unwrap();
        assert_eq!(lora1.len(), 1);
        assert_eq!(lora2.len(), 1);

        let mut base = vec![bf16::from_f32(1.0); 6];
        let count = merge_loras_into_bf16(
            &mut base,
            2,
            3,
            "double_blocks.0.img_attn.qkv",
            &[(&lora1, 0.5), (&lora2, 1.0)],
        )
        .unwrap();
        assert_eq!(count, 2);

        // Expected:
        // base = [[1,1,1],[1,1,1]]
        // + 0.5*(4/2)*[[2,0,0],[0,3,0]] = [[2,0,0],[0,3,0]]
        // + 1.0*[[0,0,1],[0,0,1]]
        // = [[3, 1, 2], [1, 4, 2]]
        let got: Vec<f32> = base.iter().map(|v| v.to_f32()).collect();
        assert_eq!(got, vec![3.0, 1.0, 2.0, 1.0, 4.0, 2.0]);
    }
}

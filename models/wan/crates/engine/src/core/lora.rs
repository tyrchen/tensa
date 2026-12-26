//! Distilled LoRA safetensors loader and load-time weight merger for Wan 2.2 (LightX2V / CausVid
//! 4–8 step distillation LoRAs, `clade:DES-460`, §2.2).
//!
//! Supports both ComfyUI (`diffusion_model.{key}.{lora_down.weight, lora_up.weight, alpha}`) and
//! Diffusers (`transformer.{key}.{lora_A.weight, lora_B.weight}`) key layouts, merging
//! `delta = strength * (alpha / rank) * (lora_up @ lora_down)` directly into BF16 or FP8 weights
//! at load time so inference incurs zero runtime LoRA overhead.

use std::{collections::HashMap, path::Path};

use half::bf16;
use tensa_core::{SafetensorsRepo, f8e4m3_to_f32};

use crate::core::error::{Result, WanError};

/// One parsed low-rank adapter delta `(lora_up @ lora_down)` for a linear projection.
#[derive(Debug, Clone)]
pub struct WanLoraDelta {
    /// Output rows (`out_features`).
    pub out_features: usize,
    /// Input cols (`in_features`).
    pub in_features: usize,
    /// Adapter rank (`r`).
    pub rank: usize,
    /// Scaling factor `alpha / rank` (defaults to `1.0` when `alpha` tensor is absent).
    pub scale: f32,
    /// `lora_down` `[rank, in_features]` in `f32`.
    pub down: Vec<f32>,
    /// `lora_up` `[out_features, rank]` in `f32`.
    pub up: Vec<f32>,
}

/// Collection of LoRA adapters indexed by canonical Wan DiT weight prefix (e.g.,
/// `"blocks.0.self_attn.q"`).
#[derive(Debug, Default)]
pub struct WanLoraSet {
    adapters: HashMap<String, WanLoraDelta>,
    strength: f32,
}

impl WanLoraSet {
    /// Loads a safetensors LoRA file and normalizes all module keys to canonical Wan DiT prefixes.
    ///
    /// # Errors
    /// Returns [`WanError::Weight`] if the file cannot be opened or contains malformed LoRA shapes.
    pub fn load(path: &Path, strength: f32) -> Result<Self> {
        let repo = SafetensorsRepo::open_file(path).map_err(|e| {
            WanError::Weight(format!("failed to open LoRA {}: {e}", path.display()))
        })?;

        // Discover all unique adapter prefixes from `*.lora_down.weight` or `*.lora_A.weight`.
        let mut pairs: HashMap<String, (String, String, Option<String>)> = HashMap::new();
        for name in repo.tensor_names() {
            if let Some(raw_prefix) = name.strip_suffix(".lora_down.weight") {
                let up = format!("{raw_prefix}.lora_up.weight");
                let alpha = format!("{raw_prefix}.alpha");
                let canonical = normalize_lora_prefix(raw_prefix);
                pairs.insert(
                    canonical,
                    (name.to_owned(), up, repo.contains(&alpha).then_some(alpha)),
                );
            } else if let Some(raw_prefix) = name.strip_suffix(".lora_A.weight") {
                let up = format!("{raw_prefix}.lora_B.weight");
                let alpha = format!("{raw_prefix}.alpha");
                let canonical = normalize_lora_prefix(raw_prefix);
                pairs.insert(
                    canonical,
                    (name.to_owned(), up, repo.contains(&alpha).then_some(alpha)),
                );
            }
        }

        let mut adapters = HashMap::with_capacity(pairs.len());
        for (canonical, (down_key, up_key, alpha_key)) in pairs {
            let down_meta = repo.meta(&down_key).ok_or_else(|| {
                WanError::Weight(format!("missing LoRA down tensor '{down_key}'"))
            })?;
            let up_meta = repo
                .meta(&up_key)
                .ok_or_else(|| WanError::Weight(format!("missing LoRA up tensor '{up_key}'")))?;
            if down_meta.shape.len() != 2 || up_meta.shape.len() != 2 {
                continue;
            }
            let rank = down_meta.shape[0];
            let in_features = down_meta.shape[1];
            let out_features = up_meta.shape[0];
            if up_meta.shape[1] != rank || rank == 0 {
                return Err(WanError::Weight(format!(
                    "mismatched LoRA rank for '{canonical}': down={:?}, up={:?}",
                    down_meta.shape, up_meta.shape
                )));
            }
            let down = repo.load_f32_vec(&down_key)?;
            let up = repo.load_f32_vec(&up_key)?;
            let alpha = match alpha_key {
                Some(ref ak) => read_alpha_scalar(&repo, ak)?,
                None => rank as f32,
            };
            adapters.insert(
                canonical,
                WanLoraDelta {
                    out_features,
                    in_features,
                    rank,
                    scale: alpha / (rank as f32),
                    down,
                    up,
                },
            );
        }

        tracing::info!(
            path = %path.display(),
            adapters = adapters.len(),
            strength,
            "loaded Wan 2.2 distilled LoRA"
        );
        Ok(Self { adapters, strength })
    }

    /// Number of loaded linear adapters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    /// Returns `true` if no adapters were loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// Global LoRA merge strength multiplier.
    #[must_use]
    pub const fn strength(&self) -> f32 {
        self.strength
    }

    /// Looks up the adapter matching canonical module prefix `prefix` (e.g.,
    /// `"blocks.0.self_attn.q"`).
    #[must_use]
    pub fn get(&self, prefix: &str) -> Option<&WanLoraDelta> {
        self.adapters.get(prefix)
    }

    /// Merges the adapter for `prefix` (if present) into a dense BF16 weight matrix `[out, in]`.
    pub fn merge_into_bf16(
        &self,
        prefix: &str,
        weight_bf16: &mut [u16],
        out_dim: usize,
        in_dim: usize,
    ) {
        let Some(delta) = self.adapters.get(prefix) else {
            return;
        };
        if delta.out_features != out_dim
            || delta.in_features != in_dim
            || weight_bf16.len() != out_dim * in_dim
        {
            return;
        }
        let coeff = delta.scale * self.strength;
        if coeff == 0.0 {
            return;
        }
        let r = delta.rank;
        let down = &delta.down;
        let up = &delta.up;
        let num_threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(out_dim.div_ceil(32).max(1));

        std::thread::scope(|scope| {
            let rows_per_chunk = out_dim.div_ceil(num_threads);
            for (chunk_idx, w_chunk) in weight_bf16.chunks_mut(rows_per_chunk * in_dim).enumerate()
            {
                let row_start = chunk_idx * rows_per_chunk;
                scope.spawn(move || {
                    let mut row_acc = vec![0.0_f32; in_dim];
                    for (local_o, w_row) in w_chunk.chunks_exact_mut(in_dim).enumerate() {
                        let o = row_start + local_o;
                        let up_row = &up[o * r..(o + 1) * r];
                        for (dst, &wb) in row_acc.iter_mut().zip(w_row.iter()) {
                            *dst = bf16::from_bits(wb).to_f32();
                        }
                        for (k, &u_val) in up_row.iter().enumerate() {
                            let scale_k = coeff * u_val;
                            if scale_k == 0.0 {
                                continue;
                            }
                            let down_row = &down[k * in_dim..(k + 1) * in_dim];
                            for (dst, &d_val) in row_acc.iter_mut().zip(down_row.iter()) {
                                *dst = d_val.mul_add(scale_k, *dst);
                            }
                        }
                        for (wb, &val) in w_row.iter_mut().zip(row_acc.iter()) {
                            *wb = bf16::from_f32(val).to_bits();
                        }
                    }
                });
            }
        });
    }

    /// Merges the adapter for `prefix` (if present) into a per-tensor scaled `F8E4M3` weight
    /// matrix `[out, in]`, returning the updated `(fp8_bytes, new_scale)`.
    pub fn merge_into_fp8(
        &self,
        prefix: &str,
        weight_fp8: &[u8],
        scale: f32,
        out_dim: usize,
        in_dim: usize,
    ) -> Option<(Vec<u8>, f32)> {
        let delta = self.adapters.get(prefix)?;
        if delta.out_features != out_dim
            || delta.in_features != in_dim
            || weight_fp8.len() != out_dim * in_dim
        {
            return None;
        }
        let coeff = delta.scale * self.strength;
        if coeff == 0.0 {
            return None;
        }
        let r = delta.rank;
        let down = &delta.down;
        let up = &delta.up;

        // Precompute 256-entry scaled FP8 -> F32 lookup table once per matrix.
        let mut lut = [0.0_f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = f8e4m3_to_f32(i as u8) * scale;
        }

        let num_threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(out_dim.div_ceil(32).max(1));
        let rows_per_chunk = out_dim.div_ceil(num_threads);

        let mut merged = vec![0.0_f32; out_dim * in_dim];
        let mut chunk_maxes = vec![0.0_f32; num_threads];

        // Pass 1: parallel cache-friendly outer-product accumulation + fused absmax reduction.
        std::thread::scope(|scope| {
            for (chunk_idx, ((dst_chunk, src_chunk), max_slot)) in merged
                .chunks_mut(rows_per_chunk * in_dim)
                .zip(weight_fp8.chunks(rows_per_chunk * in_dim))
                .zip(chunk_maxes.iter_mut())
                .enumerate()
            {
                let row_start = chunk_idx * rows_per_chunk;
                let lut_ref = &lut;
                scope.spawn(move || {
                    let mut local_max = 0.0_f32;
                    for (local_o, (dst_row, src_row)) in dst_chunk
                        .chunks_exact_mut(in_dim)
                        .zip(src_chunk.chunks_exact(in_dim))
                        .enumerate()
                    {
                        let o = row_start + local_o;
                        let up_row = &up[o * r..(o + 1) * r];
                        for (dst, &b) in dst_row.iter_mut().zip(src_row.iter()) {
                            *dst = lut_ref[usize::from(b)];
                        }
                        for (k, &u_val) in up_row.iter().enumerate() {
                            let scale_k = coeff * u_val;
                            if scale_k == 0.0 {
                                continue;
                            }
                            let down_row = &down[k * in_dim..(k + 1) * in_dim];
                            for (dst, &d_val) in dst_row.iter_mut().zip(down_row.iter()) {
                                *dst = d_val.mul_add(scale_k, *dst);
                            }
                        }
                        for &v in dst_row.iter() {
                            let av = v.abs();
                            if av > local_max {
                                local_max = av;
                            }
                        }
                    }
                    *max_slot = local_max;
                });
            }
        });

        let amax = chunk_maxes.into_iter().fold(0.0_f32, f32::max);
        let new_scale = if amax > 0.0 {
            amax / tensa_core::F8E4M3_MAX
        } else {
            1.0
        };
        let inv_scale = 1.0 / new_scale;

        // Pass 2: parallel quantization to F8E4M3.
        let mut out_fp8 = vec![0u8; out_dim * in_dim];
        std::thread::scope(|scope| {
            for (dst_chunk, src_chunk) in out_fp8
                .chunks_mut(rows_per_chunk * in_dim)
                .zip(merged.chunks(rows_per_chunk * in_dim))
            {
                scope.spawn(move || {
                    for (dst, &v) in dst_chunk.iter_mut().zip(src_chunk.iter()) {
                        *dst = tensa_core::f32_to_f8e4m3(v * inv_scale);
                    }
                });
            }
        });

        Some((out_fp8, new_scale))
    }
}

fn normalize_lora_prefix(raw: &str) -> String {
    let stripped = raw
        .strip_prefix("diffusion_model.")
        .or_else(|| raw.strip_prefix("transformer."))
        .or_else(|| raw.strip_prefix("model.diffusion_model."))
        .unwrap_or(raw);
    stripped.to_owned()
}

fn read_alpha_scalar(repo: &SafetensorsRepo, key: &str) -> Result<f32> {
    let (meta, raw) = repo.read_vec(key)?;
    match meta.dtype {
        safetensors::Dtype::F32 if raw.len() == 4 => {
            Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        safetensors::Dtype::F16 if raw.len() == 2 => {
            Ok(half::f16::from_le_bytes([raw[0], raw[1]]).to_f32())
        }
        safetensors::Dtype::BF16 if raw.len() == 2 => {
            Ok(bf16::from_le_bytes([raw[0], raw[1]]).to_f32())
        }
        safetensors::Dtype::I64 if raw.len() == 8 => Ok(i64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]) as f32),
        safetensors::Dtype::I32 if raw.len() == 4 => {
            Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f32)
        }
        other => Err(WanError::Weight(format!(
            "unsupported LoRA alpha dtype {other:?} for '{key}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_merge_lora_delta_into_fp8_weight_accurately() {
        let mut adapters = HashMap::new();
        adapters.insert(
            "blocks.0.self_attn.q".to_owned(),
            WanLoraDelta {
                out_features: 4,
                in_features: 4,
                rank: 2,
                scale: 1.0,
                down: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                up: vec![0.5, 0.0, 0.0, 0.5, 0.25, 0.25, 0.0, 0.0],
            },
        );
        let set = WanLoraSet {
            adapters,
            strength: 1.0,
        };
        let base_f32 = vec![0.1_f32; 16];
        let (base_fp8, base_scale) = tensa_core::quantize_f32_to_f8e4m3_per_tensor(&base_f32);
        let (merged_fp8, merged_scale) = set
            .merge_into_fp8("blocks.0.self_attn.q", &base_fp8, base_scale, 4, 4)
            .expect("merge");
        // Row 0, col 0 should be ~0.1 + 0.5 = 0.6.
        let v00 = f8e4m3_to_f32(merged_fp8[0]) * merged_scale;
        assert!((v00 - 0.6).abs() < 0.04, "got v00={v00}");
        // Row 2, col 0 should be ~0.1 + 0.25 = 0.35.
        let v20 = f8e4m3_to_f32(merged_fp8[8]) * merged_scale;
        assert!((v20 - 0.35).abs() < 0.04, "got v20={v20}");
    }
}

//! Deterministic tensor generation, safetensors serialization, and similarity metrics.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tensa_core::{dequantize_f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};

use super::TestResult;

/// Owned tensor payload ready to serialize into a `.safetensors` file.
pub struct OwnedTensor {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// Deterministic SplitMix64-based uniform `[-scale, scale]` vector generator.
pub fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

/// Deterministic near-unity vector (`1.0 + det_vec(seed, len, scale)`) for norm weights.
pub fn det_ones(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    det_vec(seed, len, scale)
        .into_iter()
        .map(|v| v + 1.0)
        .collect()
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xd, yd) = (f64::from(x), f64::from(y));
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

pub fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut diff, mut norm) = (0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        diff += d * d;
        norm += f64::from(y) * f64::from(y);
    }
    diff.sqrt() / (norm.sqrt() + 1e-12)
}

pub fn l2_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        .sqrt()
}

pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

pub fn f32_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
    OwnedTensor {
        dtype: Dtype::F32,
        shape,
        bytes: f32_bytes(vals),
    }
}

pub fn bf16_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
    OwnedTensor {
        dtype: Dtype::BF16,
        shape,
        bytes: bf16_bytes(vals),
    }
}

/// Inserts a per-tensor `F8_E4M3` linear layer (with optional BF16 bias) and returns its
/// dequantized FP32 weights for CPU reference checks.
pub fn add_fp8_linear(
    map: &mut BTreeMap<String, OwnedTensor>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    w_f32: &[f32],
    b_f32: Option<&[f32]>,
) -> Vec<f32> {
    let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(w_f32);
    let deq = dequantize_f8e4m3_to_f32(&q, scale);
    map.insert(
        format!("{prefix}.weight"),
        OwnedTensor {
            dtype: Dtype::F8_E4M3,
            shape: vec![out_f, in_f],
            bytes: q,
        },
    );
    map.insert(format!("{prefix}.scale_weight"), f32_t(vec![], &[scale]));
    if let Some(b) = b_f32 {
        map.insert(format!("{prefix}.bias"), bf16_t(vec![out_f], b));
    }
    deq
}

/// Inserts either an FP8 or dense BF16 linear layer (with optional BF16 bias).
pub fn add_linear(
    map: &mut BTreeMap<String, OwnedTensor>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    w_f32: &[f32],
    b_f32: Option<&[f32]>,
    use_fp8: bool,
) {
    if use_fp8 {
        let _ = add_fp8_linear(map, prefix, out_f, in_f, w_f32, b_f32);
    } else {
        map.insert(format!("{prefix}.weight"), bf16_t(vec![out_f, in_f], w_f32));
        if let Some(b) = b_f32 {
            map.insert(format!("{prefix}.bias"), bf16_t(vec![out_f], b));
        }
    }
}

pub fn write_st_map(path: &Path, tensors: &BTreeMap<String, OwnedTensor>) -> TestResult {
    let mut views = Vec::with_capacity(tensors.len());
    for (k, t) in tensors {
        views.push((
            k.as_str(),
            TensorView::new(t.dtype, t.shape.clone(), &t.bytes)?,
        ));
    }
    safetensors::serialize_to_file(views, None, path)?;
    Ok(())
}

/// Raw safetensors entry `(name, dtype, shape, bytes)` for compact inline fixtures.
pub type RawTensorEntry<'a> = (&'a str, Dtype, Vec<usize>, Vec<u8>);

pub fn write_st_entries(path: &Path, entries: &[RawTensorEntry<'_>]) -> TestResult {
    let mut views = Vec::with_capacity(entries.len());
    for (name, dtype, shape, bytes) in entries {
        views.push((*name, TensorView::new(*dtype, shape.clone(), bytes)?));
    }
    safetensors::serialize_to_file(views, None, path)?;
    Ok(())
}

/// Deterministically splits a tensor map into two shards (even/odd key index) and writes both.
pub fn split_into_two_shards(
    all: BTreeMap<String, OwnedTensor>,
    dir: &Path,
    prefix: &str,
) -> Result<(PathBuf, PathBuf), Box<dyn std::error::Error>> {
    let mut s0 = BTreeMap::new();
    let mut s1 = BTreeMap::new();
    for (idx, (k, v)) in all.into_iter().enumerate() {
        if idx % 2 == 0 {
            s0.insert(k, v);
        } else {
            s1.insert(k, v);
        }
    }
    let p0 = dir.join(format!("{prefix}_shard0.safetensors"));
    let p1 = dir.join(format!("{prefix}_shard1.safetensors"));
    write_st_map(&p0, &s0)?;
    write_st_map(&p1, &s1)?;
    Ok((p0, p1))
}

/// Writes a single-module ComfyUI-style LoRA (`lora_down`/`lora_up`/`alpha`) safetensors file.
pub fn write_lora_file(
    path: &Path,
    key_prefix: &str,
    rank: usize,
    dim: usize,
    seed: u64,
    scale: f32,
    alpha: f32,
) -> TestResult {
    let mut lt = BTreeMap::new();
    lt.insert(
        format!("{key_prefix}.lora_down.weight"),
        f32_t(vec![rank, dim], &det_vec(seed, rank * dim, scale)),
    );
    lt.insert(
        format!("{key_prefix}.lora_up.weight"),
        f32_t(vec![dim, rank], &det_vec(seed + 1, dim * rank, scale)),
    );
    lt.insert(format!("{key_prefix}.alpha"), f32_t(vec![], &[alpha]));
    write_st_map(path, &lt)
}

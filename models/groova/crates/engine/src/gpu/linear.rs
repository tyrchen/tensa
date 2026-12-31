//! Packed BF16 / MLX-affine Q8 / Q4 linear & embedding weights with load-time QKV and GateUp
//! fusion (`clade:DES-597` §2).

use std::path::Path;

use half::{bf16, f16};
use tensa_core::SafetensorsRepo;

use crate::{
    core::error::{GroovaError, Result},
    gpu::{
        BufferSlice, GroovaGpu, ScopedBatch, SharedBuffer,
        quant_cache::{
            AffineQuantizedHost, QUANT_GROUP_SIZE, QuantCache, f32_slice_to_bf16_bytes,
            quantize_f32_affine_g64,
        },
    },
};

/// On-device weight representation for a linear projection.
#[derive(Debug)]
pub enum LinearStorage {
    /// Dense BF16 row-major `[out_features, in_features]`.
    Bf16(SharedBuffer),
    /// MLX affine group-64 quantized weights (`4`-bit or `8`-bit) consumed directly by
    /// `SharedBf16Ops::linear_affine_quantized` (Metal 4 NAX / CUDA Tensor Core).
    AffineQuantized {
        /// Packed `u8` codes (`[N, K]` for 8-bit, `[N, K / 2]` for 4-bit).
        weight: SharedBuffer,
        /// Per-group BF16 scales (`[N, K / 64]`).
        scales: SharedBuffer,
        /// Per-group BF16 additive zero-points (`[N, K / 64]`).
        zeros: SharedBuffer,
        /// Quantization bit width (`4` or `8`).
        bits: u8,
    },
}

/// GPU-resident linear projection (`Y[M, N] = X[M, K] @ W[N, K]^T (+ bias)`).
#[derive(Debug)]
pub struct PackedLinear {
    /// Output width `N`.
    pub out_features: usize,
    /// Input width `K`.
    pub in_features: usize,
    /// Device weight storage (`Bf16` or `AffineQuantized`).
    pub storage: LinearStorage,
    /// Optional BF16 bias vector `[out_features]`.
    pub bias: Option<SharedBuffer>,
}

impl PackedLinear {
    /// Total GPU buffer footprint of this linear layer in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        let w = match &self.storage {
            LinearStorage::Bf16(buf) => buf.byte_len(),
            LinearStorage::AffineQuantized {
                weight,
                scales,
                zeros,
                ..
            } => weight.byte_len() + scales.byte_len() + zeros.byte_len(),
        };
        w + self.bias.as_ref().map_or(0, SharedBuffer::byte_len)
    }

    /// Uploads a row-major `f32` weight (and optional bias) into BF16 or affine Q8/Q4 storage.
    ///
    /// Automatically falls back to BF16 when `bits == None`, `in_features % 64 != 0`, or
    /// `out_features < 16` (preserving full precision on tiny heads like `stop_head`).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on shape mismatch or GPU upload failure.
    pub fn from_f32(
        gpu: &GroovaGpu,
        out_features: usize,
        in_features: usize,
        weight: &[f32],
        bias: Option<&[f32]>,
        bits: Option<u8>,
    ) -> Result<Self> {
        let expected = out_features
            .checked_mul(in_features)
            .ok_or_else(|| GroovaError::Shape("PackedLinear shape overflow".to_owned()))?;
        if weight.len() != expected {
            return Err(GroovaError::Shape(format!(
                "PackedLinear weight len {} != {out_features} * {in_features}",
                weight.len()
            )));
        }
        let bias_buf = match bias {
            Some(b) => {
                if b.len() != out_features {
                    return Err(GroovaError::Shape(format!(
                        "PackedLinear bias len {} != {out_features}",
                        b.len()
                    )));
                }
                Some(gpu.buffer_from_f32_as_bf16(b)?)
            }
            None => None,
        };

        let storage = match bits {
            Some(b) if in_features.is_multiple_of(QUANT_GROUP_SIZE) && out_features >= 16 => {
                let q = quantize_f32_affine_g64(weight, out_features, in_features, b)?;
                LinearStorage::AffineQuantized {
                    weight: gpu.buffer_from_bytes(&q.weight_u8)?,
                    scales: gpu.buffer_from_bytes(&q.scales_bf16_bytes)?,
                    zeros: gpu.buffer_from_bytes(&q.zeros_bf16_bytes)?,
                    bits: b,
                }
            }
            _ => {
                let bytes = f32_slice_to_bf16_bytes(weight);
                LinearStorage::Bf16(gpu.buffer_from_bytes(&bytes)?)
            }
        };

        Ok(Self {
            out_features,
            in_features,
            storage,
            bias: bias_buf,
        })
    }

    /// Uploads a pre-quantized [`AffineQuantizedHost`] and optional BF16 bias bytes.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on GPU allocation failure.
    pub fn from_quantized_host(
        gpu: &GroovaGpu,
        q: &AffineQuantizedHost,
        bias_bf16_bytes: Option<&[u8]>,
    ) -> Result<Self> {
        let bias = match bias_bf16_bytes {
            Some(b) => Some(gpu.buffer_from_bytes(b)?),
            None => None,
        };
        Ok(Self {
            out_features: q.out_features,
            in_features: q.in_features,
            storage: LinearStorage::AffineQuantized {
                weight: gpu.buffer_from_bytes(&q.weight_u8)?,
                scales: gpu.buffer_from_bytes(&q.scales_bf16_bytes)?,
                zeros: gpu.buffer_from_bytes(&q.zeros_bf16_bytes)?,
                bits: q.bits,
            },
            bias,
        })
    }

    /// Encodes `y[m, out_features] = x[m, in_features] @ W^T (+ bias)` into `batch`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on dispatch error.
    pub fn forward(
        &self,
        gpu: &GroovaGpu,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<()> {
        match &self.storage {
            LinearStorage::Bf16(w) => {
                gpu.bf16().linear_bf16(
                    batch,
                    x,
                    w,
                    self.bias.as_ref(),
                    y,
                    m,
                    self.in_features,
                    self.out_features,
                    true,
                )?;
            }
            LinearStorage::AffineQuantized {
                weight,
                scales,
                zeros,
                bits,
            } => {
                gpu.bf16().linear_affine_quantized(
                    batch,
                    x,
                    weight,
                    scales,
                    zeros,
                    self.bias.as_ref(),
                    y,
                    m,
                    self.in_features,
                    self.out_features,
                    QUANT_GROUP_SIZE,
                    *bits,
                )?;
            }
        }
        Ok(())
    }
}

/// GPU-resident token embedding table supporting BF16 and MLX affine Q8/Q4 lookup.
#[derive(Debug)]
pub struct PackedEmbedding {
    /// Vocabulary row count.
    pub vocab_size: usize,
    /// Embedding dimension.
    pub embed_dim: usize,
    /// Device storage.
    pub storage: LinearStorage,
}

impl PackedEmbedding {
    /// Total GPU buffer bytes occupied by this embedding table.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match &self.storage {
            LinearStorage::Bf16(w) => w.byte_len(),
            LinearStorage::AffineQuantized {
                weight,
                scales,
                zeros,
                ..
            } => weight.byte_len() + scales.byte_len() + zeros.byte_len(),
        }
    }

    /// Encodes `out[seq_len, embed_dim] = table[ids[0..seq_len]]` into `batch`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on dispatch error.
    pub fn forward(
        &self,
        gpu: &GroovaGpu,
        batch: &ScopedBatch,
        ids: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
    ) -> Result<()> {
        match &self.storage {
            LinearStorage::Bf16(table) => {
                gpu.bf16().embed_lookup_bf16(
                    batch,
                    ids,
                    table,
                    out,
                    seq_len,
                    self.embed_dim,
                    self.vocab_size,
                    1.0,
                )?;
            }
            LinearStorage::AffineQuantized {
                weight,
                scales,
                zeros,
                bits,
            } => {
                gpu.bf16().embed_lookup_affine_quantized(
                    batch,
                    ids,
                    weight,
                    scales,
                    zeros,
                    out,
                    seq_len,
                    self.embed_dim,
                    self.vocab_size,
                    QUANT_GROUP_SIZE,
                    *bits,
                    1.0,
                )?;
            }
        }
        Ok(())
    }
}

/// Streaming `.safetensors` loader with `QuantCache` integration and load-time QKV/GateUp fusion.
#[derive(Debug)]
pub struct WeightLoader {
    repo: SafetensorsRepo,
    cache: Option<QuantCache>,
}

impl WeightLoader {
    /// Opens `path` with an optional on-disk `QuantCache` tagged by `cache_tag`.
    ///
    /// # Errors
    /// Returns [`GroovaError::Weight`] if the safetensors header cannot be parsed.
    pub fn open(path: &Path, cache_tag: Option<&str>) -> Result<Self> {
        let repo = SafetensorsRepo::open_files(&[path.to_path_buf()])
            .map_err(|err| GroovaError::weight(path.display().to_string(), err.to_string()))?;
        let cache = cache_tag.and_then(|tag| QuantCache::open_for_source(path, tag));
        Ok(Self { repo, cache })
    }

    /// Opens `path` using a custom `QuantCache` (for tests or explicit cache directories).
    ///
    /// # Errors
    /// Returns [`GroovaError::Weight`] if the safetensors header cannot be parsed.
    pub fn open_with_cache(path: &Path, cache: Option<QuantCache>) -> Result<Self> {
        let repo = SafetensorsRepo::open_files(&[path.to_path_buf()])
            .map_err(|err| GroovaError::weight(path.display().to_string(), err.to_string()))?;
        Ok(Self { repo, cache })
    }

    /// Whether the attached `QuantCache` had a warm hit.
    #[must_use]
    pub fn is_cache_hit(&self) -> bool {
        self.cache.as_ref().is_some_and(QuantCache::is_hit)
    }

    /// Atomically commits newly quantized weights into the on-disk `QuantCache`.
    pub fn commit_cache(&self) {
        if let Some(ref c) = self.cache {
            c.commit();
        }
    }

    /// Checks whether tensor `name` exists in the checkpoint.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.repo.contains(name)
    }

    /// Iterates over all tensor keys in the safetensors file.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.repo.tensor_names()
    }

    /// Reads tensor `name` from disk and decodes F32 / BF16 / F16 into `Vec<f32>` + shape.
    ///
    /// # Errors
    /// Returns [`GroovaError::Weight`] on missing key or unsupported dtype.
    pub fn read_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (meta, raw) = self
            .repo
            .read_vec(name)
            .map_err(|err| GroovaError::weight(name, err.to_string()))?;
        let vals = match meta.dtype_str() {
            "F32" => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(GroovaError::weight(name, "F32 payload not 4-byte aligned"));
                }
                chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
            }
            "BF16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(GroovaError::weight(name, "BF16 payload not 2-byte aligned"));
                }
                chunks
                    .iter()
                    .map(|c| bf16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            "F16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(GroovaError::weight(name, "F16 payload not 2-byte aligned"));
                }
                chunks
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32())
                    .collect()
            }
            other => {
                return Err(GroovaError::weight(
                    name,
                    format!("unsupported tensor dtype '{other}'"),
                ));
            }
        };
        Ok((vals, meta.shape.clone()))
    }

    /// Loads a 1D/ND tensor into a GPU BF16 buffer (caching BF16 bytes when `QuantCache` is
    /// active).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on read or upload failure.
    pub fn load_bf16_buffer(
        &self,
        gpu: &GroovaGpu,
        name: &str,
    ) -> Result<(SharedBuffer, Vec<usize>)> {
        let meta = self
            .repo
            .meta(name)
            .ok_or_else(|| GroovaError::weight(name, "missing tensor"))?;
        let shape = meta.shape.clone();
        let expected_bytes = shape
            .iter()
            .try_fold(2usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                GroovaError::weight(name, format!("tensor byte size overflow for {shape:?}"))
            })?;
        if let Some(ref c) = self.cache
            && let Some(bytes) = c.read_raw(name)?
            && bytes.len() == expected_bytes
        {
            return Ok((gpu.buffer_from_bytes(&bytes)?, shape));
        }
        let (vals, shape) = self.read_f32(name)?;
        let bytes = f32_slice_to_bf16_bytes(&vals);
        if let Some(ref c) = self.cache {
            c.stage_bf16(name, shape.clone(), bytes.clone());
        }
        Ok((gpu.buffer_from_bytes(&bytes)?, shape))
    }

    /// Loads a single linear layer (`<prefix>.weight` and optional `<prefix>.bias`) in BF16 or
    /// affine Q8/Q4, hitting/populating `QuantCache` automatically.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on shape mismatch or GPU upload failure.
    pub fn load_linear(
        &self,
        gpu: &GroovaGpu,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        expect_bias: bool,
        bits: Option<u8>,
    ) -> Result<PackedLinear> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let bias_bytes = if expect_bias && self.contains(&b_key) {
            Some(self.load_bias_bf16_bytes(&b_key, out_features)?)
        } else if expect_bias {
            return Err(GroovaError::weight(&b_key, "missing expected bias tensor"));
        } else {
            None
        };

        let eff_bits =
            bits.filter(|_| in_features.is_multiple_of(QUANT_GROUP_SIZE) && out_features >= 16);
        if let Some(b) = eff_bits {
            if let Some(ref c) = self.cache
                && let Some(q) = c.try_load_affine(prefix, out_features, in_features, b)?
            {
                return PackedLinear::from_quantized_host(gpu, &q, bias_bytes.as_deref());
            }
            let (vals, shape) = self.read_f32(&w_key)?;
            if shape != [out_features, in_features] {
                return Err(GroovaError::weight(
                    &w_key,
                    format!("expected [{out_features}, {in_features}], got {shape:?}"),
                ));
            }
            let q = quantize_f32_affine_g64(&vals, out_features, in_features, b)?;
            if let Some(ref c) = self.cache {
                c.stage_affine(prefix, &q);
            }
            return PackedLinear::from_quantized_host(gpu, &q, bias_bytes.as_deref());
        }

        if let Some(ref c) = self.cache
            && let Some(bytes) = c.read_raw(&w_key)?
            && bytes.len() == out_features * in_features * 2
        {
            let bias = match bias_bytes.as_deref() {
                Some(b) => Some(gpu.buffer_from_bytes(b)?),
                None => None,
            };
            return Ok(PackedLinear {
                out_features,
                in_features,
                storage: LinearStorage::Bf16(gpu.buffer_from_bytes(&bytes)?),
                bias,
            });
        }
        let (vals, shape) = self.read_f32(&w_key)?;
        if shape != [out_features, in_features] {
            return Err(GroovaError::weight(
                &w_key,
                format!("expected [{out_features}, {in_features}], got {shape:?}"),
            ));
        }
        let bytes = f32_slice_to_bf16_bytes(&vals);
        if let Some(ref c) = self.cache {
            c.stage_bf16(&w_key, shape, bytes.clone());
        }
        let bias = match bias_bytes.as_deref() {
            Some(b) => Some(gpu.buffer_from_bytes(b)?),
            None => None,
        };
        Ok(PackedLinear {
            out_features,
            in_features,
            storage: LinearStorage::Bf16(gpu.buffer_from_bytes(&bytes)?),
            bias,
        })
    }

    /// Loads and concatenates `(q_proj, k_proj, v_proj)` along output rows into a single fused
    /// `qkv_proj` linear layer, reducing 3 dispatches per layer to 1 (`clade:DES-597` §2).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing keys, shape mismatch, or GPU upload error.
    #[allow(clippy::too_many_arguments)]
    pub fn load_fused_qkv(
        &self,
        gpu: &GroovaGpu,
        attn_prefix: &str,
        in_features: usize,
        q_dim: usize,
        kv_dim: usize,
        expect_bias: bool,
        bits: Option<u8>,
    ) -> Result<PackedLinear> {
        let total_out = q_dim + 2 * kv_dim;
        let cache_key = format!("{attn_prefix}.fused_qkv");
        let bias_cache_key = format!("{cache_key}.bias");

        let bias_bytes = if expect_bias {
            if let Some(ref c) = self.cache
                && let Some(b) = c.read_raw(&bias_cache_key)?
                && b.len() == total_out * 2
            {
                Some(b)
            } else {
                let (bq, sq) = self.read_f32(&format!("{attn_prefix}.q_proj.bias"))?;
                let (bk, sk) = self.read_f32(&format!("{attn_prefix}.k_proj.bias"))?;
                let (bv, sv) = self.read_f32(&format!("{attn_prefix}.v_proj.bias"))?;
                if sq != [q_dim] || sk != [kv_dim] || sv != [kv_dim] {
                    return Err(GroovaError::weight(
                        &cache_key,
                        format!(
                            "QKV bias shapes {sq:?}/{sk:?}/{sv:?} != {q_dim}/{kv_dim}/{kv_dim}"
                        ),
                    ));
                }
                let mut merged = Vec::with_capacity(total_out);
                merged.extend_from_slice(&bq);
                merged.extend_from_slice(&bk);
                merged.extend_from_slice(&bv);
                let bytes = f32_slice_to_bf16_bytes(&merged);
                if let Some(ref c) = self.cache {
                    c.stage_bf16(&bias_cache_key, vec![total_out], bytes.clone());
                }
                Some(bytes)
            }
        } else {
            None
        };

        let eff_bits =
            bits.filter(|_| in_features.is_multiple_of(QUANT_GROUP_SIZE) && total_out >= 16);
        if let Some(b) = eff_bits
            && let Some(ref c) = self.cache
            && let Some(q) = c.try_load_affine(&cache_key, total_out, in_features, b)?
        {
            return PackedLinear::from_quantized_host(gpu, &q, bias_bytes.as_deref());
        }
        if eff_bits.is_none()
            && let Some(ref c) = self.cache
            && let Some(bytes) = c.read_raw(&cache_key)?
            && bytes.len() == total_out * in_features * 2
        {
            let bias = match bias_bytes.as_deref() {
                Some(b) => Some(gpu.buffer_from_bytes(b)?),
                None => None,
            };
            return Ok(PackedLinear {
                out_features: total_out,
                in_features,
                storage: LinearStorage::Bf16(gpu.buffer_from_bytes(&bytes)?),
                bias,
            });
        }

        let (wq, sq) = self.read_f32(&format!("{attn_prefix}.q_proj.weight"))?;
        let (wk, sk) = self.read_f32(&format!("{attn_prefix}.k_proj.weight"))?;
        let (wv, sv) = self.read_f32(&format!("{attn_prefix}.v_proj.weight"))?;
        if sq != [q_dim, in_features] || sk != [kv_dim, in_features] || sv != [kv_dim, in_features]
        {
            return Err(GroovaError::weight(
                &cache_key,
                format!(
                    "QKV weight shapes {sq:?}/{sk:?}/{sv:?} != [{q_dim}/{kv_dim}/{kv_dim}, \
                     {in_features}]"
                ),
            ));
        }
        let mut merged = Vec::with_capacity(total_out * in_features);
        merged.extend_from_slice(&wq);
        merged.extend_from_slice(&wk);
        merged.extend_from_slice(&wv);

        if let Some(b) = eff_bits {
            let q = quantize_f32_affine_g64(&merged, total_out, in_features, b)?;
            if let Some(ref c) = self.cache {
                c.stage_affine(&cache_key, &q);
            }
            PackedLinear::from_quantized_host(gpu, &q, bias_bytes.as_deref())
        } else {
            let bytes = f32_slice_to_bf16_bytes(&merged);
            if let Some(ref c) = self.cache {
                c.stage_bf16(&cache_key, vec![total_out, in_features], bytes.clone());
            }
            let bias = match bias_bytes.as_deref() {
                Some(b) => Some(gpu.buffer_from_bytes(b)?),
                None => None,
            };
            Ok(PackedLinear {
                out_features: total_out,
                in_features,
                storage: LinearStorage::Bf16(gpu.buffer_from_bytes(&bytes)?),
                bias,
            })
        }
    }

    /// Loads and concatenates `(gate_proj, up_proj)` into a single `[2 * intermediate, hidden]`
    /// matrix consumed directly by `SharedBf16Ops::swiglu_split_bf16`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing keys, shape mismatch, or GPU upload error.
    pub fn load_fused_gate_up(
        &self,
        gpu: &GroovaGpu,
        mlp_prefix: &str,
        in_features: usize,
        intermediate: usize,
        bits: Option<u8>,
    ) -> Result<PackedLinear> {
        let total_out = intermediate * 2;
        let cache_key = format!("{mlp_prefix}.fused_gate_up");
        let eff_bits =
            bits.filter(|_| in_features.is_multiple_of(QUANT_GROUP_SIZE) && total_out >= 16);

        if let Some(b) = eff_bits
            && let Some(ref c) = self.cache
            && let Some(q) = c.try_load_affine(&cache_key, total_out, in_features, b)?
        {
            return PackedLinear::from_quantized_host(gpu, &q, None);
        }
        if eff_bits.is_none()
            && let Some(ref c) = self.cache
            && let Some(bytes) = c.read_raw(&cache_key)?
            && bytes.len() == total_out * in_features * 2
        {
            return Ok(PackedLinear {
                out_features: total_out,
                in_features,
                storage: LinearStorage::Bf16(gpu.buffer_from_bytes(&bytes)?),
                bias: None,
            });
        }

        let (wg, sg) = self.read_f32(&format!("{mlp_prefix}.gate_proj.weight"))?;
        let (wu, su) = self.read_f32(&format!("{mlp_prefix}.up_proj.weight"))?;
        if sg != [intermediate, in_features] || su != [intermediate, in_features] {
            return Err(GroovaError::weight(
                &cache_key,
                format!("gate/up shapes {sg:?}/{su:?} != [{intermediate}, {in_features}]"),
            ));
        }
        let mut merged = Vec::with_capacity(total_out * in_features);
        merged.extend_from_slice(&wg);
        merged.extend_from_slice(&wu);

        if let Some(b) = eff_bits {
            let q = quantize_f32_affine_g64(&merged, total_out, in_features, b)?;
            if let Some(ref c) = self.cache {
                c.stage_affine(&cache_key, &q);
            }
            PackedLinear::from_quantized_host(gpu, &q, None)
        } else {
            let bytes = f32_slice_to_bf16_bytes(&merged);
            if let Some(ref c) = self.cache {
                c.stage_bf16(&cache_key, vec![total_out, in_features], bytes.clone());
            }
            Ok(PackedLinear {
                out_features: total_out,
                in_features,
                storage: LinearStorage::Bf16(gpu.buffer_from_bytes(&bytes)?),
                bias: None,
            })
        }
    }

    /// Loads an embedding table `[vocab_size, embed_dim]` in BF16 or affine Q8/Q4.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing key, shape mismatch, or upload failure.
    pub fn load_embedding(
        &self,
        gpu: &GroovaGpu,
        key: &str,
        vocab_size: usize,
        embed_dim: usize,
        bits: Option<u8>,
    ) -> Result<PackedEmbedding> {
        let eff_bits = bits.filter(|_| embed_dim.is_multiple_of(QUANT_GROUP_SIZE));
        if let Some(b) = eff_bits {
            if let Some(ref c) = self.cache
                && let Some(q) = c.try_load_affine(key, vocab_size, embed_dim, b)?
            {
                return Ok(PackedEmbedding {
                    vocab_size,
                    embed_dim,
                    storage: LinearStorage::AffineQuantized {
                        weight: gpu.buffer_from_bytes(&q.weight_u8)?,
                        scales: gpu.buffer_from_bytes(&q.scales_bf16_bytes)?,
                        zeros: gpu.buffer_from_bytes(&q.zeros_bf16_bytes)?,
                        bits: b,
                    },
                });
            }
            let (vals, shape) = self.read_f32(key)?;
            if shape != [vocab_size, embed_dim] {
                return Err(GroovaError::weight(
                    key,
                    format!("expected [{vocab_size}, {embed_dim}], got {shape:?}"),
                ));
            }
            let q = quantize_f32_affine_g64(&vals, vocab_size, embed_dim, b)?;
            if let Some(ref c) = self.cache {
                c.stage_affine(key, &q);
            }
            return Ok(PackedEmbedding {
                vocab_size,
                embed_dim,
                storage: LinearStorage::AffineQuantized {
                    weight: gpu.buffer_from_bytes(&q.weight_u8)?,
                    scales: gpu.buffer_from_bytes(&q.scales_bf16_bytes)?,
                    zeros: gpu.buffer_from_bytes(&q.zeros_bf16_bytes)?,
                    bits: b,
                },
            });
        }

        let (buf, shape) = self.load_bf16_buffer(gpu, key)?;
        if shape != [vocab_size, embed_dim] {
            return Err(GroovaError::weight(
                key,
                format!("expected [{vocab_size}, {embed_dim}], got {shape:?}"),
            ));
        }
        Ok(PackedEmbedding {
            vocab_size,
            embed_dim,
            storage: LinearStorage::Bf16(buf),
        })
    }

    fn load_bias_bf16_bytes(&self, key: &str, expected_len: usize) -> Result<Vec<u8>> {
        if let Some(ref c) = self.cache
            && let Some(bytes) = c.read_raw(key)?
            && bytes.len() == expected_len * 2
        {
            return Ok(bytes);
        }
        let (vals, shape) = self.read_f32(key)?;
        if shape != [expected_len] {
            return Err(GroovaError::weight(
                key,
                format!("expected bias [{expected_len}], got {shape:?}"),
            ));
        }
        let bytes = f32_slice_to_bf16_bytes(&vals);
        if let Some(ref c) = self.cache {
            c.stage_bf16(key, shape, bytes.clone());
        }
        Ok(bytes)
    }
}

//! Pure Apple Metal neural network layers for VoxCPM2 (`clade:DES-418`):
//! - [`MetalLinear`] (BF16 + MLX affine 4/8-bit quantized + runtime LoRA)
//! - [`MetalEmbedding`] (BF16 + MLX affine 4/8-bit quantized)
//! - [`MetalMiniCpmModel`] (MiniCPM-4 with LongRoPE, GQA, pre-allocated KV cache, muP)
//! - [`MetalLocEnc`] (local audio patch encoder)
//! - [`MetalFsq`] (Finite Scalar Quantization bottleneck)
//! - [`MetalLocDiTV2`] & [`MetalUnifiedCfm`] (Local Diffusion Transformer + FP32 Euler CFG-Zero\*)

use std::{
    collections::HashMap,
    f32::consts::FRAC_PI_2,
    sync::{Arc, Mutex},
};

use half::bf16;

use crate::{
    core::{
        config::{CfmConfig, LmConfig, QuantizationConfig},
        error::{Result, VoxCpmError},
    },
    metal_runtime::{
        BufferSlice, CommandBatch, EmbeddingWeight, LinearWeight, LoraWeights, MetalBuffer,
        MetalContext, MetalOps, MetalResidencySet, SafetensorsReader, ScratchArena,
    },
};

/// Sampling hyperparameters for a single [`MetalUnifiedCfm`] Euler ODE pass.
#[derive(Debug, Clone, Copy)]
pub struct CfmSampleOptions {
    /// Number of Euler ODE steps.
    pub n_timesteps: usize,
    /// Number of latent frames per patch.
    pub patch_size: usize,
    /// Initial Gaussian noise temperature.
    pub temperature: f32,
    /// Classifier-Free Guidance scale.
    pub cfg_value: f32,
    /// Whether to enable CFG-Zero* projection scaling and zero-init step.
    pub use_cfg_zero_star: bool,
}

/// Linear layer executing dense BF16 or MLX affine 4/8-bit quantized matmul + optional LoRA.
#[derive(Debug)]
pub struct MetalLinear {
    weight: LinearWeight,
    lora: Option<LoraWeights>,
}

impl MetalLinear {
    /// Loads a dense or MLX affine-quantized linear layer at `prefix`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_features: usize,
        out_features: usize,
        expect_bias: bool,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let weight = LinearWeight::load(
            reader,
            prefix,
            in_features,
            out_features,
            expect_bias,
            default_group_size,
            default_bits,
            ctx,
            residency,
        )?;
        Ok(Self { weight, lora: None })
    }

    /// Input feature dimension.
    #[must_use]
    pub const fn in_features(&self) -> usize {
        self.weight.in_features()
    }

    /// Output feature dimension.
    #[must_use]
    pub const fn out_features(&self) -> usize {
        self.weight.out_features()
    }

    /// Validates that a LoRA adapter's dimensions match this linear layer.
    pub fn validate_lora(&self, name: &str, adapter: &LoraWeights) -> Result<()> {
        if adapter.in_features != self.in_features() || adapter.out_features != self.out_features()
        {
            return Err(VoxCpmError::Weight {
                key: name.to_owned(),
                message: format!(
                    "LoRA adapter shape mismatch: adapter=({}->{}) != layer=({}->{})",
                    adapter.in_features,
                    adapter.out_features,
                    self.in_features(),
                    self.out_features()
                ),
            });
        }
        Ok(())
    }

    /// Attaches or replaces an optional runtime LoRA adapter after verifying dimensions.
    pub fn set_lora(&mut self, adapter: Option<LoraWeights>) -> Result<()> {
        if let Some(ref a) = adapter {
            self.validate_lora("linear", a)?;
        }
        self.lora = adapter;
        Ok(())
    }

    /// Encodes `y[m, N] = x[m, K] @ W^T (+ bias) (+ lora(x))` into `batch`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
    ) -> Result<()> {
        ops.linear(batch, x, &self.weight, y, m)?;
        if let Some(lora) = &self.lora {
            ops.add_lora(batch, arena, x, lora, y, m)?;
        }
        Ok(())
    }
}

/// Token embedding table supporting dense BF16 and MLX affine 4/8-bit quantization.
#[derive(Debug)]
pub struct MetalEmbedding {
    weight: EmbeddingWeight,
}

impl MetalEmbedding {
    /// Loads an embedding table at `prefix`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        vocab_size: usize,
        embed_dim: usize,
        default_group_size: Option<usize>,
        default_bits: Option<usize>,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let weight = EmbeddingWeight::load(
            reader,
            prefix,
            vocab_size,
            embed_dim,
            default_group_size,
            default_bits,
            ctx,
            residency,
        )?;
        Ok(Self { weight })
    }

    /// Encodes embedding lookup `out[seq_len, embed_dim] = table[ids] * scale`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        ids: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        scale: f32,
    ) -> Result<()> {
        ops.embed_lookup(batch, ids, &self.weight, out, seq_len, scale)?;
        Ok(())
    }
}

/// Native Metal BF16 RMSNorm layer.
#[derive(Debug)]
pub struct MetalRmsNorm {
    weight: MetalBuffer,
    dim: usize,
    eps: f32,
}

impl MetalRmsNorm {
    /// Loads `<prefix>.weight` as BF16.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        eps: f32,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let key = format!("{prefix}.weight");
        let (weight, shape) = reader.load_bf16_buffer(&key, ctx, residency)?;
        let dim = *shape
            .last()
            .ok_or_else(|| VoxCpmError::weight(&key, "empty RMSNorm shape"))?;
        Ok(Self { weight, dim, eps })
    }

    /// Encodes per-row RMSNorm for `x[rows, dim] -> y[rows, dim]`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        ops.rmsnorm_bf16(batch, x, &self.weight, y, rows, self.dim, self.eps)?;
        Ok(())
    }
}

/// LongRoPE positional embeddings with precomputed on-device FP32 `cos`/`sin` tables.
#[derive(Debug)]
pub struct MetalLongRoPe {
    inv_freq: Vec<f32>,
    short_factor: Vec<f32>,
    long_factor: Vec<f32>,
    original_max_position_embeddings: usize,
    scaling_factor: f32,
    cos_short: MetalBuffer,
    sin_short: MetalBuffer,
    cached_len: usize,
}

impl MetalLongRoPe {
    /// Precomputed table length covering up to ~10 minutes of 6.25 Hz speech with zero recompute.
    const INITIAL_CACHE_LEN: usize = 4096;

    /// Loads or derives LongRoPE frequencies and precomputes the `(cos, sin)` Metal tables.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let head_dim = config.head_dim();
        let half_dim = head_dim / 2;

        let inv_key = format!("{prefix}.inv_freq");
        let inv_freq = if reader.contains(&inv_key) {
            reader.load_f32_vec(&inv_key)?.0
        } else {
            (0..half_dim)
                .map(|i| 1.0_f32 / config.rope_theta.powf((i as f32) / (half_dim as f32)))
                .collect()
        };

        let sf_key = format!("{prefix}.short_factor");
        let short_factor = if reader.contains(&sf_key) {
            reader.load_f32_vec(&sf_key)?.0
        } else {
            config
                .rope_scaling
                .as_ref()
                .filter(|r| !r.short_factor.is_empty())
                .map_or_else(|| vec![1.0; half_dim], |r| r.short_factor.clone())
        };

        let lf_key = format!("{prefix}.long_factor");
        let long_factor = if reader.contains(&lf_key) {
            reader.load_f32_vec(&lf_key)?.0
        } else {
            config
                .rope_scaling
                .as_ref()
                .filter(|r| !r.long_factor.is_empty())
                .map_or_else(|| vec![1.0; half_dim], |r| r.long_factor.clone())
        };

        if inv_freq.len() != half_dim
            || short_factor.len() != half_dim
            || long_factor.len() != half_dim
        {
            return Err(VoxCpmError::Config(format!(
                "LongRoPE factor length mismatch at '{prefix}': expected {half_dim}, got \
                 inv_freq={}, short_factor={}, long_factor={}",
                inv_freq.len(),
                short_factor.len(),
                long_factor.len()
            )));
        }

        let orig_max = config.original_max_position_embeddings().max(2);
        let scale = (config.max_position_embeddings as f64) / (orig_max as f64);
        let scaling_factor = (1.0 + scale.max(1.0).ln() / (orig_max as f64).ln()).sqrt() as f32;

        let cached_len = Self::INITIAL_CACHE_LEN.min(orig_max);
        let (cos_vals, sin_vals) =
            compute_cos_sin_cpu(0, cached_len, &inv_freq, &short_factor, scaling_factor);
        let cos_short = ctx.buffer_from_slice(&cos_vals)?;
        let sin_short = ctx.buffer_from_slice(&sin_vals)?;
        if let Some(res) = residency {
            res.add_buffer(&cos_short);
            res.add_buffer(&sin_short);
        }

        Ok(Self {
            inv_freq,
            short_factor,
            long_factor,
            original_max_position_embeddings: orig_max,
            scaling_factor,
            cos_short,
            sin_short,
            cached_len,
        })
    }

    /// Returns borrowed or freshly computed `(cos_buf, sin_buf, effective_offset)` covering
    /// positions `offset..offset + seq_len`.
    fn tables_for(
        &self,
        ctx: &MetalContext,
        offset: usize,
        seq_len: usize,
    ) -> Result<RopeTables<'_>> {
        let end = offset
            .checked_add(seq_len)
            .ok_or_else(|| VoxCpmError::InvalidInput("sequence offset overflow".into()))?;
        if end <= self.cached_len {
            Ok(RopeTables::Borrowed {
                cos: &self.cos_short,
                sin: &self.sin_short,
                pos_offset: offset,
            })
        } else {
            let factors = if end > self.original_max_position_embeddings {
                &self.long_factor
            } else {
                &self.short_factor
            };
            let (cos_v, sin_v) = compute_cos_sin_cpu(
                offset,
                seq_len,
                &self.inv_freq,
                factors,
                self.scaling_factor,
            );
            Ok(RopeTables::Owned {
                cos: ctx.buffer_from_slice(&cos_v)?,
                sin: ctx.buffer_from_slice(&sin_v)?,
                pos_offset: 0,
            })
        }
    }
}

enum RopeTables<'a> {
    Borrowed {
        cos: &'a MetalBuffer,
        sin: &'a MetalBuffer,
        pos_offset: usize,
    },
    Owned {
        cos: MetalBuffer,
        sin: MetalBuffer,
        pos_offset: usize,
    },
}

impl RopeTables<'_> {
    fn refs(&self) -> (&MetalBuffer, &MetalBuffer, usize) {
        match self {
            Self::Borrowed {
                cos,
                sin,
                pos_offset,
            } => (cos, sin, *pos_offset),
            Self::Owned {
                cos,
                sin,
                pos_offset,
            } => (cos, sin, *pos_offset),
        }
    }
}

fn compute_cos_sin_cpu(
    offset: usize,
    seq_len: usize,
    inv_freq: &[f32],
    factors: &[f32],
    scaling_factor: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half_d = inv_freq.len();
    let head_dim = half_d * 2;
    let inv_f: Vec<f32> = inv_freq
        .iter()
        .zip(factors.iter())
        .map(|(&f, &fac)| f / fac)
        .collect();
    let mut cos = vec![0.0_f32; seq_len * head_dim];
    let mut sin = vec![0.0_f32; seq_len * head_dim];
    for l in 0..seq_len {
        let pos = (offset + l) as f32;
        let row = l * head_dim;
        for d in 0..half_d {
            let angle = pos * inv_f[d];
            let c = angle.cos() * scaling_factor;
            let s = angle.sin() * scaling_factor;
            cos[row + d] = c;
            cos[row + d + half_d] = c;
            sin[row + d] = s;
            sin[row + d + half_d] = s;
        }
    }
    (cos, sin)
}

/// Pre-allocated, growable per-layer KV cache stored in `[max_seq, H_kv, D]` BF16 layout.
#[derive(Debug)]
pub struct MetalLayerKvCache {
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    kv_stride: usize,
    capacity: usize,
    len: usize,
}

impl MetalLayerKvCache {
    fn new(ctx: &MetalContext, initial_cap: usize, kv_stride: usize) -> Result<Self> {
        let cap = initial_cap.max(64);
        let bytes = cap
            .checked_mul(kv_stride)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| VoxCpmError::Config("KV cache byte size overflow".into()))?;
        Ok(Self {
            k_buf: ctx.alloc_buffer(bytes)?,
            v_buf: ctx.alloc_buffer(bytes)?,
            kv_stride,
            capacity: cap,
            len: 0,
        })
    }

    /// Ensures the cache has room for at least `needed_len` tokens, growing geometrically if
    /// required (must be called outside an active GPU command buffer referencing old buffers).
    fn ensure_capacity(&mut self, ctx: &MetalContext, needed_len: usize) -> Result<()> {
        if needed_len <= self.capacity {
            return Ok(());
        }
        let mut new_cap = self.capacity;
        while new_cap < needed_len {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or_else(|| VoxCpmError::InvalidInput("KV cache capacity overflow".into()))?;
        }
        let new_bytes = new_cap
            .checked_mul(self.kv_stride)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| VoxCpmError::InvalidInput("KV cache byte overflow".into()))?;
        let mut new_k = ctx.alloc_buffer(new_bytes)?;
        let mut new_v = ctx.alloc_buffer(new_bytes)?;
        let used_bytes = self.len * self.kv_stride * 2;
        if used_bytes > 0 {
            new_k.copy_from(0, &self.k_buf, 0, used_bytes)?;
            new_v.copy_from(0, &self.v_buf, 0, used_bytes)?;
        }
        self.k_buf = new_k;
        self.v_buf = new_v;
        self.capacity = new_cap;
        Ok(())
    }

    /// Current cached sequence length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Collection of per-layer pre-allocated KV caches for a [`MetalMiniCpmModel`].
#[derive(Debug)]
pub struct MetalModelKvCache {
    layers: Vec<MetalLayerKvCache>,
    pos_dev: MetalBuffer,
    kv_len_dev: MetalBuffer,
    devpos_ready: Option<(usize, usize)>,
}

impl MetalModelKvCache {
    /// Allocates pre-sized KV caches for `num_layers` layers.
    pub fn new(
        ctx: &MetalContext,
        num_layers: usize,
        initial_cap: usize,
        kv_stride: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(MetalLayerKvCache::new(ctx, initial_cap, kv_stride)?);
        }
        let pos_dev = ctx.alloc_buffer(4)?;
        let kv_len_dev = ctx.alloc_buffer(4)?;
        Ok(Self {
            layers,
            pos_dev,
            kv_len_dev,
            devpos_ready: None,
        })
    }

    /// Writes `(offset, offset + seq_len)` into device buffers before beginning a command batch so
    /// single-token decode kernels read positions from GPU memory with zero scalar param updates.
    pub fn prepare_devpos(&mut self, seq_len: usize) -> Result<()> {
        let off = self.offset();
        let next = off
            .checked_add(seq_len)
            .ok_or_else(|| VoxCpmError::InvalidInput("KV cache offset overflow".into()))?;
        self.pos_dev.write_slice(0, &[off as u32])?;
        self.kv_len_dev.write_slice(0, &[next as u32])?;
        self.devpos_ready = Some((off, seq_len));
        Ok(())
    }

    /// Current cached token offset.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.layers.first().map_or(0, MetalLayerKvCache::len)
    }

    /// Ensures every layer has room for `needed_len` tokens before encoding a new batch.
    pub fn ensure_capacity(&mut self, ctx: &MetalContext, needed_len: usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.ensure_capacity(ctx, needed_len)?;
        }
        Ok(())
    }

    /// Current allocated token capacity across layers.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.layers.first().map_or(0, |l| l.capacity)
    }

    /// Explicitly sets logical sequence lengths across all layers (keeping host metadata
    /// idempotent across CUDA Graph capture, replay, and fallback).
    pub fn set_len(&mut self, new_len: usize) {
        let changed = self.layers.first().is_some_and(|l| l.len != new_len);
        for layer in &mut self.layers {
            layer.len = new_len;
        }
        if changed {
            self.devpos_ready = None;
        }
    }

    /// Resets logical sequence lengths to 0 without deallocating GPU buffers.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.len = 0;
        }
        self.devpos_ready = None;
    }
}

/// Grouped-query self-attention executing in row-major `[B, L, H, D]` layout (zero transposes).
#[derive(Debug)]
struct MetalAttention {
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    scale: f32,
    qkv_weight: LinearWeight,
    q_lora: Option<LoraWeights>,
    k_lora: Option<LoraWeights>,
    v_lora: Option<LoraWeights>,
    o_proj: MetalLinear,
}

impl MetalAttention {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let head_dim = config.head_dim();
        let q_out = config.num_attention_heads * head_dim;
        let kv_out = config.num_key_value_heads * head_dim;
        let gs = quant.map(|q| q.group_size as usize);
        let bits = quant.map(|q| q.bits as usize);

        let q_key = format!("{prefix}.q_proj");
        let k_key = format!("{prefix}.k_proj");
        let v_key = format!("{prefix}.v_proj");
        let qkv_weight = LinearWeight::load_fused(
            reader,
            &[(&q_key, q_out), (&k_key, kv_out), (&v_key, kv_out)],
            config.hidden_size,
            false,
            gs,
            bits,
            ctx,
            residency.as_deref_mut(),
        )?;
        let o_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.o_proj"),
            q_out,
            config.hidden_size,
            false,
            gs,
            bits,
            ctx,
            residency,
        )?;
        Ok(Self {
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim,
            hidden_size: config.hidden_size,
            scale: 1.0 / (head_dim as f32).sqrt(),
            qkv_weight,
            q_lora: None,
            k_lora: None,
            v_lora: None,
            o_proj,
        })
    }

    fn has_qkv_lora(&self) -> bool {
        self.q_lora.is_some() || self.k_lora.is_some() || self.v_lora.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_causal(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        rope: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        devpos: Option<(&MetalBuffer, &MetalBuffer)>,
        cache: &mut MetalLayerKvCache,
    ) -> Result<()> {
        let mark = arena.mark();
        let q_stride = self.num_heads * self.head_dim;
        let kv_stride = self.num_kv_heads * self.head_dim;
        let qkv_stride = q_stride + 2 * kv_stride;

        let qkv_bytes = seq_len * qkv_stride * 2;
        let q_bytes = seq_len * q_stride * 2;
        let qkv_slice = arena.alloc_slice(qkv_bytes)?;
        let q_slice = arena.alloc_slice(q_bytes)?;
        let attn_slice = arena.alloc_slice(q_bytes)?;

        ops.linear(batch, x, &self.qkv_weight, qkv_slice, seq_len)?;

        let prev_len = cache.len;
        let use_devpos = devpos.is_some()
            && !self.has_qkv_lora()
            && rope.is_none_or(|(_, _, pos_off)| pos_off == prev_len);

        if let (true, Some((pos_dev, kv_len_dev))) = (use_devpos, devpos) {
            // Graph-invariant decode path: reads `pos` and `kv_len` from device buffers so CUDA
            // Graph replay incurs ZERO `cuGraphExecKernelNodeSetParams` calls.
            ops.split_qkv_rope_devpos_bf16(
                batch,
                qkv_slice,
                q_slice,
                cache.k_buf.as_slice(),
                cache.v_buf.as_slice(),
                rope.map(|(c, s, _)| (c, s)),
                pos_dev,
                1,
                seq_len,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )?;
            cache.len = prev_len + seq_len;
            ops.sdpa_causal_gqa_devlen_bf16(
                batch,
                q_slice,
                &cache.k_buf,
                &cache.v_buf,
                attn_slice,
                kv_len_dev,
                pos_dev,
                seq_len,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.scale,
            )?;
        } else {
            if !self.has_qkv_lora() {
                ops.split_qkv_rope_bf16(
                    batch,
                    qkv_slice,
                    q_slice,
                    cache.k_buf.as_slice(),
                    cache.v_buf.as_slice(),
                    rope,
                    1,
                    seq_len,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    prev_len,
                )?;
            } else {
                let kv_bytes = seq_len * kv_stride * 2;
                let k_slice = arena.alloc_slice(kv_bytes)?;
                let v_slice = arena.alloc_slice(kv_bytes)?;
                ops.split_qkv_rope_bf16(
                    batch,
                    qkv_slice,
                    q_slice,
                    k_slice,
                    v_slice,
                    None,
                    1,
                    seq_len,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    0,
                )?;
                if let Some(lora) = &self.q_lora {
                    ops.add_lora(batch, arena, x, lora, q_slice, seq_len)?;
                }
                if let Some(lora) = &self.k_lora {
                    ops.add_lora(batch, arena, x, lora, k_slice, seq_len)?;
                }
                if let Some(lora) = &self.v_lora {
                    ops.add_lora(batch, arena, x, lora, v_slice, seq_len)?;
                }
                if let Some((cos, sin, pos_off)) = rope {
                    ops.apply_rope_bf16(
                        batch,
                        q_slice,
                        cos,
                        sin,
                        1,
                        seq_len,
                        self.num_heads,
                        self.head_dim,
                        pos_off,
                    )?;
                    ops.apply_rope_bf16(
                        batch,
                        k_slice,
                        cos,
                        sin,
                        1,
                        seq_len,
                        self.num_kv_heads,
                        self.head_dim,
                        pos_off,
                    )?;
                }
                ops.kv_cache_write_bf16(
                    batch,
                    k_slice,
                    v_slice,
                    &cache.k_buf,
                    &cache.v_buf,
                    seq_len,
                    kv_stride,
                    prev_len,
                )?;
            }
            cache.len = prev_len + seq_len;

            ops.sdpa_causal_gqa_bf16(
                batch,
                q_slice,
                &cache.k_buf,
                &cache.v_buf,
                attn_slice,
                seq_len,
                cache.len,
                prev_len,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.scale,
            )?;
        }

        self.o_proj
            .forward(ops, batch, arena, attn_slice, out, seq_len)?;
        arena.restore(mark);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_bidirectional(
        &self,
        ops: &MetalOps,
        batch_enc: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        batch_size: usize,
        seq_len: usize,
        rope: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = batch_size * seq_len;
        let q_stride = self.num_heads * self.head_dim;
        let kv_stride = self.num_kv_heads * self.head_dim;
        let qkv_stride = q_stride + 2 * kv_stride;

        let qkv_bytes = rows * qkv_stride * 2;
        let q_bytes = rows * q_stride * 2;
        let kv_bytes = rows * kv_stride * 2;
        let qkv_slice = arena.alloc_slice(qkv_bytes)?;
        let q_slice = arena.alloc_slice(q_bytes)?;
        let k_slice = arena.alloc_slice(kv_bytes)?;
        let v_slice = arena.alloc_slice(kv_bytes)?;
        let attn_slice = arena.alloc_slice(q_bytes)?;

        ops.linear(batch_enc, x, &self.qkv_weight, qkv_slice, rows)?;

        if !self.has_qkv_lora() {
            ops.split_qkv_rope_bf16(
                batch_enc,
                qkv_slice,
                q_slice,
                k_slice,
                v_slice,
                rope,
                batch_size,
                seq_len,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                0,
            )?;
        } else {
            ops.split_qkv_rope_bf16(
                batch_enc,
                qkv_slice,
                q_slice,
                k_slice,
                v_slice,
                None,
                batch_size,
                seq_len,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                0,
            )?;
            if let Some(lora) = &self.q_lora {
                ops.add_lora(batch_enc, arena, x, lora, q_slice, rows)?;
            }
            if let Some(lora) = &self.k_lora {
                ops.add_lora(batch_enc, arena, x, lora, k_slice, rows)?;
            }
            if let Some(lora) = &self.v_lora {
                ops.add_lora(batch_enc, arena, x, lora, v_slice, rows)?;
            }
            if let Some((cos, sin, pos_off)) = rope {
                ops.apply_rope_bf16(
                    batch_enc,
                    q_slice,
                    cos,
                    sin,
                    batch_size,
                    seq_len,
                    self.num_heads,
                    self.head_dim,
                    pos_off,
                )?;
                ops.apply_rope_bf16(
                    batch_enc,
                    k_slice,
                    cos,
                    sin,
                    batch_size,
                    seq_len,
                    self.num_kv_heads,
                    self.head_dim,
                    pos_off,
                )?;
            }
        }

        ops.sdpa_full_bf16(
            batch_enc,
            q_slice,
            k_slice,
            v_slice,
            attn_slice,
            batch_size,
            seq_len,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.scale,
        )?;

        self.o_proj
            .forward(ops, batch_enc, arena, attn_slice, out, rows)?;
        arena.restore(mark);
        Ok(())
    }

    fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        let mut matched = 0;
        let q_out = self.num_heads * self.head_dim;
        let kv_out = self.num_kv_heads * self.head_dim;
        for (name, out_f) in [("q_proj", q_out), ("k_proj", kv_out), ("v_proj", kv_out)] {
            let key = format!("{prefix}.{name}");
            if let Some(a) = adapters.get(&key) {
                if a.in_features != self.hidden_size || a.out_features != out_f {
                    return Err(VoxCpmError::Weight {
                        key,
                        message: format!(
                            "LoRA adapter shape mismatch: adapter=({}->{}) != layer=({}->{})",
                            a.in_features, a.out_features, self.hidden_size, out_f
                        ),
                    });
                }
                matched += 1;
            }
        }
        let o_key = format!("{prefix}.o_proj");
        if let Some(a) = adapters.get(&o_key) {
            self.o_proj.validate_lora(&o_key, a)?;
            matched += 1;
        }
        Ok(matched)
    }

    fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        let mut applied = 0;
        if let Some(a) = adapters.remove(&format!("{prefix}.q_proj")) {
            self.q_lora = Some(a);
            applied += 1;
        }
        if let Some(a) = adapters.remove(&format!("{prefix}.k_proj")) {
            self.k_lora = Some(a);
            applied += 1;
        }
        if let Some(a) = adapters.remove(&format!("{prefix}.v_proj")) {
            self.v_lora = Some(a);
            applied += 1;
        }
        if let Some(a) = adapters.remove(&format!("{prefix}.o_proj")) {
            self.o_proj.set_lora(Some(a))?;
            applied += 1;
        }
        Ok(applied)
    }

    fn clear_lora(&mut self) {
        self.q_lora = None;
        self.k_lora = None;
        self.v_lora = None;
        let _ = self.o_proj.set_lora(None);
    }
}

/// SwiGLU feed-forward block.
#[derive(Debug)]
struct MetalMlp {
    gate_up_weight: LinearWeight,
    gate_lora: Option<LoraWeights>,
    up_lora: Option<LoraWeights>,
    down_proj: MetalLinear,
    hidden_size: usize,
    intermediate_size: usize,
}

impl MetalMlp {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let gs = quant.map(|q| q.group_size as usize);
        let bits = quant.map(|q| q.bits as usize);
        let gate_key = format!("{prefix}.gate_proj");
        let up_key = format!("{prefix}.up_proj");
        let gate_up_weight = LinearWeight::load_fused(
            reader,
            &[
                (&gate_key, config.intermediate_size),
                (&up_key, config.intermediate_size),
            ],
            config.hidden_size,
            false,
            gs,
            bits,
            ctx,
            residency.as_deref_mut(),
        )?;
        let down_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.down_proj"),
            config.intermediate_size,
            config.hidden_size,
            false,
            gs,
            bits,
            ctx,
            residency,
        )?;
        Ok(Self {
            gate_up_weight,
            gate_lora: None,
            up_lora: None,
            down_proj,
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
        })
    }

    fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let inter_bytes = rows * self.intermediate_size * 2;
        let gate_up = arena.alloc_slice(inter_bytes * 2)?;
        let act = arena.alloc_slice(inter_bytes)?;

        ops.linear(batch, x, &self.gate_up_weight, gate_up, rows)?;

        if self.gate_lora.is_none() && self.up_lora.is_none() {
            ops.swiglu_split_bf16(batch, gate_up, act, rows, self.intermediate_size)?;
        } else {
            let gate = arena.alloc_slice(inter_bytes)?;
            let up = arena.alloc_slice(inter_bytes)?;
            ops.slice_seq_tail_bf16(batch, gate_up, gate, rows, 2, 0, 1, self.intermediate_size)?;
            ops.slice_seq_tail_bf16(batch, gate_up, up, rows, 2, 1, 1, self.intermediate_size)?;
            if let Some(lora) = &self.gate_lora {
                ops.add_lora(batch, arena, x, lora, gate, rows)?;
            }
            if let Some(lora) = &self.up_lora {
                ops.add_lora(batch, arena, x, lora, up, rows)?;
            }
            ops.swiglu_bf16(batch, gate, up, act, rows * self.intermediate_size)?;
        }

        self.down_proj.forward(ops, batch, arena, act, out, rows)?;
        arena.restore(mark);
        Ok(())
    }

    fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        let mut matched = 0;
        for name in ["gate_proj", "up_proj"] {
            let key = format!("{prefix}.{name}");
            if let Some(a) = adapters.get(&key) {
                if a.in_features != self.hidden_size || a.out_features != self.intermediate_size {
                    return Err(VoxCpmError::Weight {
                        key,
                        message: format!(
                            "LoRA adapter shape mismatch: adapter=({}->{}) != layer=({}->{})",
                            a.in_features, a.out_features, self.hidden_size, self.intermediate_size
                        ),
                    });
                }
                matched += 1;
            }
        }
        let down_key = format!("{prefix}.down_proj");
        if let Some(a) = adapters.get(&down_key) {
            self.down_proj.validate_lora(&down_key, a)?;
            matched += 1;
        }
        Ok(matched)
    }

    fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        let mut applied = 0;
        if let Some(a) = adapters.remove(&format!("{prefix}.gate_proj")) {
            self.gate_lora = Some(a);
            applied += 1;
        }
        if let Some(a) = adapters.remove(&format!("{prefix}.up_proj")) {
            self.up_lora = Some(a);
            applied += 1;
        }
        if let Some(a) = adapters.remove(&format!("{prefix}.down_proj")) {
            self.down_proj.set_lora(Some(a))?;
            applied += 1;
        }
        Ok(applied)
    }

    fn clear_lora(&mut self) {
        self.gate_lora = None;
        self.up_lora = None;
        let _ = self.down_proj.set_lora(None);
    }
}

/// Single MiniCPM-4 transformer decoder layer.
#[derive(Debug)]
struct MetalMiniCpmLayer {
    self_attn: MetalAttention,
    mlp: MetalMlp,
    input_layernorm: MetalRmsNorm,
    post_attention_layernorm: MetalRmsNorm,
    residual_scale: f32,
    hidden_size: usize,
}

impl MetalMiniCpmLayer {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let self_attn = MetalAttention::load(
            reader,
            &format!("{prefix}.self_attn"),
            config,
            quant,
            ctx,
            residency.as_deref_mut(),
        )?;
        let mlp = MetalMlp::load(
            reader,
            &format!("{prefix}.mlp"),
            config,
            quant,
            ctx,
            residency.as_deref_mut(),
        )?;
        let input_layernorm = MetalRmsNorm::load(
            reader,
            &format!("{prefix}.input_layernorm"),
            config.rms_norm_eps,
            ctx,
            residency.as_deref_mut(),
        )?;
        let post_attention_layernorm = MetalRmsNorm::load(
            reader,
            &format!("{prefix}.post_attention_layernorm"),
            config.rms_norm_eps,
            ctx,
            residency,
        )?;
        let residual_scale = if config.use_mup {
            config.scale_depth / (config.num_hidden_layers as f32).sqrt()
        } else {
            1.0
        };
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            residual_scale,
            hidden_size: config.hidden_size,
        })
    }

    /// Runs one causal layer using pre-normalized input `norm_in`, writing updated residual into
    /// `out` and fused post-MLP normalized output for `next_norm` into `next_norm_out`.
    #[allow(clippy::too_many_arguments)]
    fn forward_causal_fused(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        norm_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        next_norm: &MetalRmsNorm,
        next_norm_out: BufferSlice<'_>,
        seq_len: usize,
        rope: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        devpos: Option<(&MetalBuffer, &MetalBuffer)>,
        cache: &mut MetalLayerKvCache,
    ) -> Result<()> {
        let mark = arena.mark();
        let bytes = seq_len * self.hidden_size * 2;
        let sub_buf = arena.alloc_slice(bytes)?;

        self.self_attn.forward_causal(
            ops, batch, arena, norm_in, sub_buf, seq_len, rope, devpos, cache,
        )?;
        ops.add_rmsnorm_bf16(
            batch,
            x,
            sub_buf,
            &self.post_attention_layernorm.weight,
            out,
            norm_in,
            self.residual_scale,
            seq_len,
            self.hidden_size,
            self.post_attention_layernorm.eps,
        )?;
        self.mlp
            .forward(ops, batch, arena, norm_in, sub_buf, seq_len)?;
        ops.add_rmsnorm_bf16(
            batch,
            out,
            sub_buf,
            &next_norm.weight,
            out,
            next_norm_out,
            self.residual_scale,
            seq_len,
            self.hidden_size,
            next_norm.eps,
        )?;

        arena.restore(mark);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_bidirectional_fused(
        &self,
        ops: &MetalOps,
        batch_enc: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        norm_in: BufferSlice<'_>,
        out: BufferSlice<'_>,
        next_norm: &MetalRmsNorm,
        next_norm_out: BufferSlice<'_>,
        batch_size: usize,
        seq_len: usize,
        rope: Option<(&MetalBuffer, &MetalBuffer, usize)>,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = batch_size * seq_len;
        let bytes = rows * self.hidden_size * 2;
        let sub_buf = arena.alloc_slice(bytes)?;

        self.self_attn.forward_bidirectional(
            ops, batch_enc, arena, norm_in, sub_buf, batch_size, seq_len, rope,
        )?;
        ops.add_rmsnorm_bf16(
            batch_enc,
            x,
            sub_buf,
            &self.post_attention_layernorm.weight,
            out,
            norm_in,
            self.residual_scale,
            rows,
            self.hidden_size,
            self.post_attention_layernorm.eps,
        )?;
        self.mlp
            .forward(ops, batch_enc, arena, norm_in, sub_buf, rows)?;
        ops.add_rmsnorm_bf16(
            batch_enc,
            out,
            sub_buf,
            &next_norm.weight,
            out,
            next_norm_out,
            self.residual_scale,
            rows,
            self.hidden_size,
            next_norm.eps,
        )?;

        arena.restore(mark);
        Ok(())
    }

    fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        Ok(self
            .self_attn
            .validate_lora(&format!("{prefix}.self_attn"), adapters)?
            + self.mlp.validate_lora(&format!("{prefix}.mlp"), adapters)?)
    }

    fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        Ok(self
            .self_attn
            .apply_lora(&format!("{prefix}.self_attn"), adapters)?
            + self.mlp.apply_lora(&format!("{prefix}.mlp"), adapters)?)
    }

    fn clear_lora(&mut self) {
        self.self_attn.clear_lora();
        self.mlp.clear_lora();
    }
}

/// Pure Metal MiniCPM-4 transformer stack reused by `base_lm`, `residual_lm`, `LocEnc`, and
/// `LocDiT`.
#[derive(Debug)]
pub struct MetalMiniCpmModel {
    embed_tokens: Option<MetalEmbedding>,
    layers: Vec<MetalMiniCpmLayer>,
    norm: MetalRmsNorm,
    rope: Option<MetalLongRoPe>,
    hidden_size: usize,
    kv_stride: usize,
}

impl MetalMiniCpmModel {
    /// Loads a `MetalMiniCpmModel` at `prefix`.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        quant: Option<&QuantizationConfig>,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let embed_tokens = if config.vocab_size > 0 {
            Some(MetalEmbedding::load(
                reader,
                &format!("{prefix}.embed_tokens"),
                config.vocab_size,
                config.hidden_size,
                quant.map(|q| q.group_size as usize),
                quant.map(|q| q.bits as usize),
                ctx,
                residency.as_deref_mut(),
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(MetalMiniCpmLayer::load(
                reader,
                &format!("{prefix}.layers.{i}"),
                config,
                quant,
                ctx,
                residency.as_deref_mut(),
            )?);
        }

        let norm = MetalRmsNorm::load(
            reader,
            &format!("{prefix}.norm"),
            config.rms_norm_eps,
            ctx,
            residency.as_deref_mut(),
        )?;
        let rope = if config.no_rope {
            None
        } else {
            Some(MetalLongRoPe::load(
                reader,
                &format!("{prefix}.rope"),
                config,
                ctx,
                residency,
            )?)
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            rope,
            hidden_size: config.hidden_size,
            kv_stride: config.num_key_value_heads * config.head_dim(),
        })
    }

    /// Number of transformer layers.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Hidden width.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Precomputed RoPE table length (`usize::MAX` when RoPE is disabled); steps strictly within
    /// this bound never allocate temporary RoPE buffers.
    #[must_use]
    pub fn rope_cached_len(&self) -> usize {
        self.rope.as_ref().map_or(usize::MAX, |r| r.cached_len)
    }

    /// Returns `true` if any layer currently has LoRA weights attached.
    #[must_use]
    pub fn has_lora(&self) -> bool {
        self.layers.iter().any(|l| {
            l.self_attn.has_qkv_lora()
                || l.self_attn.o_proj.lora.is_some()
                || l.mlp.gate_lora.is_some()
                || l.mlp.up_lora.is_some()
                || l.mlp.down_proj.lora.is_some()
        })
    }

    /// Creates a pre-allocated KV cache for this stack.
    pub fn new_cache(&self, ctx: &MetalContext, initial_cap: usize) -> Result<MetalModelKvCache> {
        MetalModelKvCache::new(ctx, self.layers.len(), initial_cap, self.kv_stride)
    }

    /// Looks up token embeddings into `out[seq_len, hidden_size]`.
    pub fn embed_tokens(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        ids: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        scale: f32,
    ) -> Result<()> {
        let embed = self.embed_tokens.as_ref().ok_or_else(|| {
            VoxCpmError::Config("embed_tokens called on vocab_size=0 model".into())
        })?;
        embed.forward(ops, batch, ids, out, seq_len, scale)
    }

    /// Encodes a causal forward pass (`B == 1`) with KV cache, reading `inputs_embeds[seq_len, H]`
    /// and writing final normalized hidden states into `out[seq_len, H]`.
    ///
    /// Note: callers must ensure `cache.ensure_capacity(ctx, cache.offset() + seq_len)` was called
    /// BEFORE beginning `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_causal(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        inputs_embeds: BufferSlice<'_>,
        out: BufferSlice<'_>,
        seq_len: usize,
        cache: &mut MetalModelKvCache,
        owned_rope_keepalive: &mut Vec<MetalBuffer>,
    ) -> Result<()> {
        let offset = cache.offset();
        let use_devpos = cache.devpos_ready.take() == Some((offset, seq_len));
        let rope_tables = match &self.rope {
            Some(rope) => Some(rope.tables_for(ops.ctx(), offset, seq_len)?),
            None => None,
        };
        let rope_ref = rope_tables.as_ref().map(RopeTables::refs);
        let devpos_ref = use_devpos.then_some((&cache.pos_dev, &cache.kv_len_dev));

        let mark = arena.mark();
        if self.layers.is_empty() {
            self.norm.forward(ops, batch, inputs_embeds, out, seq_len)?;
        } else {
            let h_bytes = seq_len * self.hidden_size * 2;
            let h_slice = arena.alloc_slice(h_bytes)?;
            let norm_slice = arena.alloc_slice(h_bytes)?;

            self.layers[0].input_layernorm.forward(
                ops,
                batch,
                inputs_embeds,
                norm_slice,
                seq_len,
            )?;

            let last_idx = self.layers.len() - 1;
            for (idx, layer) in self.layers.iter().enumerate() {
                let layer_in = if idx == 0 { inputs_embeds } else { h_slice };
                let layer_cache = cache.layers.get_mut(idx).ok_or_else(|| {
                    VoxCpmError::Config(format!("KV cache missing layer index {idx}"))
                })?;
                let (next_norm, next_norm_out) = if idx < last_idx {
                    (&self.layers[idx + 1].input_layernorm, norm_slice)
                } else {
                    (&self.norm, out)
                };
                layer.forward_causal_fused(
                    ops,
                    batch,
                    arena,
                    layer_in,
                    norm_slice,
                    h_slice,
                    next_norm,
                    next_norm_out,
                    seq_len,
                    rope_ref,
                    devpos_ref,
                    layer_cache,
                )?;
            }
        }
        arena.restore(mark);

        if let Some(RopeTables::Owned { cos, sin, .. }) = rope_tables {
            owned_rope_keepalive.push(cos);
            owned_rope_keepalive.push(sin);
        }
        Ok(())
    }

    /// Encodes a non-causal bidirectional forward pass for batched `[batch_size, seq_len, H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bidirectional(
        &self,
        ops: &MetalOps,
        batch_enc: &CommandBatch,
        arena: &ScratchArena,
        inputs_embeds: BufferSlice<'_>,
        out: BufferSlice<'_>,
        batch_size: usize,
        seq_len: usize,
        owned_rope_keepalive: &mut Vec<MetalBuffer>,
    ) -> Result<()> {
        let rope_tables = match &self.rope {
            Some(rope) => Some(rope.tables_for(ops.ctx(), 0, seq_len)?),
            None => None,
        };
        let rope_ref = rope_tables.as_ref().map(RopeTables::refs);

        let mark = arena.mark();
        let rows = batch_size * seq_len;
        if self.layers.is_empty() {
            self.norm
                .forward(ops, batch_enc, inputs_embeds, out, rows)?;
        } else {
            let h_bytes = rows * self.hidden_size * 2;
            let h_slice = arena.alloc_slice(h_bytes)?;
            let norm_slice = arena.alloc_slice(h_bytes)?;

            self.layers[0].input_layernorm.forward(
                ops,
                batch_enc,
                inputs_embeds,
                norm_slice,
                rows,
            )?;

            let last_idx = self.layers.len() - 1;
            for (idx, layer) in self.layers.iter().enumerate() {
                let layer_in = if idx == 0 { inputs_embeds } else { h_slice };
                let (next_norm, next_norm_out) = if idx < last_idx {
                    (&self.layers[idx + 1].input_layernorm, norm_slice)
                } else {
                    (&self.norm, out)
                };
                layer.forward_bidirectional_fused(
                    ops,
                    batch_enc,
                    arena,
                    layer_in,
                    norm_slice,
                    h_slice,
                    next_norm,
                    next_norm_out,
                    batch_size,
                    seq_len,
                    rope_ref,
                )?;
            }
        }
        arena.restore(mark);
        if let Some(RopeTables::Owned { cos, sin, .. }) = rope_tables {
            owned_rope_keepalive.push(cos);
            owned_rope_keepalive.push(sin);
        }
        Ok(())
    }

    /// Validates all matching LoRA adapters keyed under `<prefix>.layers.<idx>.<subpath>` without
    /// mutating the model.
    pub fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        let mut matched = 0;
        for (idx, layer) in self.layers.iter().enumerate() {
            matched += layer.validate_lora(&format!("{prefix}.layers.{idx}"), adapters)?;
        }
        Ok(matched)
    }

    /// Attaches matching LoRA adapters keyed under `<prefix>.layers.<idx>.<subpath>`.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        let mut applied = 0;
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            applied += layer.apply_lora(&format!("{prefix}.layers.{idx}"), adapters)?;
        }
        Ok(applied)
    }

    /// Removes all attached LoRA adapters.
    pub fn clear_lora(&mut self) {
        for layer in &mut self.layers {
            layer.clear_lora();
        }
    }
}

/// Pure Metal local audio patch encoder (`LocEnc`).
#[derive(Debug)]
pub struct MetalLocEnc {
    special_token: MetalBuffer,
    in_proj: MetalLinear,
    encoder: MetalMiniCpmModel,
    hidden_size: usize,
}

impl MetalLocEnc {
    /// Loads `feat_encoder` weights at `prefix`.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        input_dim: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let (special_token, _) = reader.load_bf16_buffer(
            &format!("{prefix}.special_token"),
            ctx,
            residency.as_deref_mut(),
        )?;
        let in_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.in_proj"),
            input_dim,
            config.hidden_size,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let encoder = MetalMiniCpmModel::load(
            reader,
            &format!("{prefix}.encoder"),
            config,
            None,
            ctx,
            residency,
        )?;
        Ok(Self {
            special_token,
            in_proj,
            encoder,
            hidden_size: config.hidden_size,
        })
    }

    /// Encodes `num_patches` patches `x[num_patches, patch_size, feat_dim]` -> `out[num_patches,
    /// hidden_size]` inside `batch`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        num_patches: usize,
        patch_size: usize,
        owned_rope_keepalive: &mut Vec<MetalBuffer>,
    ) -> Result<()> {
        let mark = arena.mark();
        let proj_bytes = num_patches * patch_size * self.hidden_size * 2;
        let seq_len = patch_size + 1;
        let seq_bytes = num_patches * seq_len * self.hidden_size * 2;

        let proj_slice = arena.alloc_slice(proj_bytes)?;
        let seq_slice = arena.alloc_slice(seq_bytes)?;
        let enc_slice = arena.alloc_slice(seq_bytes)?;

        self.in_proj
            .forward(ops, batch, arena, x, proj_slice, num_patches * patch_size)?;
        ops.prepend_cls_token_bf16(
            batch,
            &self.special_token,
            proj_slice,
            seq_slice,
            num_patches,
            patch_size,
            self.hidden_size,
        )?;
        self.encoder.forward_bidirectional(
            ops,
            batch,
            arena,
            seq_slice,
            enc_slice,
            num_patches,
            seq_len,
            owned_rope_keepalive,
        )?;
        ops.gather_seq_pos_bf16(
            batch,
            enc_slice,
            out,
            num_patches,
            seq_len,
            self.hidden_size,
            0,
        )?;
        arena.restore(mark);
        Ok(())
    }
}

/// Pure Metal Finite Scalar Quantization (`FSQ`) bottleneck layer.
#[derive(Debug)]
pub struct MetalFsq {
    in_proj: MetalLinear,
    out_proj: MetalLinear,
    latent_dim: usize,
    scale: f32,
}

impl MetalFsq {
    /// Loads `fsq_layer.{in_proj, out_proj}`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        latent_dim: usize,
        scale: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let in_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.in_proj"),
            in_dim,
            latent_dim,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let out_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.out_proj"),
            latent_dim,
            out_dim,
            true,
            None,
            None,
            ctx,
            residency,
        )?;
        Ok(Self {
            in_proj,
            out_proj,
            latent_dim,
            scale: scale as f32,
        })
    }

    /// Encodes `out = out_proj(round(tanh(in_proj(x)) * scale) / scale)` for `[rows, dim]`.
    pub fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let h_bytes = rows * self.latent_dim * 2;
        let h_slice = arena.alloc_slice(h_bytes)?;
        self.in_proj.forward(ops, batch, arena, x, h_slice, rows)?;
        ops.fsq_tanh_round_bf16(batch, h_slice, h_slice, self.scale, rows * self.latent_dim)?;
        self.out_proj
            .forward(ops, batch, arena, h_slice, out, rows)?;
        arena.restore(mark);
        Ok(())
    }
}

/// Two-layer SiLU MLP for timestep and step-size conditioning.
#[derive(Debug)]
struct MetalTimestepEmbedding {
    linear_1: MetalLinear,
    linear_2: MetalLinear,
    embed_dim: usize,
}

impl MetalTimestepEmbedding {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        in_channels: usize,
        embed_dim: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let linear_1 = MetalLinear::load(
            reader,
            &format!("{prefix}.linear_1"),
            in_channels,
            embed_dim,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let linear_2 = MetalLinear::load(
            reader,
            &format!("{prefix}.linear_2"),
            embed_dim,
            embed_dim,
            true,
            None,
            None,
            ctx,
            residency,
        )?;
        Ok(Self {
            linear_1,
            linear_2,
            embed_dim,
        })
    }

    fn forward(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let h_bytes = rows * self.embed_dim * 2;
        let h_slice = arena.alloc_slice(h_bytes)?;
        self.linear_1.forward(ops, batch, arena, x, h_slice, rows)?;
        ops.silu_bf16(batch, h_slice, h_slice, rows * self.embed_dim)?;
        self.linear_2
            .forward(ops, batch, arena, h_slice, out, rows)?;
        arena.restore(mark);
        Ok(())
    }
}

/// Pure Metal VoxCPM2 Local Diffusion Transformer (`LocDiT V2`).
#[derive(Debug)]
pub struct MetalLocDiTV2 {
    in_proj: MetalLinear,
    cond_proj: MetalLinear,
    out_proj: MetalLinear,
    sin_freqs: Vec<f32>,
    time_mlp: MetalTimestepEmbedding,
    delta_time_mlp: MetalTimestepEmbedding,
    decoder: MetalMiniCpmModel,
    hidden_size: usize,
}

impl MetalLocDiTV2 {
    /// Loads `feat_decoder.estimator` weights at `prefix`.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &LmConfig,
        in_channels: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let in_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.in_proj"),
            in_channels,
            hidden,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let cond_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.cond_proj"),
            in_channels,
            hidden,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let out_proj = MetalLinear::load(
            reader,
            &format!("{prefix}.out_proj"),
            hidden,
            in_channels,
            true,
            None,
            None,
            ctx,
            residency.as_deref_mut(),
        )?;
        let half_dim = hidden / 2;
        let step = 10000.0_f32.ln() / ((half_dim - 1).max(1) as f32);
        let sin_freqs: Vec<f32> = (0..half_dim).map(|i| (-(i as f32) * step).exp()).collect();
        let time_mlp = MetalTimestepEmbedding::load(
            reader,
            &format!("{prefix}.time_mlp"),
            hidden,
            hidden,
            ctx,
            residency.as_deref_mut(),
        )?;
        let delta_time_mlp = MetalTimestepEmbedding::load(
            reader,
            &format!("{prefix}.delta_time_mlp"),
            hidden,
            hidden,
            ctx,
            residency.as_deref_mut(),
        )?;
        let decoder = MetalMiniCpmModel::load(
            reader,
            &format!("{prefix}.decoder"),
            config,
            None,
            ctx,
            residency,
        )?;

        Ok(Self {
            in_proj,
            cond_proj,
            out_proj,
            sin_freqs,
            time_mlp,
            delta_time_mlp,
            decoder,
            hidden_size: hidden,
        })
    }

    fn compute_sinusoidal_bf16(&self, val: f32) -> Vec<bf16> {
        let half = self.sin_freqs.len();
        let mut out = Vec::with_capacity(self.hidden_size);
        let scaled = val * 1000.0;
        for &f in &self.sin_freqs {
            out.push(bf16::from_f32((scaled * f).sin()));
        }
        for &f in &self.sin_freqs {
            out.push(bf16::from_f32((scaled * f).cos()));
        }
        debug_assert_eq!(out.len(), half * 2);
        out
    }

    /// Validates matching LoRA adapters keyed under `<prefix>.decoder.layers.*`.
    pub fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.decoder
            .validate_lora(&format!("{prefix}.decoder"), adapters)
    }

    /// Attaches matching LoRA adapters keyed under `<prefix>.decoder.layers.*`.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.decoder
            .apply_lora(&format!("{prefix}.decoder"), adapters)
    }

    /// Removes all attached LoRA adapters.
    pub fn clear_lora(&mut self) {
        self.decoder.clear_lora();
    }
}

/// Cached timestep schedule + pre-evaluated `time_mlp + delta_time_mlp` output buffer for a
/// given `(n_timesteps, use_cfg_zero_star)`.
#[derive(Debug)]
struct CachedCfmSchedule {
    t_comb_buf: Arc<MetalBuffer>,
    step_dts: Vec<f32>,
    zero_init_steps: usize,
}

/// Pure Metal Conditional Flow Matching (`UnifiedCFM`) Euler ODE sampler.
///
/// Runs all `n_timesteps` steps in native `[patch_size, feat_dim]` layout inside a single
/// [`CommandBatch`] with FP32 ODE integration and BF16 transformer velocity estimation.
#[derive(Debug)]
pub struct MetalUnifiedCfm {
    in_channels: usize,
    cfm_params: CfmConfig,
    estimator: MetalLocDiTV2,
    mean_mode: bool,
    schedule_cache: Mutex<HashMap<(usize, bool), CachedCfmSchedule>>,
}

impl MetalUnifiedCfm {
    /// Wraps a loaded [`MetalLocDiTV2`] estimator.
    #[must_use]
    pub fn new(
        in_channels: usize,
        cfm_params: CfmConfig,
        estimator: MetalLocDiTV2,
        mean_mode: bool,
    ) -> Self {
        Self {
            in_channels,
            cfm_params,
            estimator,
            mean_mode,
            schedule_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Default classifier-free guidance rate from model config.
    #[must_use]
    pub const fn default_cfg_rate(&self) -> f32 {
        self.cfm_params.inference_cfg_rate
    }

    /// Validates matching LoRA adapters for the underlying `LocDiT` estimator.
    pub fn validate_lora(
        &self,
        prefix: &str,
        adapters: &HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.estimator
            .validate_lora(&format!("{prefix}.estimator"), adapters)
    }

    /// Attaches matching LoRA adapters to the underlying `LocDiT` estimator.
    pub fn apply_lora(
        &mut self,
        prefix: &str,
        adapters: &mut HashMap<String, LoraWeights>,
    ) -> Result<usize> {
        self.estimator
            .apply_lora(&format!("{prefix}.estimator"), adapters)
    }

    /// Removes all attached LoRA adapters.
    pub fn clear_lora(&mut self) {
        self.estimator.clear_lora();
    }

    /// Encodes all `opts.n_timesteps` Euler ODE steps inside `batch`, starting from `x_f32`
    /// (`[patch_size, in_channels]` F32, updated in-place to the denoised latent patch) and
    /// conditioning on:
    /// - `mu_bf16`: `[2, hidden_size]` BF16 (`[lm_to_dit, res_to_dit]`)
    /// - `cond_bf16`: `[prefix_len, in_channels]` BF16 (`prefix_feat_cond` in `(P, C)` layout)
    ///
    /// Precomputed timestep embedding buffers are pushed into `keepalive` until `batch` completes.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_euler_in_batch(
        &self,
        ops: &MetalOps,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x_f32: BufferSlice<'_>,
        mu_bf16: BufferSlice<'_>,
        cond_bf16: BufferSlice<'_>,
        prefix_len: usize,
        opts: CfmSampleOptions,
        keepalive: &mut Vec<MetalBuffer>,
    ) -> Result<()> {
        if opts.n_timesteps == 0 {
            return Err(VoxCpmError::InvalidInput(
                "inference_timesteps must be >= 1".into(),
            ));
        }

        let single_branch = !opts.use_cfg_zero_star && (opts.cfg_value - 1.0).abs() < 1e-6;
        let cfg_batch = if single_branch { 1usize } else { 2usize };

        let hidden = self.estimator.hidden_size;
        let c_dim = self.in_channels;
        let p_len = opts.patch_size;
        let num_mu = 2usize;
        let seq_total = num_mu + 1 + prefix_len + p_len;
        let elems = p_len * c_dim;

        let mark = arena.mark();

        // Project `cond_bf16` once outside the Euler loop!
        let cond_proj_bytes = prefix_len * hidden * 2;
        let cond_proj_slice = arena.alloc_slice(cond_proj_bytes)?;
        self.estimator.cond_proj.forward(
            ops,
            batch,
            arena,
            cond_bf16,
            cond_proj_slice,
            prefix_len,
        )?;

        // Reuse pre-computed `t_comb = time_mlp(t_sin) + delta_time_mlp(dt_sin)` buffer across all
        // patches (zero sinusoidal recomputation and zero MLP dispatches per patch).
        let (t_comb_buf, step_dts, zero_init_steps) = {
            let mut cache_guard = self.schedule_cache.lock().map_err(|_| {
                VoxCpmError::InvalidInput("CFM schedule cache mutex poisoned".into())
            })?;
            let cache_key = (opts.n_timesteps, opts.use_cfg_zero_star);
            let entry = match cache_guard.entry(cache_key) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let sway_coef = 1.0_f32;
                    let t_span: Vec<f32> = (0..=opts.n_timesteps)
                        .map(|i| {
                            let lin = 1.0 - (i as f32) / (opts.n_timesteps as f32);
                            lin + sway_coef * ((FRAC_PI_2 * lin).cos() - 1.0 + lin)
                        })
                        .collect();
                    let zero_init_steps = if opts.use_cfg_zero_star {
                        ((t_span.len() as f32 * 0.04) as usize).max(1)
                    } else {
                        0
                    };
                    let mut step_t_embs: Vec<bf16> = Vec::with_capacity(opts.n_timesteps * hidden);
                    let mut step_dt_embs: Vec<bf16> = Vec::with_capacity(opts.n_timesteps * hidden);
                    let zero_sin = self.estimator.compute_sinusoidal_bf16(0.0);
                    let mut t_cur = t_span[0];
                    let mut dt_cur = t_span[0] - t_span[1];
                    let mut step_dts: Vec<f32> = Vec::with_capacity(opts.n_timesteps);
                    for step in 1..t_span.len() {
                        step_t_embs
                            .extend_from_slice(&self.estimator.compute_sinusoidal_bf16(t_cur));
                        if self.mean_mode {
                            step_dt_embs
                                .extend_from_slice(&self.estimator.compute_sinusoidal_bf16(dt_cur));
                        } else {
                            step_dt_embs.extend_from_slice(&zero_sin);
                        }
                        step_dts.push(dt_cur);
                        t_cur -= dt_cur;
                        if step < t_span.len() - 1 {
                            dt_cur = t_cur - t_span[step + 1];
                        }
                    }
                    let t_sin_buf = ops.ctx().buffer_from_slice(&step_t_embs)?;
                    let dt_sin_buf = ops.ctx().buffer_from_slice(&step_dt_embs)?;
                    let all_t_bytes = opts.n_timesteps * hidden * 2;
                    let t_comb_buf = ops.ctx().alloc_buffer(all_t_bytes)?;
                    let dt_tmp_buf = ops.ctx().alloc_buffer(all_t_bytes)?;
                    let init_arena = ScratchArena::new(ops.ctx(), (all_t_bytes * 4).max(65536))?;
                    let init_batch = ops.ctx().begin_batch()?;
                    self.estimator.time_mlp.forward(
                        ops,
                        &init_batch,
                        &init_arena,
                        t_sin_buf.as_slice(),
                        t_comb_buf.as_slice(),
                        opts.n_timesteps,
                    )?;
                    self.estimator.delta_time_mlp.forward(
                        ops,
                        &init_batch,
                        &init_arena,
                        dt_sin_buf.as_slice(),
                        dt_tmp_buf.as_slice(),
                        opts.n_timesteps,
                    )?;
                    ops.add_scaled_bf16(
                        &init_batch,
                        t_comb_buf.as_slice(),
                        dt_tmp_buf.as_slice(),
                        t_comb_buf.as_slice(),
                        1.0,
                        opts.n_timesteps * hidden,
                    )?;
                    init_batch.commit_and_wait()?;
                    e.insert(CachedCfmSchedule {
                        t_comb_buf: Arc::new(t_comb_buf),
                        step_dts,
                        zero_init_steps,
                    })
                }
            };
            (
                Arc::clone(&entry.t_comb_buf),
                entry.step_dts.clone(),
                entry.zero_init_steps,
            )
        };

        // Per-step working buffers inside the arena.
        let x_bf16_bytes = elems * 2;
        let x_proj_bytes = p_len * hidden * 2;
        let seq_bytes = cfg_batch * seq_total * hidden * 2;
        let tail_bytes = cfg_batch * p_len * hidden * 2;
        let vel_bf16_bytes = cfg_batch * elems * 2;
        let vel_f32_bytes = elems * 4;

        let x_bf16_slice = arena.alloc_slice(x_bf16_bytes)?;
        let x_proj_slice = arena.alloc_slice(x_proj_bytes)?;
        let seq_in_slice = arena.alloc_slice(seq_bytes)?;
        let seq_out_slice = arena.alloc_slice(seq_bytes)?;
        let tail_slice = arena.alloc_slice(tail_bytes)?;
        let vel_bf16_slice = arena.alloc_slice(vel_bf16_bytes)?;
        let vel_f32_slice = arena.alloc_slice(vel_f32_bytes)?;

        for (step_idx, &dt) in step_dts.iter().enumerate() {
            let step_num = step_idx + 1;
            if opts.use_cfg_zero_star && step_num <= zero_init_steps {
                continue;
            }

            ops.f32_to_bf16(batch, x_f32, x_bf16_slice, elems)?;
            self.estimator
                .in_proj
                .forward(ops, batch, arena, x_bf16_slice, x_proj_slice, p_len)?;

            let t_comb_step = t_comb_buf.subslice(step_idx * hidden * 2, hidden * 2)?;
            ops.assemble_dit_tokens_bf16(
                batch,
                mu_bf16,
                t_comb_step,
                cond_proj_slice,
                x_proj_slice,
                seq_in_slice,
                cfg_batch,
                num_mu,
                prefix_len,
                p_len,
                hidden,
            )?;

            self.estimator.decoder.forward_bidirectional(
                ops,
                batch,
                arena,
                seq_in_slice,
                seq_out_slice,
                cfg_batch,
                seq_total,
                keepalive,
            )?;

            let start_pos = num_mu + 1 + prefix_len;
            ops.slice_seq_tail_bf16(
                batch,
                seq_out_slice,
                tail_slice,
                cfg_batch,
                seq_total,
                start_pos,
                p_len,
                hidden,
            )?;

            self.estimator.out_proj.forward(
                ops,
                batch,
                arena,
                tail_slice,
                vel_bf16_slice,
                cfg_batch * p_len,
            )?;

            if single_branch {
                ops.bf16_to_f32(batch, vel_bf16_slice, vel_f32_slice, elems)?;
                ops.f32_euler_step(batch, x_f32, vel_f32_slice, dt, elems)?;
            } else {
                let pos_slice = vel_bf16_slice.subslice(0, elems * 2)?;
                let neg_slice = vel_bf16_slice.subslice(elems * 2, elems * 2)?;
                ops.cfm_cfg_euler_step(
                    batch,
                    x_f32,
                    pos_slice,
                    neg_slice,
                    1,
                    elems,
                    opts.cfg_value,
                    dt,
                    opts.use_cfg_zero_star,
                )?;
            }
        }

        arena.restore(mark);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::core::{config::VoxCpmConfig, hub::resolve_model_files};

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    fn rms(v: &[f32]) -> f32 {
        let sum: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        (sum / (v.len().max(1) as f64)).sqrt() as f32
    }

    fn det_f32(len: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = 0x517c_c1b7_2722_0a95_u64 ^ seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn bf16_buf_to_f32(buf: &MetalBuffer, count: usize) -> Vec<f32> {
        buf.read_vec::<bf16>(0, count)
            .expect("read bf16")
            .into_iter()
            .map(bf16::to_f32)
            .collect()
    }

    fn verify_checkpoint_forward(model_id: &str) {
        let resolved = match resolve_model_files(model_id) {
            Ok(r) => r,
            Err(_) => return, // Skip if model not cached locally
        };
        let cfg = VoxCpmConfig::from_file(&resolved.config_path).expect("config");
        let quant = cfg.quantization.as_ref();
        let res_cfg = cfg.residual_lm_config();
        let enc_cfg = cfg.loc_enc_lm_config();
        let dit_cfg = cfg.loc_dit_lm_config();

        let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
        let ops = MetalOps::new(ctx.clone()).expect("metal ops");
        let reader = SafetensorsReader::open_files(&resolved.weight_files).expect("reader");
        let met_base =
            MetalMiniCpmModel::load(&reader, "base_lm", &cfg.lm_config, quant, &ctx, None)
                .expect("met base_lm");
        let met_res = MetalMiniCpmModel::load(&reader, "residual_lm", &res_cfg, quant, &ctx, None)
            .expect("met res_lm");
        let met_enc =
            MetalLocEnc::load(&reader, "feat_encoder", &enc_cfg, cfg.feat_dim, &ctx, None)
                .expect("met loc_enc");
        let met_fsq = MetalFsq::load(
            &reader,
            "fsq_layer",
            cfg.lm_config.hidden_size,
            cfg.lm_config.hidden_size,
            cfg.scalar_quantization_latent_dim,
            cfg.scalar_quantization_scale,
            &ctx,
            None,
        )
        .expect("met fsq");
        let met_dit = MetalLocDiTV2::load(
            &reader,
            "feat_decoder.estimator",
            &dit_cfg,
            cfg.feat_dim,
            &ctx,
            None,
        )
        .expect("met dit");

        let arena = ScratchArena::new(&ctx, 64 * 1024 * 1024).expect("arena");
        let h_lm = cfg.lm_config.hidden_size;

        // 1. base_lm: verify prefill + KV-cached incremental decode matches full-sequence prefill
        let tok_ids: Vec<i32> = vec![1, 128, 512, 1024, 2048, 101];
        let ids_buf = ctx.buffer_from_slice(&tok_ids).expect("ids");
        let emb_buf = ctx.alloc_buffer(tok_ids.len() * h_lm * 2).expect("emb");
        let full_out = ctx.alloc_buffer(tok_ids.len() * h_lm * 2).expect("full");
        let mut full_cache = met_base.new_cache(&ctx, 128).expect("full cache");
        let mut keepalive = Vec::new();
        let batch = ctx.begin_batch().expect("batch");
        met_base
            .embed_tokens(
                &ops,
                &batch,
                ids_buf.as_slice(),
                emb_buf.as_slice(),
                tok_ids.len(),
                1.0,
            )
            .expect("met emb");
        met_base
            .forward_causal(
                &ops,
                &batch,
                &arena,
                emb_buf.as_slice(),
                full_out.as_slice(),
                tok_ids.len(),
                &mut full_cache,
                &mut keepalive,
            )
            .expect("full prefill");
        batch.commit_and_wait().expect("commit");
        let full_v = bf16_buf_to_f32(&full_out, tok_ids.len() * h_lm);
        assert!(
            full_v.iter().all(|v| v.is_finite()),
            "{model_id} non-finite prefill"
        );
        assert!(rms(&full_v) > 0.05, "{model_id} degenerate prefill");

        // Split same 6 tokens into 3-token prefill + 3 single-token cached decode steps
        let mut inc_cache = met_base.new_cache(&ctx, 128).expect("inc cache");
        let p3_out = ctx.alloc_buffer(3 * h_lm * 2).expect("p3");
        let batch = ctx.begin_batch().expect("batch");
        met_base
            .forward_causal(
                &ops,
                &batch,
                &arena,
                emb_buf.as_slice().subslice(0, 3 * h_lm * 2).expect("sub"),
                p3_out.as_slice(),
                3,
                &mut inc_cache,
                &mut keepalive,
            )
            .expect("p3 prefill");
        batch.commit_and_wait().expect("commit");
        let mut inc_v = bf16_buf_to_f32(&p3_out, 3 * h_lm);
        for step in 3..6usize {
            let step_out = ctx.alloc_buffer(h_lm * 2).expect("step");
            let batch = ctx.begin_batch().expect("batch");
            met_base
                .forward_causal(
                    &ops,
                    &batch,
                    &arena,
                    emb_buf
                        .as_slice()
                        .subslice(step * h_lm * 2, h_lm * 2)
                        .expect("sub"),
                    step_out.as_slice(),
                    1,
                    &mut inc_cache,
                    &mut keepalive,
                )
                .expect("step decode");
            batch.commit_and_wait().expect("commit");
            inc_v.extend(bf16_buf_to_f32(&step_out, h_lm));
        }
        let cos_kv = cosine_sim(&full_v, &inc_v);
        assert!(
            cos_kv > 0.999,
            "{model_id} base_lm prefill vs incremental KV cache cos={cos_kv}"
        );

        // 2. residual_lm (no_rope = true)
        let res_in_b: Vec<bf16> = det_f32(4 * h_lm, 0.3, 200)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let res_in_buf = ctx.buffer_from_slice(&res_in_b).expect("in");
        let res_out_buf = ctx.alloc_buffer(4 * h_lm * 2).expect("out");
        let mut met_rc = met_res.new_cache(&ctx, 64).expect("rc");
        let batch = ctx.begin_batch().expect("batch");
        met_res
            .forward_causal(
                &ops,
                &batch,
                &arena,
                res_in_buf.as_slice(),
                res_out_buf.as_slice(),
                4,
                &mut met_rc,
                &mut keepalive,
            )
            .expect("met res");
        batch.commit_and_wait().expect("commit");
        let met_res_v = bf16_buf_to_f32(&res_out_buf, 4 * h_lm);
        assert!(met_res_v.iter().all(|v| v.is_finite()) && rms(&met_res_v) > 0.05);

        // 3. FSQ layer
        let fsq_out_buf = ctx.alloc_buffer(4 * h_lm * 2).expect("fsq out");
        let batch = ctx.begin_batch().expect("batch");
        met_fsq
            .forward(
                &ops,
                &batch,
                &arena,
                res_out_buf.as_slice(),
                fsq_out_buf.as_slice(),
                4,
            )
            .expect("met fsq");
        batch.commit_and_wait().expect("commit");
        let met_fsq_v = bf16_buf_to_f32(&fsq_out_buf, 4 * h_lm);
        assert!(met_fsq_v.iter().all(|v| v.is_finite()) && rms(&met_fsq_v) > 0.01);

        // 4. LocEnc (3 patches of [P=4, D=64])
        let n_p = 3usize;
        let p_sz = cfg.patch_size;
        let f_dim = cfg.feat_dim;
        let enc_in_b: Vec<bf16> = det_f32(n_p * p_sz * f_dim, 0.5, 300)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let enc_in_buf = ctx.buffer_from_slice(&enc_in_b).expect("enc in");
        let enc_out_buf = ctx
            .alloc_buffer(n_p * cfg.encoder_config.hidden_dim * 2)
            .expect("enc out");
        let batch = ctx.begin_batch().expect("batch");
        met_enc
            .forward(
                &ops,
                &batch,
                &arena,
                enc_in_buf.as_slice(),
                enc_out_buf.as_slice(),
                n_p,
                p_sz,
                &mut keepalive,
            )
            .expect("met enc");
        batch.commit_and_wait().expect("commit");
        let met_enc_v = bf16_buf_to_f32(&enc_out_buf, n_p * cfg.encoder_config.hidden_dim);
        assert!(met_enc_v.iter().all(|v| v.is_finite()) && rms(&met_enc_v) > 0.05);

        // 5. LocDiT V2 + UnifiedCfm (CFG-Zero* 2-step Euler ODE)
        let dit_h = cfg.dit_config.hidden_dim;
        let x_pc_f = det_f32(p_sz * f_dim, 0.7, 400);
        let cond_b: Vec<bf16> = det_f32(p_sz * f_dim, 0.5, 401)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let mu_b: Vec<bf16> = det_f32(2 * dit_h, 0.4, 402)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let met_cfm = MetalUnifiedCfm::new(
            cfg.feat_dim,
            cfg.dit_config.cfm_config.clone(),
            met_dit,
            cfg.dit_config.mean_mode,
        );
        let x_f32_buf = ctx.buffer_from_slice(&x_pc_f).expect("x_f32");
        let mu_buf = ctx.buffer_from_slice(&mu_b).expect("mu");
        let cond_buf = ctx.buffer_from_slice(&cond_b).expect("cond");
        let batch = ctx.begin_batch().expect("batch");
        met_cfm
            .solve_euler_in_batch(
                &ops,
                &batch,
                &arena,
                x_f32_buf.as_slice(),
                mu_buf.as_slice(),
                cond_buf.as_slice(),
                p_sz,
                CfmSampleOptions {
                    n_timesteps: 2,
                    patch_size: p_sz,
                    temperature: 1.0,
                    cfg_value: 2.0,
                    use_cfg_zero_star: true,
                },
                &mut keepalive,
            )
            .expect("cfm");
        batch.commit_and_wait().expect("commit");
        let met_x_after = x_f32_buf.read_vec::<f32>(0, p_sz * f_dim).expect("read");
        assert!(met_x_after.iter().all(|v| v.is_finite()) && rms(&met_x_after) > 0.05);
    }

    #[test]
    fn test_should_run_all_transformer_and_dit_modules_on_8bit_and_bf16() {
        verify_checkpoint_forward("mlx-community/VoxCPM2-8bit");
        verify_checkpoint_forward("mlx-community/VoxCPM2-bf16");
    }
}

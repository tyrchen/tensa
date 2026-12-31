use std::collections::HashMap;

use super::{kv_cache::MetalLayerKvCache, primitives::MetalLinear};
use crate::{
    core::{
        config::{LmConfig, QuantizationConfig},
        error::{Result, VoxCpmError},
    },
    metal_runtime::{
        BufferSlice, CommandBatch, LinearWeight, LoraWeights, MetalBuffer, MetalContext, MetalOps,
        MetalResidencySet, SafetensorsReader, ScratchArena,
    },
};

/// Grouped-query self-attention executing in row-major `[B, L, H, D]` layout (zero transposes).
#[derive(Debug)]
pub(super) struct MetalAttention {
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
    scale: f32,
    qkv_weight: LinearWeight,
    q_lora: Option<LoraWeights>,
    k_lora: Option<LoraWeights>,
    v_lora: Option<LoraWeights>,
    pub(super) o_proj: MetalLinear,
}

impl MetalAttention {
    pub(super) fn load(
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

    pub(super) fn has_qkv_lora(&self) -> bool {
        self.q_lora.is_some() || self.k_lora.is_some() || self.v_lora.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_causal(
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
    pub(super) fn forward_bidirectional(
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

    pub(super) fn validate_lora(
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

    pub(super) fn apply_lora(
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

    pub(super) fn clear_lora(&mut self) {
        self.q_lora = None;
        self.k_lora = None;
        self.v_lora = None;
        let _ = self.o_proj.set_lora(None);
    }
}

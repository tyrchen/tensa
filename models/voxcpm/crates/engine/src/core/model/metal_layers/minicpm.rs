use std::collections::HashMap;

use super::{
    attention::MetalAttention,
    kv_cache::{MetalLayerKvCache, MetalModelKvCache},
    primitives::{MetalEmbedding, MetalLinear, MetalRmsNorm},
    rope::{MetalLongRoPe, RopeTables},
};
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

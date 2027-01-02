//! Qwen2.5 Base LM (28L RoPE) and Residual Acoustic LM (8L NoPE) with fused QKV/GateUp
//! projections and zero-sync `dev_pos` KV cache (`clade:DES-597` §4).

use crate::{
    core::{
        config::Qwen25Config,
        error::{GroovaError, Result},
    },
    gpu::{
        BufferSlice, GroovaGpu, PackedEmbedding, PackedLinear, ScopedBatch, SharedBuffer,
        WeightLoader,
    },
};

/// Precomputed FP32 Rotary Position Embedding tables (`[max_len, head_dim / 2]`) resident on GPU.
#[derive(Debug)]
pub struct RopeTables {
    /// Cosine table `[max_len, head_dim / 2]` FP32.
    pub cos: SharedBuffer,
    /// Sine table `[max_len, head_dim / 2]` FP32.
    pub sin: SharedBuffer,
    /// Supported sequence positions.
    pub max_len: usize,
    /// Per-head dimension.
    pub head_dim: usize,
}

impl RopeTables {
    /// Computes standard NeoX half-rotation RoPE `(cos, sin)` tables and uploads them to `gpu`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] on GPU upload failure.
    pub fn build(
        gpu: &GroovaGpu,
        max_len: usize,
        head_dim: usize,
        rope_theta: f32,
    ) -> Result<Self> {
        let half_d = head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half_d);
        for i in 0..half_d {
            let exp = (2 * i) as f64 / (head_dim as f64);
            inv_freq.push(1.0_f64 / (f64::from(rope_theta)).powf(exp));
        }
        let mut cos_vals = Vec::with_capacity(max_len * half_d);
        let mut sin_vals = Vec::with_capacity(max_len * half_d);
        for pos in 0..max_len {
            let p = pos as f64;
            for &freq in &inv_freq {
                let angle = p * freq;
                #[allow(clippy::cast_possible_truncation)]
                {
                    cos_vals.push(angle.cos() as f32);
                    sin_vals.push(angle.sin() as f32);
                }
            }
        }
        Ok(Self {
            cos: gpu.buffer_from_slice(&cos_vals)?,
            sin: gpu.buffer_from_slice(&sin_vals)?,
            max_len,
            head_dim,
        })
    }
}

/// One fused Qwen2.5 Transformer decoder layer (4 linears instead of 7).
#[derive(Debug)]
pub struct Qwen25Layer {
    pub(crate) input_norm: SharedBuffer,
    pub(crate) post_attn_norm: SharedBuffer,
    pub(crate) qkv_proj: PackedLinear,
    pub(crate) o_proj: PackedLinear,
    pub(crate) gate_up_proj: PackedLinear,
    pub(crate) down_proj: PackedLinear,
}

impl Qwen25Layer {
    /// Loads layer `layer_idx` under `prefix` (e.g. `"base_lm._model.layers.0"`).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing weight, shape mismatch, or upload failure.
    pub fn load(
        loader: &WeightLoader,
        gpu: &GroovaGpu,
        prefix: &str,
        cfg: &Qwen25Config,
        bits: Option<u8>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let hd = cfg.resolved_head_dim();
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;

        let (input_norm, _) =
            loader.load_bf16_buffer(gpu, &format!("{prefix}.input_layernorm.weight"))?;
        let (post_attn_norm, _) =
            loader.load_bf16_buffer(gpu, &format!("{prefix}.post_attention_layernorm.weight"))?;
        let qkv_proj = loader.load_fused_qkv(
            gpu,
            &format!("{prefix}.self_attn"),
            h,
            q_dim,
            kv_dim,
            cfg.attention_bias,
            bits,
        )?;
        let o_proj = loader.load_linear(
            gpu,
            &format!("{prefix}.self_attn.o_proj"),
            q_dim,
            h,
            false,
            bits,
        )?;
        let gate_up_proj = loader.load_fused_gate_up(
            gpu,
            &format!("{prefix}.mlp"),
            h,
            cfg.intermediate_size,
            bits,
        )?;
        let down_proj = loader.load_linear(
            gpu,
            &format!("{prefix}.mlp.down_proj"),
            cfg.intermediate_size,
            h,
            false,
            bits,
        )?;

        Ok(Self {
            input_norm,
            post_attn_norm,
            qkv_proj,
            o_proj,
            gate_up_proj,
            down_proj,
        })
    }

    /// Approximate GPU weight bytes occupied by this layer.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.input_norm.byte_len()
            + self.post_attn_norm.byte_len()
            + self.qkv_proj.byte_len()
            + self.o_proj.byte_len()
            + self.gate_up_proj.byte_len()
            + self.down_proj.byte_len()
    }
}

/// Pre-allocated static KV cache and on-device position counter for a [`Qwen25Lm`].
#[derive(Debug)]
pub struct Qwen25KvCache {
    /// Per-layer K cache buffers `[max_len, num_kv_heads, head_dim]` BF16.
    pub k_layers: Vec<SharedBuffer>,
    /// Per-layer V cache buffers `[max_len, num_kv_heads, head_dim]` BF16.
    pub v_layers: Vec<SharedBuffer>,
    /// On-device scalar `u32` position cursor (used by decode steps with zero host sync).
    pub dev_pos: SharedBuffer,
    /// Host mirror of current valid KV length for bounds checks.
    pub seq_len: usize,
    /// Maximum sequence capacity.
    pub max_len: usize,
}

impl Qwen25KvCache {
    /// Allocates static KV cache buffers for `cfg` up to `max_len` positions.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on allocation failure.
    pub fn new(gpu: &GroovaGpu, cfg: &Qwen25Config, max_len: usize) -> Result<Self> {
        let hd = cfg.resolved_head_dim();
        let layer_bytes = max_len * cfg.num_key_value_heads * hd * 2;
        let mut k_layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_layers.push(gpu.alloc_buffer(layer_bytes)?);
            v_layers.push(gpu.alloc_buffer(layer_bytes)?);
        }
        let dev_pos = gpu.buffer_from_slice(&[0u32, 1u32])?;
        Ok(Self {
            k_layers,
            v_layers,
            dev_pos,
            seq_len: 0,
            max_len,
        })
    }

    /// Resets KV position to 0 without reallocating GPU buffers.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] if resetting `dev_pos` fails.
    pub fn reset(&mut self, gpu: &GroovaGpu) -> Result<()> {
        self.seq_len = 0;
        gpu.write_slice(&mut self.dev_pos, &[0u32, 1u32])
    }

    /// Sets `dev_pos` and host mirror to `pos`.
    ///
    /// # Errors
    /// Returns [`GroovaError`] if `pos > max_len`.
    pub fn set_pos(&mut self, gpu: &GroovaGpu, pos: usize) -> Result<()> {
        if pos > self.max_len {
            return Err(GroovaError::BudgetExceeded {
                requested: pos,
                max_length: self.max_len,
            });
        }
        self.seq_len = pos;
        #[allow(clippy::cast_possible_truncation)]
        gpu.write_slice(&mut self.dev_pos, &[pos as u32, (pos + 1) as u32])
    }
}

/// Reusable static scratch buffers for [`Qwen25Lm`] prefill & decode steps.
#[derive(Debug)]
pub struct Qwen25Scratch {
    /// Current hidden state `[max_rows, hidden]` BF16.
    pub hidden: SharedBuffer,
    /// Post-RMSNorm activation `[max_rows, hidden]` BF16.
    pub norm_out: SharedBuffer,
    /// Fused QKV output `[max_rows, q_dim + 2*kv_dim]` BF16.
    pub qkv: SharedBuffer,
    /// Split Q tensor `[max_rows, q_dim]` BF16.
    pub q: SharedBuffer,
    /// Attention output `[max_rows, q_dim]` BF16.
    pub attn_out: SharedBuffer,
    /// Projected attention / MLP residual delta `[max_rows, hidden]` BF16.
    pub delta: SharedBuffer,
    /// Fused Gate+Up output `[max_rows, 2 * intermediate]` BF16.
    pub gate_up: SharedBuffer,
    /// SwiGLU output `[max_rows, intermediate]` BF16.
    pub swiglu: SharedBuffer,
    /// Maximum rows supported without reallocation.
    pub max_rows: usize,
}

impl Qwen25Scratch {
    /// Allocates reusable scratch buffers supporting up to `max_rows` tokens in one call.
    ///
    /// # Errors
    /// Returns [`GroovaError::Gpu`] on allocation failure.
    pub fn new(gpu: &GroovaGpu, cfg: &Qwen25Config, max_rows: usize) -> Result<Self> {
        let rows = max_rows.max(1);
        let h = cfg.hidden_size;
        let hd = cfg.resolved_head_dim();
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = cfg.num_key_value_heads * hd;
        let inter = cfg.intermediate_size;
        Ok(Self {
            hidden: gpu.alloc_buffer(rows * h * 2)?,
            norm_out: gpu.alloc_buffer(rows * h * 2)?,
            qkv: gpu.alloc_buffer(rows * (q_dim + 2 * kv_dim) * 2)?,
            q: gpu.alloc_buffer(rows * q_dim * 2)?,
            attn_out: gpu.alloc_buffer(rows * q_dim * 2)?,
            delta: gpu.alloc_buffer(rows * h * 2)?,
            gate_up: gpu.alloc_buffer(rows * 2 * inter * 2)?,
            swiglu: gpu.alloc_buffer(rows * inter * 2)?,
            max_rows: rows,
        })
    }
}

/// Qwen2.5 causal Transformer backbone used for both `base_lm` (28L RoPE) and `residual_lm`
/// (8L NoPE).
#[derive(Debug)]
pub struct Qwen25Lm {
    /// Model geometry.
    pub cfg: Qwen25Config,
    /// Optional token embedding table (present on `base_lm`, `None` on `residual_lm`).
    pub embed_tokens: Option<PackedEmbedding>,
    /// Transformer layers.
    pub layers: Vec<Qwen25Layer>,
    /// Final RMSNorm weight `[hidden_size]` BF16.
    pub final_norm: SharedBuffer,
    /// Precomputed RoPE tables (`None` when `cfg.no_rope == true`).
    pub rope: Option<RopeTables>,
}

impl Qwen25Lm {
    /// Loads a [`Qwen25Lm`] rooted at `prefix` (e.g. `"base_lm._model"` or
    /// `"residual_lm._model"`).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on missing weight, shape mismatch, or upload failure.
    pub fn load(
        loader: &WeightLoader,
        gpu: &GroovaGpu,
        prefix: &str,
        cfg: Qwen25Config,
        max_len: usize,
        load_embed: bool,
        bits: Option<u8>,
    ) -> Result<Self> {
        let embed_tokens = if load_embed {
            Some(loader.load_embedding(
                gpu,
                &format!("{prefix}.embed_tokens.weight"),
                cfg.vocab_size,
                cfg.hidden_size,
                bits,
            )?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen25Layer::load(
                loader,
                gpu,
                &format!("{prefix}.layers.{i}"),
                &cfg,
                bits,
            )?);
        }
        let (final_norm, _) = loader.load_bf16_buffer(gpu, &format!("{prefix}.norm.weight"))?;
        let rope = if cfg.no_rope {
            None
        } else {
            Some(RopeTables::build(
                gpu,
                max_len,
                cfg.resolved_head_dim(),
                cfg.rope_theta,
            )?)
        };

        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            final_norm,
            rope,
        })
    }

    /// Total GPU weight bytes owned by this LM.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        let emb = self
            .embed_tokens
            .as_ref()
            .map_or(0, PackedEmbedding::byte_len);
        let ly: usize = self.layers.iter().map(Qwen25Layer::byte_len).sum();
        emb + ly + self.final_norm.byte_len()
    }

    /// Encodes a causal forward pass for `seq_len` embeddings in `scratch.hidden` (writing final
    /// RMSNormed outputs `[seq_len, hidden]` into `out_buf`), updating `kv` at `host_pos` (when
    /// `use_dev_pos == false`) or on-device `kv.dev_pos` (when `use_dev_pos == true`).
    ///
    /// # Errors
    /// Returns [`GroovaError`] on capacity overflow or dispatch error.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeds(
        &self,
        gpu: &GroovaGpu,
        batch: &ScopedBatch,
        scratch: &Qwen25Scratch,
        kv: &Qwen25KvCache,
        out_buf: BufferSlice<'_>,
        seq_len: usize,
        host_pos: usize,
        use_dev_pos: bool,
        advance_dev_pos: bool,
    ) -> Result<()> {
        if seq_len == 0 {
            return Ok(());
        }
        if seq_len > scratch.max_rows {
            return Err(GroovaError::Shape(format!(
                "Qwen25Lm seq_len ({seq_len}) > scratch.max_rows ({})",
                scratch.max_rows
            )));
        }
        let h = self.cfg.hidden_size;
        let hd = self.cfg.resolved_head_dim();
        let inter = self.cfg.intermediate_size;
        let (cos_slice, sin_slice, apply_rope) = match &self.rope {
            Some(r) => (r.cos.as_slice(), r.sin.as_slice(), true),
            None => (gpu.dummy_buf.as_slice(), gpu.dummy_buf.as_slice(), false),
        };
        let dev_pos_opt = use_dev_pos.then(|| kv.dev_pos.as_slice());

        for (idx, layer) in self.layers.iter().enumerate() {
            // 1. Input RMSNorm (for layer 0 normal rmsnorm; for layer > 0 fused add_rmsnorm!)
            if idx == 0 {
                gpu.bf16().rmsnorm_bf16(
                    batch,
                    scratch.hidden.as_slice(),
                    &layer.input_norm,
                    scratch.norm_out.as_slice(),
                    seq_len,
                    h,
                    self.cfg.rms_norm_eps,
                )?;
            } else {
                gpu.bf16().add_rmsnorm_bf16(
                    batch,
                    scratch.hidden.as_slice(),
                    scratch.delta.as_slice(),
                    &layer.input_norm,
                    scratch.hidden.as_slice(),
                    scratch.norm_out.as_slice(),
                    1.0,
                    seq_len,
                    h,
                    self.cfg.rms_norm_eps,
                )?;
            }

            // 2. Fused QKV projection -> split + optional RoPE + scatter to KV cache
            layer.qkv_proj.forward(
                gpu,
                batch,
                scratch.norm_out.as_slice(),
                scratch.qkv.as_slice(),
                seq_len,
            )?;
            gpu.split_qkv_rope_kv_bf16(
                batch,
                scratch.qkv.as_slice(),
                scratch.q.as_slice(),
                kv.k_layers[idx].as_slice(),
                kv.v_layers[idx].as_slice(),
                cos_slice,
                sin_slice,
                dev_pos_opt,
                1,
                seq_len,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                hd,
                host_pos,
                apply_rope,
                true,
            );

            // 3. Causal GQA FlashAttention
            gpu.sdpa_causal_gqa_bf16(
                batch,
                scratch.q.as_slice(),
                kv.k_layers[idx].as_slice(),
                kv.v_layers[idx].as_slice(),
                scratch.attn_out.as_slice(),
                dev_pos_opt,
                seq_len,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                hd,
                host_pos,
            );

            // 4. O projection + fused residual add & post-attention RMSNorm
            layer.o_proj.forward(
                gpu,
                batch,
                scratch.attn_out.as_slice(),
                scratch.delta.as_slice(),
                seq_len,
            )?;
            gpu.bf16().add_rmsnorm_bf16(
                batch,
                scratch.hidden.as_slice(),
                scratch.delta.as_slice(),
                &layer.post_attn_norm,
                scratch.hidden.as_slice(),
                scratch.norm_out.as_slice(),
                1.0,
                seq_len,
                h,
                self.cfg.rms_norm_eps,
            )?;

            // 5. Fused GateUp -> SwiGLU split -> Down projection
            layer.gate_up_proj.forward(
                gpu,
                batch,
                scratch.norm_out.as_slice(),
                scratch.gate_up.as_slice(),
                seq_len,
            )?;
            gpu.bf16().swiglu_split_bf16(
                batch,
                scratch.gate_up.as_slice(),
                scratch.swiglu.as_slice(),
                seq_len,
                inter,
            )?;
            layer.down_proj.forward(
                gpu,
                batch,
                scratch.swiglu.as_slice(),
                scratch.delta.as_slice(),
                seq_len,
            )?;
        }

        // Final residual add + RMSNorm directly into `out_buf`
        gpu.bf16().add_rmsnorm_bf16(
            batch,
            scratch.hidden.as_slice(),
            scratch.delta.as_slice(),
            &self.final_norm,
            scratch.hidden.as_slice(),
            out_buf,
            1.0,
            seq_len,
            h,
            self.cfg.rms_norm_eps,
        )?;

        if advance_dev_pos {
            #[allow(clippy::cast_possible_truncation)]
            gpu.devpos_add_u32(batch, kv.dev_pos.as_slice(), seq_len as u32);
        }
        Ok(())
    }
}

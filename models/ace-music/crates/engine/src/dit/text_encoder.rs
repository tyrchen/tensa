//! Causal BF16 Qwen3.5 text encoder (`prompt_encoder` / `lyrics_encoder`) with 8-entry LRU cache
//! and `DiT` condition projector (`clade:RES-186` §4.1, `clade:DES-438`).
//!
//! Activations strictly stay in BF16 (never FP16) because `lyrics_encoder` layer 23 `SwiGLU`
//! activations reach absmax ~22,400.

use std::{collections::VecDeque, sync::Arc};

use half::bf16;

use crate::{
    core::WeightPrecision,
    dit::error::{DitError, DitResult},
    metal_runtime::{
        LinearWeight, MetalBuffer, MetalContext, MetalResidencySet, SafetensorsReader,
        ScratchArena,
        gdn_attn::{
            CausalConv1dParams, GdnScanParams, SdpaParams, encode_causal_conv1d_silu_bf16,
            encode_gdn_chunkwise_wy_f32, encode_partial_rope_bf16, encode_sdpa_gqa_gated_bf16,
            encode_split_q_gate_bf16, gdn_wy_scratch_bytes,
        },
        ops::{
            encode_add_bf16, encode_add_rmsnorm_offset_bf16, encode_embed_lookup_bf16,
            encode_linear, encode_rmsnorm_gated_bf16, encode_rmsnorm_offset_bf16,
            encode_swiglu_bf16,
        },
    },
};

/// Default LRU cache capacity for encoded prompt/lyrics hidden states (`clade:DES-438`).
pub const TEXT_ENCODER_CACHE_CAPACITY: usize = 8;

/// Configuration for a causal Qwen3.5 text encoder tower (`prompt_encoder` or `lyrics_encoder`).
#[derive(Debug, Clone)]
pub struct TextEncoderConfig {
    /// Vocabulary size (248,320 for Qwen3.5).
    pub vocab_size: usize,
    /// Hidden dimension (1024 for Flash text towers).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (3584 for Flash text towers).
    pub intermediate_size: usize,
    /// Number of transformer layers (24).
    pub num_layers: usize,
    /// Full-attention query head count (8).
    pub num_heads: usize,
    /// Full-attention KV head count (2).
    pub num_kv_heads: usize,
    /// Full-attention head dimension (256).
    pub head_dim: usize,
    /// Partial `RoPE` rotated dimension (`64 = head_dim / 4`).
    pub rope_dim: usize,
    /// `RoPE` base frequency (`10_000_000.0`).
    pub rope_theta: f32,
    /// GDN value head count (16).
    pub gdn_num_v_heads: usize,
    /// GDN key head count (16).
    pub gdn_num_k_heads: usize,
    /// GDN per-head dimension (128).
    pub gdn_head_dim: usize,
    /// GDN depthwise causal conv1d kernel size (4).
    pub conv_kernel: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
}

impl Default for TextEncoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: 248_320,
            hidden_size: 1024,
            intermediate_size: 3584,
            num_layers: 24,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 10_000_000.0,
            gdn_num_v_heads: 16,
            gdn_num_k_heads: 16,
            gdn_head_dim: 128,
            conv_kernel: 4,
            rms_norm_eps: 1e-6,
        }
    }
}

/// Causal GDN mixer weights for one text-encoder layer.
#[derive(Debug)]
pub struct TextGdnWeights {
    /// `in_proj_qkv` `[2*k_dim + v_dim, hidden]`.
    pub in_proj_qkv: LinearWeight,
    /// `in_proj_z` `[v_dim, hidden]`.
    pub in_proj_z: LinearWeight,
    /// `in_proj_a` `[num_v_heads, hidden]`.
    pub in_proj_a: LinearWeight,
    /// `in_proj_b` `[num_v_heads, hidden]`.
    pub in_proj_b: LinearWeight,
    /// `conv1d.weight` `[qkv_dim, conv_kernel]` in BF16.
    pub conv1d_weight: MetalBuffer,
    /// `A_log` `[num_v_heads]` in FP32.
    pub a_log: MetalBuffer,
    /// `dt_bias` `[num_v_heads]` in FP32.
    pub dt_bias: MetalBuffer,
    /// Plain-weight GDN output norm `[head_dim]` in BF16 (no `+1` offset).
    pub norm_weight: MetalBuffer,
    /// `out_proj` `[hidden, v_dim]`.
    pub out_proj: LinearWeight,
}

/// Causal full-attention mixer weights for one text-encoder layer.
#[derive(Debug)]
pub struct TextAttnWeights {
    /// `q_proj` `[num_heads * 2 * head_dim, hidden]` (interleaved Q + gate).
    pub q_proj: LinearWeight,
    /// `k_proj` `[num_kv_heads * head_dim, hidden]`.
    pub k_proj: LinearWeight,
    /// `v_proj` `[num_kv_heads * head_dim, hidden]`.
    pub v_proj: LinearWeight,
    /// `o_proj` `[hidden, num_heads * head_dim]`.
    pub o_proj: LinearWeight,
    /// `q_norm` `[head_dim]` BF16 (`1 + weight`).
    pub q_norm: MetalBuffer,
    /// `k_norm` `[head_dim]` BF16 (`1 + weight`).
    pub k_norm: MetalBuffer,
}

/// Mixer variant for one text-encoder layer.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "fixed layer Vec kept inline for cache locality"
)]
pub enum TextLayerMixer {
    /// Causal Gated `DeltaNet` layer.
    Gdn(TextGdnWeights),
    /// Causal GQA full-attention layer with sigmoid output gate.
    FullAttn(TextAttnWeights),
}

/// One layer of a causal BF16 Qwen3.5 text encoder.
#[derive(Debug)]
pub struct TextEncoderLayer {
    /// `input_layernorm` `[hidden]` BF16 (`1 + weight`).
    pub input_layernorm: MetalBuffer,
    /// `post_attention_layernorm` `[hidden]` BF16 (`1 + weight`).
    pub post_attention_layernorm: MetalBuffer,
    /// Layer mixer.
    pub mixer: TextLayerMixer,
    /// `mlp.gate_proj` `[intermediate, hidden]`.
    pub gate_proj: LinearWeight,
    /// `mlp.up_proj` `[intermediate, hidden]`.
    pub up_proj: LinearWeight,
    /// `mlp.down_proj` `[hidden, intermediate]`.
    pub down_proj: LinearWeight,
}

/// Causal BF16 Qwen3.5 text encoder with an 8-entry LRU embedding cache.
#[derive(Debug)]
pub struct TextEncoder {
    ctx: Arc<MetalContext>,
    config: TextEncoderConfig,
    embed_tokens: MetalBuffer,
    layers: Vec<TextEncoderLayer>,
    final_norm: MetalBuffer,
    _residency: MetalResidencySet,
    cache: VecDeque<(String, Vec<bf16>, usize)>,
    cache_capacity: usize,
}

impl TextEncoder {
    /// Constructs a [`TextEncoder`] from loaded GPU buffers and pins them into a residency set.
    ///
    /// # Errors
    /// Returns [`DitError::Shape`] if `layers.len() != config.num_layers`.
    pub fn new(
        ctx: Arc<MetalContext>,
        config: TextEncoderConfig,
        embed_tokens: MetalBuffer,
        layers: Vec<TextEncoderLayer>,
        final_norm: MetalBuffer,
    ) -> DitResult<Self> {
        if layers.len() != config.num_layers {
            return Err(DitError::Shape(format!(
                "text encoder layers {} != config.num_layers {}",
                layers.len(),
                config.num_layers
            )));
        }
        let mut residency = ctx.new_residency_set(384)?;
        residency.add_buffer(&embed_tokens);
        residency.add_buffer(&final_norm);
        for layer in &layers {
            residency.add_buffer(&layer.input_layernorm);
            residency.add_buffer(&layer.post_attention_layernorm);
            layer.gate_proj.add_to_residency(&mut residency);
            layer.up_proj.add_to_residency(&mut residency);
            layer.down_proj.add_to_residency(&mut residency);
            match &layer.mixer {
                TextLayerMixer::Gdn(g) => {
                    g.in_proj_qkv.add_to_residency(&mut residency);
                    g.in_proj_z.add_to_residency(&mut residency);
                    g.in_proj_a.add_to_residency(&mut residency);
                    g.in_proj_b.add_to_residency(&mut residency);
                    g.out_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&g.conv1d_weight);
                    residency.add_buffer(&g.a_log);
                    residency.add_buffer(&g.dt_bias);
                    residency.add_buffer(&g.norm_weight);
                }
                TextLayerMixer::FullAttn(a) => {
                    a.q_proj.add_to_residency(&mut residency);
                    a.k_proj.add_to_residency(&mut residency);
                    a.v_proj.add_to_residency(&mut residency);
                    a.o_proj.add_to_residency(&mut residency);
                    residency.add_buffer(&a.q_norm);
                    residency.add_buffer(&a.k_norm);
                }
            }
        }
        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            config,
            embed_tokens,
            layers,
            final_norm,
            _residency: residency,
            cache: VecDeque::with_capacity(TEXT_ENCODER_CACHE_CAPACITY),
            cache_capacity: TEXT_ENCODER_CACHE_CAPACITY,
        })
    }

    /// Loads a causal text encoder (`prompt_encoder` or `lyrics_encoder`) from
    /// `dit/weights.safetensors`.
    ///
    /// Upstream `ACE-Music-V1-Flash` stores weights under `{prefix}.embed_tokens.weight`,
    /// `{prefix}.norm.weight`, and `{prefix}.transformer.layers.{i}.*` (`clade:RES-186` §4.1).
    ///
    /// # Errors
    /// Returns [`DitError`] on missing tensor, dtype/shape mismatch, or Metal allocation failure.
    #[allow(clippy::too_many_lines)]
    pub fn from_safetensors(
        ctx: Arc<MetalContext>,
        reader: &SafetensorsReader,
        prefix: &str,
        config: TextEncoderConfig,
        precision: WeightPrecision,
    ) -> DitResult<Self> {
        let embed_tokens =
            reader.load_bf16_buffer(&ctx, &format!("{prefix}.embed_tokens.weight"))?;
        let final_norm = reader.load_bf16_buffer(&ctx, &format!("{prefix}.norm.weight"))?;
        let mut layers = Vec::with_capacity(config.num_layers);

        for i in 0..config.num_layers {
            let lp = format!("{prefix}.transformer.layers.{i}");
            let input_layernorm =
                reader.load_bf16_buffer(&ctx, &format!("{lp}.input_layernorm.weight"))?;
            let post_attention_layernorm =
                reader.load_bf16_buffer(&ctx, &format!("{lp}.post_attention_layernorm.weight"))?;

            let gdn_key = format!("{lp}.linear_attn.in_proj_qkv.weight");
            let mixer = if reader.contains(&gdn_key) {
                let in_proj_qkv =
                    reader.load_linear_flex(&ctx, &gdn_key, None, false, precision)?;
                let in_proj_z = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_z.weight"),
                    None,
                    false,
                    precision,
                )?;
                let in_proj_a = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let in_proj_b = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                    None,
                    false,
                    WeightPrecision::Bf16,
                )?;
                let out_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.linear_attn.out_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let conv1d_weight =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.conv1d.weight"))?;
                let a_log = reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.A_log"))?;
                let dt_bias = reader.load_f32_buffer(&ctx, &format!("{lp}.linear_attn.dt_bias"))?;
                let norm_weight =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.linear_attn.norm.weight"))?;
                TextLayerMixer::Gdn(TextGdnWeights {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv1d_weight,
                    a_log,
                    dt_bias,
                    norm_weight,
                    out_proj,
                })
            } else {
                let q_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let k_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let v_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let o_proj = reader.load_linear_flex(
                    &ctx,
                    &format!("{lp}.self_attn.o_proj.weight"),
                    None,
                    false,
                    precision,
                )?;
                let q_norm =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.q_norm.weight"))?;
                let k_norm =
                    reader.load_bf16_buffer(&ctx, &format!("{lp}.self_attn.k_norm.weight"))?;
                TextLayerMixer::FullAttn(TextAttnWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                })
            };

            let gate_proj = reader.load_linear_flex(
                &ctx,
                &format!("{lp}.mlp.gate_proj.weight"),
                None,
                false,
                precision,
            )?;
            let up_proj = reader.load_linear_flex(
                &ctx,
                &format!("{lp}.mlp.up_proj.weight"),
                None,
                false,
                precision,
            )?;
            let down_proj = reader.load_linear_flex(
                &ctx,
                &format!("{lp}.mlp.down_proj.weight"),
                None,
                false,
                precision,
            )?;

            layers.push(TextEncoderLayer {
                input_layernorm,
                post_attention_layernorm,
                mixer,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        Self::new(ctx, config, embed_tokens, layers, final_norm)
    }

    /// Returns the text encoder configuration.
    #[must_use]
    pub const fn config(&self) -> &TextEncoderConfig {
        &self.config
    }

    /// Number of currently cached text entries.
    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Encodes `token_ids` under cache key `cache_key`, returning `(hidden_bf16_vec, seq_len,
    /// cache_hit)`.
    ///
    /// On a cache hit, returns the cached BF16 tensor directly without executing the 24-layer GPU
    /// forward pass. On a miss, executes the full causal BF16 forward pass on Metal and inserts
    /// into the 8-entry LRU cache.
    ///
    /// # Errors
    /// Returns [`DitError`] on empty token list, out-of-range token ID, or Metal dispatch error.
    pub fn encode_cached(
        &mut self,
        cache_key: &str,
        token_ids: &[u32],
    ) -> DitResult<(Vec<bf16>, usize, bool)> {
        if let Some(pos) = self.cache.iter().position(|(k, _, _)| k == cache_key)
            && let Some(entry) = self.cache.remove(pos)
        {
            let vals = entry.1.clone();
            let seq_len = entry.2;
            self.cache.push_front(entry);
            return Ok((vals, seq_len, true));
        }

        let vals = self.encode_tokens(token_ids)?;
        let seq_len = token_ids.len();

        if self.cache.len() >= self.cache_capacity {
            let _ = self.cache.pop_back();
        }
        self.cache
            .push_front((cache_key.to_owned(), vals.clone(), seq_len));
        Ok((vals, seq_len, false))
    }

    /// Executes the causal BF16 forward pass for `token_ids` and returns `[seq_len * hidden_size]`
    /// BF16.
    ///
    /// # Errors
    /// Returns [`DitError`] on empty input, token ID out of vocab range, or GPU dispatch error.
    #[allow(clippy::too_many_lines)]
    pub fn encode_tokens(&self, token_ids: &[u32]) -> DitResult<Vec<bf16>> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(DitError::Shape(
                "text encoder token_ids cannot be empty".to_owned(),
            ));
        }
        if token_ids
            .iter()
            .any(|&id| (id as usize) >= self.config.vocab_size)
        {
            return Err(DitError::Shape(format!(
                "text encoder token ID exceeds vocab_size {}",
                self.config.vocab_size
            )));
        }

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qkv_dim = (2 * cfg.gdn_num_k_heads + cfg.gdn_num_v_heads) * cfg.gdn_head_dim;
        let v_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
        let q_gate_dim = cfg.num_heads * 2 * cfg.head_dim;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        let ids_buf = self.ctx.buffer_from_slice(token_ids)?;
        let hidden = self.ctx.alloc_buffer(seq_len * h * 2)?;
        let hidden_next = self.ctx.alloc_buffer(seq_len * h * 2)?;
        let final_out = self.ctx.alloc_buffer(seq_len * h * 2)?;

        // Read-only zeroed initial states (commit_len = 0 & update_state = false never write them).
        let zero_conv_state =
            self.ctx.buffer_from_slice(&vec![
                bf16::ZERO;
                qkv_dim * cfg.conv_kernel.saturating_sub(1).max(1)
            ])?;
        let zero_rec_state = self.ctx.buffer_from_slice(&vec![
            0.0f32;
            cfg.gdn_num_v_heads
                * cfg.gdn_head_dim
                * cfg.gdn_head_dim
        ])?;

        let wy_bytes = gdn_wy_scratch_bytes(
            seq_len,
            cfg.gdn_num_v_heads,
            cfg.gdn_head_dim,
            cfg.gdn_head_dim,
        );
        let scratch_bytes = (seq_len
            * (h * 8 + inter * 8 + qkv_dim * 6 + v_dim * 8 + q_gate_dim * 6 + kv_dim * 6)
            + wy_bytes
            + 2 * 1024 * 1024)
            .max(8 * 1024 * 1024);
        let arena = ScratchArena::new(&self.ctx, scratch_bytes)?;

        let normed = arena.alloc_elems::<bf16>(seq_len * h)?;
        let mixer_out = arena.alloc_elems::<bf16>(seq_len * h)?;
        let qkv_raw = arena.alloc_elems::<bf16>(seq_len * qkv_dim)?;
        let qkv_conv = arena.alloc_elems::<bf16>(seq_len * qkv_dim)?;
        let z_buf = arena.alloc_elems::<bf16>(seq_len * v_dim)?;
        let a_buf = arena.alloc_elems::<bf16>(seq_len * cfg.gdn_num_v_heads)?;
        let b_buf = arena.alloc_elems::<bf16>(seq_len * cfg.gdn_num_v_heads)?;
        let y_scan_f32 = arena.alloc_elems::<f32>(seq_len * v_dim)?;
        let y_norm = arena.alloc_elems::<bf16>(seq_len * v_dim)?;
        let wy_scratch = if seq_len >= 32 {
            arena.alloc(wy_bytes).ok()
        } else {
            None
        };
        let q_gate = arena.alloc_elems::<bf16>(seq_len * q_gate_dim)?;
        let q_only = arena.alloc_elems::<bf16>(seq_len * q_dim)?;
        let gate = arena.alloc_elems::<bf16>(seq_len * q_dim)?;
        let k_raw = arena.alloc_elems::<bf16>(seq_len * kv_dim)?;
        let v_raw = arena.alloc_elems::<bf16>(seq_len * kv_dim)?;
        let q_normed = arena.alloc_elems::<bf16>(seq_len * q_dim)?;
        let k_normed = arena.alloc_elems::<bf16>(seq_len * kv_dim)?;
        let attn_out = arena.alloc_elems::<bf16>(seq_len * q_dim)?;
        let mlp_norm = arena.alloc_elems::<bf16>(seq_len * h)?;
        let gate_out = arena.alloc_elems::<bf16>(seq_len * inter)?;
        let up_out = arena.alloc_elems::<bf16>(seq_len * inter)?;
        let swiglu_out = arena.alloc_elems::<bf16>(seq_len * inter)?;
        let mlp_out = arena.alloc_elems::<bf16>(seq_len * h)?;

        let batch = self.ctx.begin_unretained_batch()?;
        encode_embed_lookup_bf16(
            &self.ctx,
            &batch,
            self.embed_tokens.as_slice(),
            ids_buf.as_slice(),
            hidden.as_slice(),
            seq_len,
            h,
            cfg.vocab_size,
        )?;

        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        for layer in &self.layers {
            encode_rmsnorm_offset_bf16(
                &self.ctx,
                &batch,
                hidden.as_slice(),
                layer.input_layernorm.as_slice(),
                normed,
                seq_len,
                h,
                cfg.rms_norm_eps,
            )?;

            match &layer.mixer {
                TextLayerMixer::Gdn(g) => {
                    encode_linear(&self.ctx, &batch, normed, &g.in_proj_qkv, qkv_raw, seq_len)?;
                    encode_linear(&self.ctx, &batch, normed, &g.in_proj_z, z_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, normed, &g.in_proj_a, a_buf, seq_len)?;
                    encode_linear(&self.ctx, &batch, normed, &g.in_proj_b, b_buf, seq_len)?;

                    encode_causal_conv1d_silu_bf16(
                        &self.ctx,
                        &batch,
                        qkv_raw,
                        g.conv1d_weight.as_slice(),
                        zero_conv_state.as_slice(),
                        qkv_conv,
                        CausalConv1dParams {
                            seq_len,
                            channels: qkv_dim,
                            kernel_size: cfg.conv_kernel,
                            has_state: false,
                            update_state: false,
                            reverse: false,
                        },
                    )?;

                    encode_gdn_chunkwise_wy_f32(
                        &self.ctx,
                        &batch,
                        qkv_conv,
                        b_buf,
                        a_buf,
                        g.a_log.as_slice(),
                        g.dt_bias.as_slice(),
                        zero_rec_state.as_slice(),
                        y_scan_f32,
                        wy_scratch,
                        GdnScanParams {
                            seq_len,
                            commit_len: 0,
                            num_k_heads: cfg.gdn_num_k_heads,
                            num_v_heads: cfg.gdn_num_v_heads,
                            head_k_dim: cfg.gdn_head_dim,
                            head_v_dim: cfg.gdn_head_dim,
                        },
                    )?;

                    encode_rmsnorm_gated_bf16(
                        &self.ctx,
                        &batch,
                        y_scan_f32,
                        z_buf,
                        g.norm_weight.as_slice(),
                        y_norm,
                        seq_len * cfg.gdn_num_v_heads,
                        cfg.gdn_head_dim,
                        cfg.rms_norm_eps,
                    )?;

                    encode_linear(&self.ctx, &batch, y_norm, &g.out_proj, mixer_out, seq_len)?;
                }
                TextLayerMixer::FullAttn(a) => {
                    encode_linear(&self.ctx, &batch, normed, &a.q_proj, q_gate, seq_len)?;
                    encode_linear(&self.ctx, &batch, normed, &a.k_proj, k_raw, seq_len)?;
                    encode_linear(&self.ctx, &batch, normed, &a.v_proj, v_raw, seq_len)?;

                    encode_split_q_gate_bf16(
                        &self.ctx,
                        &batch,
                        q_gate,
                        q_only,
                        gate,
                        seq_len,
                        cfg.num_heads,
                        cfg.head_dim,
                    )?;
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        q_only,
                        a.q_norm.as_slice(),
                        q_normed,
                        seq_len * cfg.num_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                    )?;
                    encode_rmsnorm_offset_bf16(
                        &self.ctx,
                        &batch,
                        k_raw,
                        a.k_norm.as_slice(),
                        k_normed,
                        seq_len * cfg.num_kv_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                    )?;
                    encode_partial_rope_bf16(
                        &self.ctx,
                        &batch,
                        q_normed,
                        seq_len,
                        cfg.num_heads,
                        cfg.head_dim,
                        cfg.rope_dim,
                        0,
                        cfg.rope_theta,
                    )?;
                    encode_partial_rope_bf16(
                        &self.ctx,
                        &batch,
                        k_normed,
                        seq_len,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        cfg.rope_dim,
                        0,
                        cfg.rope_theta,
                    )?;
                    encode_sdpa_gqa_gated_bf16(
                        &self.ctx,
                        &batch,
                        q_normed,
                        k_normed,
                        v_raw,
                        Some(gate),
                        attn_out,
                        SdpaParams {
                            l_q: seq_len,
                            l_k: seq_len,
                            num_q_heads: cfg.num_heads,
                            num_kv_heads: cfg.num_kv_heads,
                            head_dim: cfg.head_dim,
                            scale: attn_scale,
                            is_causal: true,
                            q_offset: 0,
                        },
                    )?;
                    encode_linear(&self.ctx, &batch, attn_out, &a.o_proj, mixer_out, seq_len)?;
                }
            }

            encode_add_rmsnorm_offset_bf16(
                &self.ctx,
                &batch,
                hidden.as_slice(),
                mixer_out,
                layer.post_attention_layernorm.as_slice(),
                hidden_next.as_slice(),
                mlp_norm,
                seq_len,
                h,
                cfg.rms_norm_eps,
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                mlp_norm,
                &layer.gate_proj,
                gate_out,
                seq_len,
            )?;
            encode_linear(&self.ctx, &batch, mlp_norm, &layer.up_proj, up_out, seq_len)?;
            encode_swiglu_bf16(
                &self.ctx,
                &batch,
                gate_out,
                up_out,
                swiglu_out,
                seq_len * inter,
            )?;
            encode_linear(
                &self.ctx,
                &batch,
                swiglu_out,
                &layer.down_proj,
                mlp_out,
                seq_len,
            )?;
            encode_add_bf16(
                &self.ctx,
                &batch,
                hidden_next.as_slice(),
                mlp_out,
                hidden.as_slice(),
                seq_len * h,
            )?;
        }

        encode_rmsnorm_offset_bf16(
            &self.ctx,
            &batch,
            hidden.as_slice(),
            self.final_norm.as_slice(),
            final_out.as_slice(),
            seq_len,
            h,
            cfg.rms_norm_eps,
        )?;
        batch.commit_and_wait()?;
        Ok(final_out.read_vec::<bf16>(0, seq_len * h)?)
    }
}

/// Pair of causal BF16 text encoders (`prompt_encoder`, `lyrics_encoder`) plus their linear
/// projections (`prompt_proj`, `lyric_proj`) into the `DiT` hidden space (`1024 -> 2048`).
#[derive(Debug)]
pub struct DitConditionProjector {
    ctx: Arc<MetalContext>,
    prompt_encoder: TextEncoder,
    lyrics_encoder: TextEncoder,
    prompt_proj: LinearWeight,
    lyric_proj: LinearWeight,
    _residency: MetalResidencySet,
}

impl DitConditionProjector {
    /// Loads both text encoders and their `DiT` linear projections from `dit/weights.safetensors`.
    ///
    /// # Errors
    /// Returns [`DitError`] on missing tensor or GPU error.
    #[allow(clippy::too_many_lines)]
    pub fn from_safetensors(
        ctx: Arc<MetalContext>,
        reader: &SafetensorsReader,
        text_cfg: &TextEncoderConfig,
        precision: WeightPrecision,
    ) -> DitResult<Self> {
        let prompt_encoder = TextEncoder::from_safetensors(
            Arc::clone(&ctx),
            reader,
            "prompt_encoder",
            text_cfg.clone(),
            precision,
        )?;
        let lyrics_encoder = TextEncoder::from_safetensors(
            Arc::clone(&ctx),
            reader,
            "lyrics_encoder",
            text_cfg.clone(),
            precision,
        )?;
        let prompt_proj = reader.load_linear_flex(
            &ctx,
            "model.prompt_proj.weight",
            Some("model.prompt_proj.bias"),
            false,
            WeightPrecision::Bf16,
        )?;
        let lyric_proj = reader.load_linear_flex(
            &ctx,
            "model.lyric_proj.weight",
            Some("model.lyric_proj.bias"),
            false,
            WeightPrecision::Bf16,
        )?;
        let mut residency = ctx.new_residency_set(16)?;
        prompt_proj.add_to_residency(&mut residency);
        lyric_proj.add_to_residency(&mut residency);
        residency.commit_and_request();
        ctx.attach_residency_set(&residency);

        Ok(Self {
            ctx,
            prompt_encoder,
            lyrics_encoder,
            prompt_proj,
            lyric_proj,
            _residency: residency,
        })
    }

    /// Encodes and projects `(prompt_ids, lyric_ids)` into the concatenated `DiT` prefix tensor
    /// `[prompt_len + lyric_len, dit_hidden]` in BF16, returning `(prefix_bf16, prefix_len)`.
    ///
    /// # Errors
    /// Returns [`DitError`] on encoding or projection failure.
    pub fn encode_prefix(
        &mut self,
        prompt_key: &str,
        prompt_ids: &[u32],
        lyric_key: &str,
        lyric_ids: &[u32],
    ) -> DitResult<(Vec<bf16>, usize)> {
        let (p_raw, p_len, _) = self.prompt_encoder.encode_cached(prompt_key, prompt_ids)?;
        let (l_raw, l_len, _) = self.lyrics_encoder.encode_cached(lyric_key, lyric_ids)?;
        let out_dim = self.prompt_proj.out_features();

        let p_in = self.ctx.buffer_from_slice(&p_raw)?;
        let l_in = self.ctx.buffer_from_slice(&l_raw)?;
        let p_out = self.ctx.alloc_buffer(p_len * out_dim * 2)?;
        let l_out = self.ctx.alloc_buffer(l_len * out_dim * 2)?;

        let batch = self.ctx.begin_batch()?;
        encode_linear(
            &self.ctx,
            &batch,
            p_in.as_slice(),
            &self.prompt_proj,
            p_out.as_slice(),
            p_len,
        )?;
        encode_linear(
            &self.ctx,
            &batch,
            l_in.as_slice(),
            &self.lyric_proj,
            l_out.as_slice(),
            l_len,
        )?;
        batch.commit_and_wait()?;

        let mut prefix = p_out.read_vec::<bf16>(0, p_len * out_dim)?;
        prefix.extend_from_slice(&l_out.read_vec::<bf16>(0, l_len * out_dim)?);
        Ok((prefix, p_len + l_len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_linear(
        ctx: &MetalContext,
        out_f: usize,
        in_f: usize,
        val: f32,
    ) -> DitResult<LinearWeight> {
        let data = vec![bf16::from_f32(val); out_f * in_f];
        let weight = ctx.buffer_from_slice(&data)?;
        Ok(LinearWeight::Bf16 {
            weight,
            bias: None,
            in_features: in_f,
            out_features: out_f,
        })
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn test_should_encode_text_causally_in_bf16_and_hit_lru_cache() -> DitResult<()> {
        let ctx = Arc::new(MetalContext::new()?);
        let cfg = TextEncoderConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            rope_dim: 8,
            rope_theta: 10_000.0,
            gdn_num_v_heads: 2,
            gdn_num_k_heads: 2,
            gdn_head_dim: 32,
            conv_kernel: 4,
            rms_norm_eps: 1e-6,
        };
        let embed_data: Vec<bf16> = (0..cfg.vocab_size * cfg.hidden_size)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let v = ((i % 13) as f32 - 6.0) * 0.05;
                bf16::from_f32(v)
            })
            .collect();
        let embed_tokens = ctx.buffer_from_slice(&embed_data)?;
        let final_norm = ctx.buffer_from_slice(&vec![bf16::from_f32(0.0); cfg.hidden_size])?;
        let qkv_dim = (2 * cfg.gdn_num_k_heads + cfg.gdn_num_v_heads) * cfg.gdn_head_dim;
        let v_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;

        let gdn_layer = TextEncoderLayer {
            input_layernorm: ctx.buffer_from_slice(&vec![bf16::from_f32(0.0); cfg.hidden_size])?,
            post_attention_layernorm: ctx
                .buffer_from_slice(&vec![bf16::from_f32(0.0); cfg.hidden_size])?,
            mixer: TextLayerMixer::Gdn(TextGdnWeights {
                in_proj_qkv: mk_linear(&ctx, qkv_dim, cfg.hidden_size, 0.01)?,
                in_proj_z: mk_linear(&ctx, v_dim, cfg.hidden_size, 0.01)?,
                in_proj_a: mk_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, 0.01)?,
                in_proj_b: mk_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, 0.01)?,
                conv1d_weight: ctx
                    .buffer_from_slice(&vec![bf16::from_f32(0.02); qkv_dim * cfg.conv_kernel])?,
                a_log: ctx.buffer_from_slice(&vec![0.0f32; cfg.gdn_num_v_heads])?,
                dt_bias: ctx.buffer_from_slice(&vec![0.0f32; cfg.gdn_num_v_heads])?,
                norm_weight: ctx.buffer_from_slice(&vec![bf16::from_f32(1.0); cfg.gdn_head_dim])?,
                out_proj: mk_linear(&ctx, cfg.hidden_size, v_dim, 0.01)?,
            }),
            gate_proj: mk_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 0.01)?,
            up_proj: mk_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 0.01)?,
            down_proj: mk_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, 0.01)?,
        };

        let attn_layer = TextEncoderLayer {
            input_layernorm: ctx.buffer_from_slice(&vec![bf16::from_f32(0.0); cfg.hidden_size])?,
            post_attention_layernorm: ctx
                .buffer_from_slice(&vec![bf16::from_f32(0.0); cfg.hidden_size])?,
            mixer: TextLayerMixer::FullAttn(TextAttnWeights {
                q_proj: mk_linear(
                    &ctx,
                    cfg.num_heads * 2 * cfg.head_dim,
                    cfg.hidden_size,
                    0.01,
                )?,
                k_proj: mk_linear(&ctx, cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, 0.01)?,
                v_proj: mk_linear(&ctx, cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, 0.01)?,
                o_proj: mk_linear(&ctx, cfg.hidden_size, cfg.num_heads * cfg.head_dim, 0.01)?,
                q_norm: ctx.buffer_from_slice(&vec![bf16::from_f32(0.0); cfg.head_dim])?,
                k_norm: ctx.buffer_from_slice(&vec![bf16::from_f32(0.0); cfg.head_dim])?,
            }),
            gate_proj: mk_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 0.01)?,
            up_proj: mk_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 0.01)?,
            down_proj: mk_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, 0.01)?,
        };

        let mut enc = TextEncoder::new(
            ctx,
            cfg,
            embed_tokens,
            vec![gdn_layer, attn_layer],
            final_norm,
        )?;
        let (vals1, len1, hit1) = enc.encode_cached("prompt:synthpop", &[1, 5, 12, 3])?;
        assert!(!hit1);
        assert_eq!(len1, 4);
        assert_eq!(enc.cache_len(), 1);
        assert!(vals1.iter().all(|v| v.to_f32().is_finite()));

        let (vals2, len2, hit2) = enc.encode_cached("prompt:synthpop", &[1, 5, 12, 3])?;
        assert!(hit2);
        assert_eq!(len2, 4);
        assert_eq!(vals1, vals2);
        Ok(())
    }
}

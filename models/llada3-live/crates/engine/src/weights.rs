//! Weight containers, offline MLA absorption splitting (`W_UK` / `W_UV`), BF16 safetensors
//! loading, load-time Q4/Q8 quantization, and synthetic builders for `tensa-llada3-live`
//! (`clade:RFC-175`, `clade:DES-598`).
#![forbid(unsafe_code)]

use std::path::Path;

use half::bf16;
use safetensors::{Dtype, SafeTensors};
use tensa_core::{Backend, DeviceBuffer, SafetensorsRepo, quantize_bf16_mlx_affine};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight, SwiGluMoeQ4Bank};

use crate::{
    config::{ThinkerTextConfig, WeightPrecision},
    error::{Llada3Error, Result},
};

/// KDA layer GPU weights.
#[derive(Debug)]
pub struct KdaLayerWeights<B: Backend> {
    /// Fused `[q_proj; k_proj; v_proj]` stacked `[3 * width, hidden]`.
    pub qkv_proj: SharedLinearWeight<B>,
    /// Stacked causal depthwise conv1d weights `[3, width, kernel_size]` FP32.
    pub conv_w_f32: B::Buffer,
    /// Stacked right preview depthwise conv1d weights `[3, width, kernel_size - 1]` FP32.
    pub conv_right_w_f32: B::Buffer,
    /// Log-decay scale `A_log[H]` FP32.
    pub a_log_f32: B::Buffer,
    /// Per-channel decay bias `dt_bias[H * D]` FP32.
    pub dt_bias_f32: B::Buffer,
    /// Channel-wise decay projection `f_proj[width, hidden]`.
    pub f_proj: SharedLinearWeight<B>,
    /// Scalar beta projection `b_proj[H, hidden]` BF16.
    pub b_proj: B::Buffer,
    /// Output gate projection `g_proj[width, hidden]`.
    pub g_proj: SharedLinearWeight<B>,
    /// Gated RMSNorm weight `o_norm[D]` BF16.
    pub o_norm_w: B::Buffer,
    /// Output projection `o_proj[hidden, width]`.
    pub o_proj: SharedLinearWeight<B>,
}

/// MLA layer GPU weights with offline-split absorption matrices `W_UK` and `W_UV`.
#[derive(Debug)]
pub struct MlaLayerWeights<B: Backend> {
    /// Query low-rank down projection `[q_lora_rank, hidden]`.
    pub q_a_proj: SharedLinearWeight<B>,
    /// Query latent RMSNorm `[q_lora_rank]` BF16.
    pub q_a_norm: B::Buffer,
    /// Query up projection `[H * qk_head_dim, q_lora_rank]`.
    pub q_b_proj: SharedLinearWeight<B>,
    /// Joint KV latent + MQA RoPE key projection `[kv_lora_rank + qk_rope_head_dim, hidden]`.
    pub kv_a_proj: SharedLinearWeight<B>,
    /// KV latent RMSNorm `[kv_lora_rank]` BF16.
    pub kv_a_norm: B::Buffer,
    /// Per-head absorbed K projection `W_UK[h]: [kv_lora_rank, qk_nope_head_dim]` (maps `q_nope ->
    /// q_abs`).
    pub w_uk: Vec<SharedLinearWeight<B>>,
    /// Per-head absorbed V projection `W_UV[h]: [v_head_dim, kv_lora_rank]` (maps `latent_out ->
    /// v_out`).
    pub w_uv: Vec<SharedLinearWeight<B>>,
    /// Head-wise output gate `g_proj[H, hidden]` BF16.
    pub g_proj: B::Buffer,
    /// Output projection `dense[hidden, H * v_head_dim]`.
    pub dense: SharedLinearWeight<B>,
}

/// Attention block weights for one Thinker layer.
#[derive(Debug)]
pub enum ThinkerAttnWeights<B: Backend> {
    /// Kimi Delta Attention (18 of 24 layers).
    Kda(KdaLayerWeights<B>),
    /// Multi-Head Latent Attention (6 of 24 layers).
    Mla(MlaLayerWeights<B>),
}

/// Dense SwiGLU MLP weights (used for L0 dense layer and MoE shared experts).
#[derive(Debug)]
pub struct SwiGluMlpWeights<B: Backend> {
    /// Gate projection `[inter, hidden]`.
    pub gate_proj: SharedLinearWeight<B>,
    /// Up projection `[inter, hidden]`.
    pub up_proj: SharedLinearWeight<B>,
    /// Down projection `[hidden, inter]`.
    pub down_proj: SharedLinearWeight<B>,
}

impl<B: Backend> SwiGluMlpWeights<B> {
    /// Device bytes held by this MLP.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.gate_proj.memory_bytes() + self.up_proj.memory_bytes() + self.down_proj.memory_bytes()
    }
}

/// Stacked routed expert weights (BF16 or MLX-Affine Q4).
#[derive(Debug)]
pub enum SwiGluExpertBank<B: Backend> {
    /// Lossless BF16 `[E, inter, hidden]` / `[E, hidden, inter]`.
    Bf16 {
        /// Stacked `gate_proj` `[E, inter, hidden]`.
        w_gate: B::Buffer,
        /// Stacked `up_proj` `[E, inter, hidden]`.
        w_up: B::Buffer,
        /// Stacked `down_proj` `[E, hidden, inter]`.
        w_down: B::Buffer,
    },
    /// MLX-Affine Q4 group-64/32 stacked expert banks.
    Q4 {
        /// Stacked Q4 `gate_proj`.
        w_gate: SwiGluMoeQ4Bank<B>,
        /// Stacked Q4 `up_proj`.
        w_up: SwiGluMoeQ4Bank<B>,
        /// Stacked Q4 `down_proj`.
        w_down: SwiGluMoeQ4Bank<B>,
    },
}

impl<B: Backend> SwiGluExpertBank<B> {
    /// Total device memory bytes for all routed experts in one layer.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Bf16 {
                w_gate,
                w_up,
                w_down,
            } => w_gate.len_bytes() + w_up.len_bytes() + w_down.len_bytes(),
            Self::Q4 {
                w_gate,
                w_up,
                w_down,
            } => w_gate.memory_bytes() + w_up.memory_bytes() + w_down.memory_bytes(),
        }
    }
}

/// MoE FFN layer weights (router + 128 routed experts + 1 shared expert).
#[derive(Debug)]
pub struct MoeLayerWeights<B: Backend> {
    /// Router linear weight `[E, hidden]` BF16.
    pub gate_w_bf16: B::Buffer,
    /// Auxiliary-loss-free routing correction bias `[E]` FP32.
    pub expert_bias_f32: B::Buffer,
    /// Stacked 128 routed experts (BF16 or Q4).
    pub experts: SwiGluExpertBank<B>,
    /// Always-active shared expert.
    pub shared: SwiGluMlpWeights<B>,
}

/// FFN block weights for one Thinker layer.
#[derive(Debug)]
pub enum ThinkerFfnWeights<B: Backend> {
    /// Leading dense SwiGLU layer (layer 0).
    Dense(SwiGluMlpWeights<B>),
    /// 128-expert Top-8 MoE layer (layers 1..23).
    Moe(MoeLayerWeights<B>),
}

/// Single Thinker Transformer decoder layer weights.
#[derive(Debug)]
pub struct ThinkerLayerWeights<B: Backend> {
    /// Input RMSNorm weight `[hidden]` BF16.
    pub input_norm: B::Buffer,
    /// KDA or MLA attention weights.
    pub attn: ThinkerAttnWeights<B>,
    /// Post-attention RMSNorm weight `[hidden]` BF16.
    pub post_norm: B::Buffer,
    /// Dense or MoE FFN weights.
    pub ffn: ThinkerFfnWeights<B>,
}

/// Per-head absorbed MLA projection pair `(W_UK, W_UV)`.
pub type MlaAbsorbedPair<B> = (Vec<SharedLinearWeight<B>>, Vec<SharedLinearWeight<B>>);

/// Complete GPU-resident Thinker language backbone weights.
#[derive(Debug)]
pub struct ThinkerWeights<B: Backend> {
    /// Validated backbone hyperparameters.
    pub cfg: ThinkerTextConfig,
    /// Token embedding table `[vocab_size, hidden]` BF16.
    pub word_embeddings: B::Buffer,
    /// 24 decoder layers.
    pub layers: Vec<ThinkerLayerWeights<B>>,
    /// Final RMSNorm `[hidden]` BF16.
    pub final_norm: B::Buffer,
    /// Output LM head `[vocab_size, hidden]` (kept non-Marlin for fused `lm_head_argmax`).
    pub lm_head: SharedLinearWeight<B>,
}

impl<B: Backend> ThinkerWeights<B> {
    /// Total GPU memory footprint in bytes across all Thinker language weights.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.word_embeddings.len_bytes()
            + self.final_norm.len_bytes()
            + self.lm_head.memory_bytes();
        for l in &self.layers {
            total += l.input_norm.len_bytes() + l.post_norm.len_bytes();
            total += match &l.attn {
                ThinkerAttnWeights::Kda(k) => {
                    k.qkv_proj.memory_bytes()
                        + k.conv_w_f32.len_bytes()
                        + k.conv_right_w_f32.len_bytes()
                        + k.a_log_f32.len_bytes()
                        + k.dt_bias_f32.len_bytes()
                        + k.f_proj.memory_bytes()
                        + k.b_proj.len_bytes()
                        + k.g_proj.memory_bytes()
                        + k.o_norm_w.len_bytes()
                        + k.o_proj.memory_bytes()
                }
                ThinkerAttnWeights::Mla(m) => {
                    m.q_a_proj.memory_bytes()
                        + m.q_b_proj.memory_bytes()
                        + m.kv_a_proj.memory_bytes()
                        + m.g_proj.len_bytes()
                        + m.dense.memory_bytes()
                        + m.w_uk
                            .iter()
                            .map(SharedLinearWeight::memory_bytes)
                            .sum::<usize>()
                        + m.w_uv
                            .iter()
                            .map(SharedLinearWeight::memory_bytes)
                            .sum::<usize>()
                }
            };
            total += match &l.ffn {
                ThinkerFfnWeights::Dense(d) => d.memory_bytes(),
                ThinkerFfnWeights::Moe(m) => {
                    m.gate_w_bf16.len_bytes()
                        + m.expert_bias_f32.len_bytes()
                        + m.experts.memory_bytes()
                        + m.shared.memory_bytes()
                }
            };
        }
        total
    }

    /// Splits a raw `kv_b_proj` matrix `[H * (qk_nope + v_dim), kv_lora_rank]` (BF16 bytes) into
    /// per-head absorbed projections:
    /// - `W_UK[h]`: `[kv_lora_rank, qk_nope]` (transposed K-nope block so `q_nope @ W_UK^T =
    ///   q_abs`)
    /// - `W_UV[h]`: `[v_dim, kv_lora_rank]` (V block so `latent_out @ W_UV^T = v_out`)
    ///
    /// # Errors
    ///
    /// Returns [`Llada3Error::InvalidArg`] on shape mismatch or propagates GPU errors.
    pub fn split_mla_kv_b_proj(
        dev: &B,
        kv_b_bf16: &[u8],
        cfg: &ThinkerTextConfig,
        quant_bits: LoadTimeQuantBits,
    ) -> Result<MlaAbsorbedPair<B>> {
        let h = cfg.num_attention_heads;
        let dn = cfg.qk_nope_head_dim;
        let dv = cfg.v_head_dim;
        let dk = cfg.kv_lora_rank;
        let rows_per_head = dn + dv;
        let expected = h * rows_per_head * dk * 2;
        if kv_b_bf16.len() != expected {
            return Err(Llada3Error::invalid_arg(
                "kv_b_proj",
                format!("expected {expected} BF16 bytes, got {}", kv_b_bf16.len()),
            ));
        }

        let mut w_uk = Vec::with_capacity(h);
        let mut w_uv = Vec::with_capacity(h);
        for hi in 0..h {
            // W_UK[h]: transpose [dn, dk] -> [dk, dn]
            let mut uk = vec![0u8; dk * dn * 2];
            for r in 0..dn {
                let src_row = (hi * rows_per_head + r) * dk;
                for c in 0..dk {
                    let src = (src_row + c) * 2;
                    let dst = (c * dn + r) * 2;
                    uk[dst] = kv_b_bf16[src];
                    uk[dst + 1] = kv_b_bf16[src + 1];
                }
            }
            w_uk.push(SharedLinearWeight::from_bf16_bytes(
                dev, &uk, dk, dn, quant_bits, true,
            )?);

            // W_UV[h]: contiguous slice [dv, dk]
            let uv_start = (hi * rows_per_head + dn) * dk * 2;
            let uv_end = uv_start + dv * dk * 2;
            w_uv.push(SharedLinearWeight::from_bf16_bytes(
                dev,
                &kv_b_bf16[uv_start..uv_end],
                dv,
                dk,
                quant_bits,
                true,
            )?);
        }
        Ok((w_uk, w_uv))
    }

    /// Loads `thinker/model.safetensors` from `thinker_dir` into GPU memory using `precision`.
    ///
    /// Loads BF16 Thinker weights from a single-file or sharded `thinker/` checkpoint directory
    /// via `SafetensorsRepo` (direct `pread`, zero full-file heap copy).
    ///
    /// # Errors
    ///
    /// Returns I/O, safetensors, shape, or GPU upload errors.
    pub fn load_from_dir(
        dev: &B,
        thinker_dir: &Path,
        cfg: ThinkerTextConfig,
        precision: WeightPrecision,
    ) -> Result<Self> {
        cfg.validate()?;
        let st = SafetensorsRepo::open(thinker_dir)?;

        let (dense_q, expert_q4, lm_q) = precision_policy(precision);
        let prefix = "thinker.language_model.model";
        let word_embeddings = dev.device_buffer_from_slice(&read_bf16(
            &st,
            &format!("{prefix}.word_embeddings.weight"),
        )?)?;
        let final_norm =
            dev.device_buffer_from_slice(&read_bf16(&st, &format!("{prefix}.norm.weight"))?)?;
        let lm_head = SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(&st, "thinker.language_model.lm_head.weight")?,
            cfg.vocab_size,
            cfg.hidden_size,
            lm_q,
            false,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}.layers.{idx}");
            let input_norm = dev.device_buffer_from_slice(&read_bf16(
                &st,
                &format!("{lp}.input_layernorm.weight"),
            )?)?;
            let post_norm = dev.device_buffer_from_slice(&read_bf16(
                &st,
                &format!("{lp}.post_attention_layernorm.weight"),
            )?)?;

            let attn = if cfg.is_mla_layer(idx) {
                let ap = format!("{lp}.attention");
                let (w_uk, w_uv) = Self::split_mla_kv_b_proj(
                    dev,
                    &read_bf16(&st, &format!("{ap}.kv_b_proj.weight"))?,
                    &cfg,
                    dense_q,
                )?;
                ThinkerAttnWeights::Mla(MlaLayerWeights {
                    q_a_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &read_bf16(&st, &format!("{ap}.q_a_proj.weight"))?,
                        cfg.q_lora_rank,
                        cfg.hidden_size,
                        dense_q,
                        true,
                    )?,
                    q_a_norm: dev.device_buffer_from_slice(&read_bf16(
                        &st,
                        &format!("{ap}.q_a_layernorm.weight"),
                    )?)?,
                    q_b_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &read_bf16(&st, &format!("{ap}.q_b_proj.weight"))?,
                        cfg.num_attention_heads * cfg.qk_head_dim,
                        cfg.q_lora_rank,
                        dense_q,
                        true,
                    )?,
                    kv_a_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &read_bf16(&st, &format!("{ap}.kv_a_proj_with_mqa.weight"))?,
                        cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                        cfg.hidden_size,
                        dense_q,
                        true,
                    )?,
                    kv_a_norm: dev.device_buffer_from_slice(&read_bf16(
                        &st,
                        &format!("{ap}.kv_a_layernorm.weight"),
                    )?)?,
                    w_uk,
                    w_uv,
                    g_proj: dev.device_buffer_from_slice(&read_bf16(
                        &st,
                        &format!("{ap}.g_proj.weight"),
                    )?)?,
                    dense: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &read_bf16(&st, &format!("{ap}.dense.weight"))?,
                        cfg.hidden_size,
                        cfg.num_attention_heads * cfg.v_head_dim,
                        dense_q,
                        true,
                    )?,
                })
            } else {
                let ap = format!("{lp}.attention");
                let width = cfg.num_attention_heads * cfg.head_dim;
                let mut qkv = Vec::with_capacity(3 * width * cfg.hidden_size * 2);
                for n in ["q", "k", "v"] {
                    qkv.extend_from_slice(&read_bf16(&st, &format!("{ap}.{n}_proj.weight"))?);
                }
                let mut conv_w = Vec::with_capacity(3 * width * cfg.short_conv_kernel_size * 4);
                let mut conv_rw =
                    Vec::with_capacity(3 * width * (cfg.short_conv_kernel_size - 1) * 4);
                for n in ["q", "k", "v"] {
                    conv_w.extend_from_slice(&read_f32_bytes(
                        &st,
                        &format!("{ap}.{n}_conv1d.weight"),
                    )?);
                    conv_rw.extend_from_slice(&read_f32_bytes(
                        &st,
                        &format!("{ap}.{n}_conv1d_right.weight"),
                    )?);
                }
                ThinkerAttnWeights::Kda(KdaLayerWeights {
                    qkv_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &qkv,
                        3 * width,
                        cfg.hidden_size,
                        dense_q,
                        true,
                    )?,
                    conv_w_f32: dev.device_buffer_from_slice(&conv_w)?,
                    conv_right_w_f32: dev.device_buffer_from_slice(&conv_rw)?,
                    a_log_f32: dev
                        .device_buffer_from_slice(&read_f32_bytes(&st, &format!("{ap}.A_log"))?)?,
                    dt_bias_f32: dev.device_buffer_from_slice(&read_f32_bytes(
                        &st,
                        &format!("{ap}.dt_bias"),
                    )?)?,
                    f_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &read_bf16(&st, &format!("{ap}.f_proj.weight"))?,
                        width,
                        cfg.hidden_size,
                        dense_q,
                        true,
                    )?,
                    b_proj: dev.device_buffer_from_slice(&read_bf16(
                        &st,
                        &format!("{ap}.b_proj.weight"),
                    )?)?,
                    g_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &read_bf16(&st, &format!("{ap}.g_proj.weight"))?,
                        width,
                        cfg.hidden_size,
                        dense_q,
                        true,
                    )?,
                    o_norm_w: dev.device_buffer_from_slice(&read_bf16(
                        &st,
                        &format!("{ap}.o_norm.weight"),
                    )?)?,
                    o_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &read_bf16(&st, &format!("{ap}.o_proj.weight"))?,
                        cfg.hidden_size,
                        width,
                        dense_q,
                        true,
                    )?,
                })
            };

            let ffn = if cfg.is_moe_layer(idx) {
                let mp = format!("{lp}.mlp");
                let gate_w_bf16 =
                    dev.device_buffer_from_slice(&read_bf16(&st, &format!("{mp}.gate.weight"))?)?;
                let expert_bias_f32 = dev.device_buffer_from_slice(&read_f32_bytes(
                    &st,
                    &format!("{mp}.gate.expert_bias"),
                )?)?;
                let shared = load_mlp(
                    dev,
                    &st,
                    &format!("{mp}.shared_experts"),
                    cfg.hidden_size,
                    cfg.moe_shared_expert_intermediate_size,
                    dense_q,
                )?;
                let mut g_all = Vec::with_capacity(
                    cfg.num_experts * cfg.moe_intermediate_size * cfg.hidden_size * 2,
                );
                let mut u_all = Vec::with_capacity(
                    cfg.num_experts * cfg.moe_intermediate_size * cfg.hidden_size * 2,
                );
                let mut d_all = Vec::with_capacity(
                    cfg.num_experts * cfg.hidden_size * cfg.moe_intermediate_size * 2,
                );
                for e in 0..cfg.num_experts {
                    g_all.extend_from_slice(&read_bf16(
                        &st,
                        &format!("{mp}.experts.{e}.gate_proj.weight"),
                    )?);
                    u_all.extend_from_slice(&read_bf16(
                        &st,
                        &format!("{mp}.experts.{e}.up_proj.weight"),
                    )?);
                    d_all.extend_from_slice(&read_bf16(
                        &st,
                        &format!("{mp}.experts.{e}.down_proj.weight"),
                    )?);
                }
                let experts = build_expert_bank(
                    dev,
                    &g_all,
                    &u_all,
                    &d_all,
                    cfg.num_experts,
                    cfg.hidden_size,
                    cfg.moe_intermediate_size,
                    expert_q4,
                )?;
                ThinkerFfnWeights::Moe(MoeLayerWeights {
                    gate_w_bf16,
                    expert_bias_f32,
                    experts,
                    shared,
                })
            } else {
                ThinkerFfnWeights::Dense(load_mlp(
                    dev,
                    &st,
                    &format!("{lp}.mlp"),
                    cfg.hidden_size,
                    cfg.intermediate_size,
                    dense_q,
                )?)
            };

            layers.push(ThinkerLayerWeights {
                input_norm,
                attn,
                post_norm,
                ffn,
            });
        }

        Ok(Self {
            cfg,
            word_embeddings,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Builds deterministic synthetic Thinker weights for E2E parity testing & full-scale M5 Pro
    /// hardware benchmarking (supports both small unit shapes and full 7.9B-A1.3B dimensions).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn synthetic(
        dev: &B,
        cfg: ThinkerTextConfig,
        precision: WeightPrecision,
        seed: u64,
    ) -> Result<Self> {
        cfg.validate()?;
        let (dense_q, expert_q4, lm_q) = precision_policy(precision);
        let mut rng = DetRng::new(seed.wrapping_add(0x7100_0001));

        let d = cfg.hidden_size;
        let word_embeddings = dev.device_buffer_from_slice(&rng.bf16(cfg.vocab_size * d, 0.04))?;
        let final_norm = dev.device_buffer_from_slice(&ones_bf16(d))?;
        let lm_head = SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(cfg.vocab_size * d, 0.02),
            cfg.vocab_size,
            d,
            lm_q,
            false,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            let input_norm = dev.device_buffer_from_slice(&ones_bf16(d))?;
            let post_norm = dev.device_buffer_from_slice(&ones_bf16(d))?;
            let attn = if cfg.is_mla_layer(idx) {
                let kv_b = rng.bf16(
                    cfg.num_attention_heads
                        * (cfg.qk_nope_head_dim + cfg.v_head_dim)
                        * cfg.kv_lora_rank,
                    0.02,
                );
                let (w_uk, w_uv) = Self::split_mla_kv_b_proj(dev, &kv_b, &cfg, dense_q)?;
                ThinkerAttnWeights::Mla(MlaLayerWeights {
                    q_a_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(cfg.q_lora_rank * d, 0.02),
                        cfg.q_lora_rank,
                        d,
                        dense_q,
                        true,
                    )?,
                    q_a_norm: dev.device_buffer_from_slice(&ones_bf16(cfg.q_lora_rank))?,
                    q_b_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(
                            cfg.num_attention_heads * cfg.qk_head_dim * cfg.q_lora_rank,
                            0.02,
                        ),
                        cfg.num_attention_heads * cfg.qk_head_dim,
                        cfg.q_lora_rank,
                        dense_q,
                        true,
                    )?,
                    kv_a_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16((cfg.kv_lora_rank + cfg.qk_rope_head_dim) * d, 0.02),
                        cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                        d,
                        dense_q,
                        true,
                    )?,
                    kv_a_norm: dev.device_buffer_from_slice(&ones_bf16(cfg.kv_lora_rank))?,
                    w_uk,
                    w_uv,
                    g_proj: dev
                        .device_buffer_from_slice(&rng.bf16(cfg.num_attention_heads * d, 0.02))?,
                    dense: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(d * cfg.num_attention_heads * cfg.v_head_dim, 0.02),
                        d,
                        cfg.num_attention_heads * cfg.v_head_dim,
                        dense_q,
                        true,
                    )?,
                })
            } else {
                let w = cfg.num_attention_heads * cfg.head_dim;
                ThinkerAttnWeights::Kda(KdaLayerWeights {
                    qkv_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(3 * w * d, 0.02),
                        3 * w,
                        d,
                        dense_q,
                        true,
                    )?,
                    conv_w_f32: dev.device_buffer_from_slice(
                        &rng.f32(3 * w * cfg.short_conv_kernel_size, 0.15),
                    )?,
                    conv_right_w_f32: dev.device_buffer_from_slice(
                        &rng.f32(3 * w * (cfg.short_conv_kernel_size - 1), 0.15),
                    )?,
                    a_log_f32: dev
                        .device_buffer_from_slice(&rng.f32(cfg.num_attention_heads, 0.2))?,
                    dt_bias_f32: dev.device_buffer_from_slice(&rng.f32(w, 0.1))?,
                    f_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(w * d, 0.02),
                        w,
                        d,
                        dense_q,
                        true,
                    )?,
                    b_proj: dev
                        .device_buffer_from_slice(&rng.bf16(cfg.num_attention_heads * d, 0.02))?,
                    g_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(w * d, 0.02),
                        w,
                        d,
                        dense_q,
                        true,
                    )?,
                    o_norm_w: dev.device_buffer_from_slice(&ones_bf16(cfg.head_dim))?,
                    o_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(d * w, 0.02),
                        d,
                        w,
                        dense_q,
                        true,
                    )?,
                })
            };

            let ffn = if cfg.is_moe_layer(idx) {
                let mi = cfg.moe_intermediate_size;
                let si = cfg.moe_shared_expert_intermediate_size;
                let g_all = rng.bf16(cfg.num_experts * mi * d, 0.02);
                let u_all = rng.bf16(cfg.num_experts * mi * d, 0.02);
                let d_all = rng.bf16(cfg.num_experts * d * mi, 0.02);
                let experts = build_expert_bank(
                    dev,
                    &g_all,
                    &u_all,
                    &d_all,
                    cfg.num_experts,
                    d,
                    mi,
                    expert_q4,
                )?;
                ThinkerFfnWeights::Moe(MoeLayerWeights {
                    gate_w_bf16: dev
                        .device_buffer_from_slice(&rng.bf16(cfg.num_experts * d, 0.05))?,
                    expert_bias_f32: dev
                        .device_buffer_from_slice(&rng.f32(cfg.num_experts, 0.05))?,
                    experts,
                    shared: SwiGluMlpWeights {
                        gate_proj: SharedLinearWeight::from_bf16_bytes(
                            dev,
                            &rng.bf16(si * d, 0.02),
                            si,
                            d,
                            dense_q,
                            true,
                        )?,
                        up_proj: SharedLinearWeight::from_bf16_bytes(
                            dev,
                            &rng.bf16(si * d, 0.02),
                            si,
                            d,
                            dense_q,
                            true,
                        )?,
                        down_proj: SharedLinearWeight::from_bf16_bytes(
                            dev,
                            &rng.bf16(d * si, 0.02),
                            d,
                            si,
                            dense_q,
                            true,
                        )?,
                    },
                })
            } else {
                let inter = cfg.intermediate_size;
                ThinkerFfnWeights::Dense(SwiGluMlpWeights {
                    gate_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(inter * d, 0.02),
                        inter,
                        d,
                        dense_q,
                        true,
                    )?,
                    up_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(inter * d, 0.02),
                        inter,
                        d,
                        dense_q,
                        true,
                    )?,
                    down_proj: SharedLinearWeight::from_bf16_bytes(
                        dev,
                        &rng.bf16(d * inter, 0.02),
                        d,
                        inter,
                        dense_q,
                        true,
                    )?,
                })
            };

            layers.push(ThinkerLayerWeights {
                input_norm,
                attn,
                post_norm,
                ffn,
            });
        }

        Ok(Self {
            cfg,
            word_embeddings,
            layers,
            final_norm,
            lm_head,
        })
    }
}

pub(crate) struct DetRng(u64);

impl DetRng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub(crate) fn bf16(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let v = (self.next_u() * 2.0 - 1.0) * scale;
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    pub(crate) fn f32(&mut self, n: usize, scale: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            let v = (self.next_u() * 2.0 - 1.0) * scale;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    pub(crate) fn f32_vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push((self.next_u() * 2.0 - 1.0) * scale);
        }
        out
    }
}

pub(crate) fn ones_bf16(n: usize) -> Vec<u8> {
    let one = bf16::from_f32(1.0).to_le_bytes();
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        out.extend_from_slice(&one);
    }
    out
}

pub(crate) fn precision_policy(p: WeightPrecision) -> (LoadTimeQuantBits, bool, LoadTimeQuantBits) {
    match p {
        WeightPrecision::Bf16 => (LoadTimeQuantBits::None, false, LoadTimeQuantBits::None),
        WeightPrecision::MixedQ4Q8 => (LoadTimeQuantBits::Q8, true, LoadTimeQuantBits::Q8),
        WeightPrecision::FullQ4 => (LoadTimeQuantBits::Q4, true, LoadTimeQuantBits::Q4),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_expert_bank<B: Backend>(
    dev: &B,
    gate_bf16: &[u8],
    up_bf16: &[u8],
    down_bf16: &[u8],
    num_experts: usize,
    hidden: usize,
    inter: usize,
    use_q4: bool,
) -> Result<SwiGluExpertBank<B>> {
    if use_q4
        && let (Some(gs_h), Some(gs_i)) = (
            LoadTimeQuantBits::default_group_size(hidden),
            LoadTimeQuantBits::default_group_size(inter),
        )
        && gs_h == gs_i
    {
        let quant_bank = |raw: &[u8], out_d: usize, in_d: usize| -> Result<SwiGluMoeQ4Bank<B>> {
            let (wq, scales, biases) =
                quantize_bf16_mlx_affine(raw, num_experts * out_d, in_d, 4, gs_h)?;
            let mut sb = Vec::with_capacity(scales.len() * 2);
            for v in scales {
                sb.extend_from_slice(&v.to_le_bytes());
            }
            let mut bb = Vec::with_capacity(biases.len() * 2);
            for v in biases {
                bb.extend_from_slice(&v.to_le_bytes());
            }
            Ok(SwiGluMoeQ4Bank {
                w_q: dev.device_buffer_from_slice(&wq)?,
                scales: dev.device_buffer_from_slice(&sb)?,
                biases: dev.device_buffer_from_slice(&bb)?,
                group_size: gs_h,
            })
        };
        return Ok(SwiGluExpertBank::Q4 {
            w_gate: quant_bank(gate_bf16, inter, hidden)?,
            w_up: quant_bank(up_bf16, inter, hidden)?,
            w_down: quant_bank(down_bf16, hidden, inter)?,
        });
    }
    Ok(SwiGluExpertBank::Bf16 {
        w_gate: dev.device_buffer_from_slice(gate_bf16)?,
        w_up: dev.device_buffer_from_slice(up_bf16)?,
        w_down: dev.device_buffer_from_slice(down_bf16)?,
    })
}

fn load_mlp<B: Backend, S: TensorSource>(
    dev: &B,
    st: &S,
    prefix: &str,
    hidden: usize,
    inter: usize,
    qbits: LoadTimeQuantBits,
) -> Result<SwiGluMlpWeights<B>> {
    Ok(SwiGluMlpWeights {
        gate_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{prefix}.gate_proj.weight"))?,
            inter,
            hidden,
            qbits,
            true,
        )?,
        up_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{prefix}.up_proj.weight"))?,
            inter,
            hidden,
            qbits,
            true,
        )?,
        down_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{prefix}.down_proj.weight"))?,
            hidden,
            inter,
            qbits,
            true,
        )?,
    })
}

/// Unified tensor reader supporting both sharded `SafetensorsRepo` (mmap/pread) and in-memory
/// `SafeTensors<'_>` archives with shape validation.
pub(crate) trait TensorSource {
    fn contains_tensor(&self, name: &str) -> bool;
    fn read_raw_tensor(&self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)>;
}

impl TensorSource for SafetensorsRepo {
    fn contains_tensor(&self, name: &str) -> bool {
        self.contains(name)
    }

    fn read_raw_tensor(&self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let meta = self.meta(name).ok_or_else(|| Llada3Error::Safetensors {
            name: name.to_owned(),
            reason: "missing tensor".to_owned(),
        })?;
        let mut buf = vec![0u8; meta.len_bytes];
        self.read_into(name, &mut buf)?;
        Ok((
            meta.dtype.to_string().to_ascii_uppercase(),
            meta.shape.clone(),
            buf,
        ))
    }
}

impl TensorSource for SafeTensors<'_> {
    fn contains_tensor(&self, name: &str) -> bool {
        self.tensor(name).is_ok()
    }

    fn read_raw_tensor(&self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let view = self.tensor(name).map_err(|e| Llada3Error::Safetensors {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        let dtype = match view.dtype() {
            Dtype::BF16 => "BF16",
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            other => {
                return Err(Llada3Error::Safetensors {
                    name: name.to_owned(),
                    reason: format!("unsupported dtype {other:?}"),
                });
            }
        };
        Ok((
            dtype.to_owned(),
            view.shape().to_vec(),
            view.data().to_vec(),
        ))
    }
}

pub(crate) fn read_bf16<S: TensorSource>(st: &S, name: &str) -> Result<Vec<u8>> {
    let (dtype, _shape, data) = st.read_raw_tensor(name)?;
    convert_to_bf16_bytes(name, &dtype, &data)
}

pub(crate) fn read_bf16_shape<S: TensorSource>(
    st: &S,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u8>> {
    let (dtype, shape, data) = st.read_raw_tensor(name)?;
    if shape != expected_shape {
        return Err(Llada3Error::Safetensors {
            name: name.to_owned(),
            reason: format!("shape mismatch: expected {expected_shape:?}, got {shape:?}"),
        });
    }
    convert_to_bf16_bytes(name, &dtype, &data)
}

pub(crate) fn read_f32_bytes<S: TensorSource>(st: &S, name: &str) -> Result<Vec<u8>> {
    let (dtype, _shape, data) = st.read_raw_tensor(name)?;
    convert_to_f32_bytes(name, &dtype, &data)
}

pub(crate) fn read_f32_bytes_shape<S: TensorSource>(
    st: &S,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u8>> {
    let (dtype, shape, data) = st.read_raw_tensor(name)?;
    if shape != expected_shape {
        return Err(Llada3Error::Safetensors {
            name: name.to_owned(),
            reason: format!("shape mismatch: expected {expected_shape:?}, got {shape:?}"),
        });
    }
    convert_to_f32_bytes(name, &dtype, &data)
}

fn convert_to_bf16_bytes(name: &str, dtype: &str, data: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        "BF16" => Ok(data.to_vec()),
        "F32" => {
            let mut out = Vec::with_capacity(data.len() / 2);
            for &chunk in data.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        "F16" => {
            let mut out = Vec::with_capacity(data.len());
            for &chunk in data.as_chunks::<2>().0 {
                let v = half::f16::from_le_bytes(chunk).to_f32();
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(Llada3Error::Safetensors {
            name: name.to_owned(),
            reason: format!("unsupported dtype {other} for BF16 load"),
        }),
    }
}

fn convert_to_f32_bytes(name: &str, dtype: &str, data: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        "F32" => Ok(data.to_vec()),
        "BF16" => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &chunk in data.as_chunks::<2>().0 {
                let v = bf16::from_le_bytes(chunk).to_f32();
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        "F16" => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &chunk in data.as_chunks::<2>().0 {
                let v = half::f16::from_le_bytes(chunk).to_f32();
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(Llada3Error::Safetensors {
            name: name.to_owned(),
            reason: format!("unsupported dtype {other} for FP32 load"),
        }),
    }
}

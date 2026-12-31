//! GPU-resident weights for the 28-layer Qwen3 Talker Backbone, 19-layer Temporal Codebook MTP,
//! and 15-codebook FeedbackRouter (`clade:RFC-175`, `clade:DES-598`, `clade:PLAN-147`).
#![forbid(unsafe_code)]

use std::{fs, path::Path};

use safetensors::SafeTensors;
use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::{LoadTimeQuantBits, SharedLinearWeight};

use crate::{
    config::{Llada3TalkerRootConfig, TalkerBackboneConfig, TemporalMtpConfig, WeightPrecision},
    error::{Llada3Error, Result},
    weights::{DetRng, ones_bf16, precision_policy, read_bf16},
};

/// 2-layer SwiGLU/SiLU text resize MLP (`talker.text_projection`).
#[derive(Debug)]
pub struct TalkerResizeMlpWeights<B: Backend> {
    /// First projection `[text_hidden, text_hidden]`.
    pub fc1: SharedLinearWeight<B>,
    /// Optional bias `[text_hidden]` BF16.
    pub fc1_bias: Option<B::Buffer>,
    /// Second projection `[hidden, text_hidden]`.
    pub fc2: SharedLinearWeight<B>,
    /// Optional bias `[hidden]` BF16.
    pub fc2_bias: Option<B::Buffer>,
}

impl<B: Backend> TalkerResizeMlpWeights<B> {
    /// Total GPU memory bytes held by this projection MLP.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.fc1.memory_bytes()
            + self.fc2.memory_bytes()
            + self.fc1_bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.fc2_bias.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// Single 28-layer Qwen3 Talker Backbone decoder layer weights.
#[derive(Debug)]
pub struct TalkerBackboneLayerWeights<B: Backend> {
    /// Input RMSNorm `[hidden]` BF16.
    pub input_norm: B::Buffer,
    /// Fused `[q_proj; k_proj; v_proj]` stacked `[q_w + 2 * kv_w, hidden]`.
    pub qkv_proj: SharedLinearWeight<B>,
    /// Per-head query RMSNorm `[head_dim]` BF16.
    pub q_norm: B::Buffer,
    /// Per-head key RMSNorm `[head_dim]` BF16.
    pub k_norm: B::Buffer,
    /// Attention output projection `[hidden, q_w]`.
    pub o_proj: SharedLinearWeight<B>,
    /// Post-attention RMSNorm `[hidden]` BF16.
    pub post_norm: B::Buffer,
    /// SwiGLU gate projection `[inter, hidden]`.
    pub gate_proj: SharedLinearWeight<B>,
    /// SwiGLU up projection `[inter, hidden]`.
    pub up_proj: SharedLinearWeight<B>,
    /// SwiGLU down projection `[hidden, inter]`.
    pub down_proj: SharedLinearWeight<B>,
}

impl<B: Backend> TalkerBackboneLayerWeights<B> {
    /// Total GPU memory bytes held by this backbone layer.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.input_norm.len_bytes()
            + self.qkv_proj.memory_bytes()
            + self.q_norm.len_bytes()
            + self.k_norm.len_bytes()
            + self.o_proj.memory_bytes()
            + self.post_norm.len_bytes()
            + self.gate_proj.memory_bytes()
            + self.up_proj.memory_bytes()
            + self.down_proj.memory_bytes()
    }
}

/// Single Temporal Codebook MTP layer (used for both the 4 shared and 15 residual layers).
#[derive(Debug)]
pub struct MtpLayerWeights<B: Backend> {
    /// Codebook embedding `[mtp_vocab, dim]` BF16.
    pub embedding: B::Buffer,
    /// Embedding RMSNorm `[dim]` BF16.
    pub e_norm: B::Buffer,
    /// Hidden stream RMSNorm `[dim]` BF16.
    pub h_norm: B::Buffer,
    /// Merge linear `[dim, 2 * dim]`.
    pub merge: SharedLinearWeight<B>,
    /// Attention pre-RMSNorm `[dim]` BF16.
    pub attn_norm: B::Buffer,
    /// Fused `qkvg` projection `[q_w + 2*kv_w + (q_w if gate), dim]`.
    pub qkvg: SharedLinearWeight<B>,
    /// Per-head query RMSNorm `[head_dim]` BF16.
    pub q_norm: B::Buffer,
    /// Per-head key RMSNorm `[head_dim]` BF16.
    pub k_norm: B::Buffer,
    /// Attention output projection `[dim, q_w]`.
    pub out_proj: SharedLinearWeight<B>,
    /// FFN pre-RMSNorm `[dim]` BF16.
    pub ffn_norm: B::Buffer,
    /// SwiGLU gate projection `[inter, dim]`.
    pub gate: SharedLinearWeight<B>,
    /// SwiGLU up projection `[inter, dim]`.
    pub up: SharedLinearWeight<B>,
    /// SwiGLU down projection `[dim, inter]`.
    pub down: SharedLinearWeight<B>,
    /// Optional final RMSNorm `[dim]` BF16 (present on residual layers).
    pub final_norm: Option<B::Buffer>,
}

impl<B: Backend> MtpLayerWeights<B> {
    /// Total GPU memory bytes held by this MTP layer.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.embedding.len_bytes()
            + self.e_norm.len_bytes()
            + self.h_norm.len_bytes()
            + self.merge.memory_bytes()
            + self.attn_norm.len_bytes()
            + self.qkvg.memory_bytes()
            + self.q_norm.len_bytes()
            + self.k_norm.len_bytes()
            + self.out_proj.memory_bytes()
            + self.ffn_norm.len_bytes()
            + self.gate.memory_bytes()
            + self.up.memory_bytes()
            + self.down.memory_bytes()
            + self.final_norm.as_ref().map_or(0, DeviceBuffer::len_bytes)
    }
}

/// Complete GPU-resident weights for Talker Backbone + 19L Temporal MTP + FeedbackRouter.
#[derive(Debug)]
pub struct TalkerWeights<B: Backend> {
    /// Validated Talker root configuration.
    pub cfg: Llada3TalkerRootConfig,
    /// Codec embedding table `[codec_vocab, hidden]` BF16.
    pub codec_embedding: B::Buffer,
    /// Text embedding table `[text_vocab, text_hidden]` BF16.
    pub text_embedding: B::Buffer,
    /// Text projection MLP `talker.text_projection`.
    pub text_projection: TalkerResizeMlpWeights<B>,
    /// 28 Qwen3 GQA Backbone decoder layers.
    pub backbone_layers: Vec<TalkerBackboneLayerWeights<B>>,
    /// Final backbone RMSNorm `[hidden]` BF16.
    pub backbone_norm: B::Buffer,
    /// Codec0 output head `[codec_vocab, hidden]`.
    pub codec_head: SharedLinearWeight<B>,
    /// MTP backbone hidden projection `[dim, backbone_dim]`.
    pub mtp_hidden_proj: SharedLinearWeight<B>,
    /// MTP feedback detail projection `[dim, backbone_dim]`.
    pub mtp_detail_proj: SharedLinearWeight<B>,
    /// 4 shared temporal MTP layers.
    pub mtp_shared: Vec<MtpLayerWeights<B>>,
    /// 15 residual codebook MTP layers.
    pub mtp_residual: Vec<MtpLayerWeights<B>>,
    /// 15 residual codebook output heads `[mtp_vocab, dim]`.
    pub mtp_heads: Vec<SharedLinearWeight<B>>,
    /// 15 FeedbackRouter residual embedding tables `[mtp_vocab, hidden]` BF16.
    pub feedback_embeddings: Vec<B::Buffer>,
}

impl<B: Backend> TalkerWeights<B> {
    /// Total GPU memory footprint in bytes across Backbone, MTP, and FeedbackRouter.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.codec_embedding.len_bytes()
            + self.text_embedding.len_bytes()
            + self.text_projection.memory_bytes()
            + self.backbone_norm.len_bytes()
            + self.codec_head.memory_bytes()
            + self.mtp_hidden_proj.memory_bytes()
            + self.mtp_detail_proj.memory_bytes();
        for l in &self.backbone_layers {
            total += l.memory_bytes();
        }
        for l in &self.mtp_shared {
            total += l.memory_bytes();
        }
        for l in &self.mtp_residual {
            total += l.memory_bytes();
        }
        for h in &self.mtp_heads {
            total += h.memory_bytes();
        }
        for fb in &self.feedback_embeddings {
            total += fb.len_bytes();
        }
        total
    }

    /// Loads `talker/model.safetensors` from `talker_dir` under `precision`.
    ///
    /// # Errors
    ///
    /// Propagates I/O, safetensors, validation, or GPU allocation errors.
    #[allow(clippy::disallowed_methods)]
    pub fn load_from_dir(dev: &B, talker_dir: &Path, precision: WeightPrecision) -> Result<Self> {
        let cfg = Llada3TalkerRootConfig::load_from_dir(talker_dir)?;
        let st_path = talker_dir.join("model.safetensors");
        let bytes = fs::read(&st_path).map_err(|source| Llada3Error::Io {
            path: st_path,
            source,
        })?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| Llada3Error::Safetensors {
            name: "talker/model.safetensors".to_owned(),
            reason: e.to_string(),
        })?;
        Self::from_safetensors(dev, cfg, &st, precision)
    }

    /// Parses Talker, MTP, and FeedbackRouter weights from an already-mapped safetensors view.
    ///
    /// # Errors
    ///
    /// Propagates missing tensor, shape, or GPU upload errors.
    pub fn from_safetensors(
        dev: &B,
        cfg: Llada3TalkerRootConfig,
        st: &SafeTensors<'_>,
        precision: WeightPrecision,
    ) -> Result<Self> {
        cfg.validate()?;
        let (dense_q, _moe_q4, head_q) = precision_policy(precision);
        let tc = &cfg.talker_config;
        let mc = &cfg.mtp_config;

        let codec_embedding =
            dev.device_buffer_from_slice(&read_bf16(st, "talker.model.codec_embedding.weight")?)?;
        let text_embedding =
            dev.device_buffer_from_slice(&read_bf16(st, "talker.model.text_embedding.weight")?)?;
        let text_projection = TalkerResizeMlpWeights {
            fc1: SharedLinearWeight::from_bf16_bytes(
                dev,
                &read_bf16(st, "talker.text_projection.linear_fc1.weight")?,
                tc.text_hidden_size,
                tc.text_hidden_size,
                dense_q,
                true,
            )?,
            fc1_bias: read_bf16(st, "talker.text_projection.linear_fc1.bias")
                .ok()
                .map(|b| dev.device_buffer_from_slice(&b))
                .transpose()?,
            fc2: SharedLinearWeight::from_bf16_bytes(
                dev,
                &read_bf16(st, "talker.text_projection.linear_fc2.weight")?,
                tc.hidden_size,
                tc.text_hidden_size,
                dense_q,
                true,
            )?,
            fc2_bias: read_bf16(st, "talker.text_projection.linear_fc2.bias")
                .ok()
                .map(|b| dev.device_buffer_from_slice(&b))
                .transpose()?,
        };

        let q_w = tc.num_attention_heads * tc.head_dim;
        let kv_w = tc.num_key_value_heads * tc.head_dim;
        let mut backbone_layers = Vec::with_capacity(tc.num_hidden_layers);
        for idx in 0..tc.num_hidden_layers {
            let p = format!("talker.model.layers.{idx}");
            let mut qkv = read_bf16(st, &format!("{p}.self_attn.q_proj.weight"))?;
            qkv.extend_from_slice(&read_bf16(st, &format!("{p}.self_attn.k_proj.weight"))?);
            qkv.extend_from_slice(&read_bf16(st, &format!("{p}.self_attn.v_proj.weight"))?);
            backbone_layers.push(TalkerBackboneLayerWeights {
                input_norm: dev.device_buffer_from_slice(&read_bf16(
                    st,
                    &format!("{p}.input_layernorm.weight"),
                )?)?,
                qkv_proj: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &qkv,
                    q_w + 2 * kv_w,
                    tc.hidden_size,
                    dense_q,
                    true,
                )?,
                q_norm: dev.device_buffer_from_slice(&read_bf16(
                    st,
                    &format!("{p}.self_attn.q_norm.weight"),
                )?)?,
                k_norm: dev.device_buffer_from_slice(&read_bf16(
                    st,
                    &format!("{p}.self_attn.k_norm.weight"),
                )?)?,
                o_proj: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &read_bf16(st, &format!("{p}.self_attn.o_proj.weight"))?,
                    tc.hidden_size,
                    q_w,
                    dense_q,
                    true,
                )?,
                post_norm: dev.device_buffer_from_slice(&read_bf16(
                    st,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?)?,
                gate_proj: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &read_bf16(st, &format!("{p}.mlp.gate_proj.weight"))?,
                    tc.intermediate_size,
                    tc.hidden_size,
                    dense_q,
                    true,
                )?,
                up_proj: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &read_bf16(st, &format!("{p}.mlp.up_proj.weight"))?,
                    tc.intermediate_size,
                    tc.hidden_size,
                    dense_q,
                    true,
                )?,
                down_proj: SharedLinearWeight::from_bf16_bytes(
                    dev,
                    &read_bf16(st, &format!("{p}.mlp.down_proj.weight"))?,
                    tc.hidden_size,
                    tc.intermediate_size,
                    dense_q,
                    true,
                )?,
            });
        }

        let backbone_norm =
            dev.device_buffer_from_slice(&read_bf16(st, "talker.model.norm.weight")?)?;
        let codec_head = SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, "talker.codec_head.weight")?,
            tc.vocab_size,
            tc.hidden_size,
            head_q,
            false,
        )?;

        let mtp_hidden_proj = SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, "mtp.hidden_projection.weight")?,
            mc.dim,
            mc.backbone_dim,
            dense_q,
            true,
        )?;
        let mtp_detail_proj = SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, "mtp.detail_projection.weight")?,
            mc.dim,
            mc.backbone_dim,
            dense_q,
            true,
        )?;

        let mut mtp_shared = Vec::with_capacity(mc.shared_layers);
        for idx in 0..mc.shared_layers {
            mtp_shared.push(load_mtp_layer(
                dev,
                st,
                &format!("mtp.shared.{idx}"),
                mc,
                false,
                dense_q,
            )?);
        }

        let n_res = mc.num_codebooks - 1;
        let mut mtp_residual = Vec::with_capacity(n_res);
        let mut mtp_heads = Vec::with_capacity(n_res);
        let mut feedback_embeddings = Vec::with_capacity(n_res);
        for idx in 0..n_res {
            mtp_residual.push(load_mtp_layer(
                dev,
                st,
                &format!("mtp.residual.{idx}"),
                mc,
                true,
                dense_q,
            )?);
            mtp_heads.push(SharedLinearWeight::from_bf16_bytes(
                dev,
                &read_bf16(st, &format!("mtp.heads.{idx}.weight"))?,
                mc.vocab_size,
                mc.dim,
                head_q,
                false,
            )?);
            feedback_embeddings.push(dev.device_buffer_from_slice(&read_bf16(
                st,
                &format!("feedback.embeddings.{idx}.weight"),
            )?)?);
        }

        Ok(Self {
            cfg,
            codec_embedding,
            text_embedding,
            text_projection,
            backbone_layers,
            backbone_norm,
            codec_head,
            mtp_hidden_proj,
            mtp_detail_proj,
            mtp_shared,
            mtp_residual,
            mtp_heads,
            feedback_embeddings,
        })
    }

    /// Generates deterministic synthetic Talker + MTP + FeedbackRouter weights for testing and
    /// full-scale benchmarking.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU allocation errors.
    pub fn synthetic(
        dev: &B,
        cfg: Llada3TalkerRootConfig,
        precision: WeightPrecision,
        seed: u64,
    ) -> Result<Self> {
        cfg.validate()?;
        let (dense_q, _moe_q4, head_q) = precision_policy(precision);
        let mut rng = DetRng::new(seed.wrapping_add(0x7A1C_0001));
        let tc = &cfg.talker_config;
        let mc = &cfg.mtp_config;

        let codec_embedding =
            dev.device_buffer_from_slice(&rng.bf16(tc.vocab_size * tc.hidden_size, 0.04))?;
        let text_embedding = dev
            .device_buffer_from_slice(&rng.bf16(tc.text_vocab_size * tc.text_hidden_size, 0.04))?;
        let text_projection = TalkerResizeMlpWeights {
            fc1: SharedLinearWeight::from_bf16_bytes(
                dev,
                &rng.bf16(tc.text_hidden_size * tc.text_hidden_size, 0.02),
                tc.text_hidden_size,
                tc.text_hidden_size,
                dense_q,
                true,
            )?,
            fc1_bias: Some(dev.device_buffer_from_slice(&rng.bf16(tc.text_hidden_size, 0.01))?),
            fc2: SharedLinearWeight::from_bf16_bytes(
                dev,
                &rng.bf16(tc.hidden_size * tc.text_hidden_size, 0.02),
                tc.hidden_size,
                tc.text_hidden_size,
                dense_q,
                true,
            )?,
            fc2_bias: Some(dev.device_buffer_from_slice(&rng.bf16(tc.hidden_size, 0.01))?),
        };

        let mut backbone_layers = Vec::with_capacity(tc.num_hidden_layers);
        for _ in 0..tc.num_hidden_layers {
            backbone_layers.push(synth_backbone_layer(dev, tc, dense_q, &mut rng)?);
        }

        let backbone_norm = dev.device_buffer_from_slice(&ones_bf16(tc.hidden_size))?;
        let codec_head = SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(tc.vocab_size * tc.hidden_size, 0.02),
            tc.vocab_size,
            tc.hidden_size,
            head_q,
            false,
        )?;

        let mtp_hidden_proj = SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(mc.dim * mc.backbone_dim, 0.02),
            mc.dim,
            mc.backbone_dim,
            dense_q,
            true,
        )?;
        let mtp_detail_proj = SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(mc.dim * mc.backbone_dim, 0.02),
            mc.dim,
            mc.backbone_dim,
            dense_q,
            true,
        )?;

        let mut mtp_shared = Vec::with_capacity(mc.shared_layers);
        for _ in 0..mc.shared_layers {
            mtp_shared.push(synth_mtp_layer(dev, mc, false, dense_q, &mut rng)?);
        }

        let n_res = mc.num_codebooks - 1;
        let mut mtp_residual = Vec::with_capacity(n_res);
        let mut mtp_heads = Vec::with_capacity(n_res);
        let mut feedback_embeddings = Vec::with_capacity(n_res);
        for _ in 0..n_res {
            mtp_residual.push(synth_mtp_layer(dev, mc, true, dense_q, &mut rng)?);
            mtp_heads.push(SharedLinearWeight::from_bf16_bytes(
                dev,
                &rng.bf16(mc.vocab_size * mc.dim, 0.02),
                mc.vocab_size,
                mc.dim,
                head_q,
                false,
            )?);
            feedback_embeddings.push(
                dev.device_buffer_from_slice(&rng.bf16(mc.vocab_size * tc.hidden_size, 0.04))?,
            );
        }

        Ok(Self {
            cfg,
            codec_embedding,
            text_embedding,
            text_projection,
            backbone_layers,
            backbone_norm,
            codec_head,
            mtp_hidden_proj,
            mtp_detail_proj,
            mtp_shared,
            mtp_residual,
            mtp_heads,
            feedback_embeddings,
        })
    }
}

fn load_mtp_layer<B: Backend>(
    dev: &B,
    st: &SafeTensors<'_>,
    p: &str,
    mc: &TemporalMtpConfig,
    has_final_norm: bool,
    qbits: LoadTimeQuantBits,
) -> Result<MtpLayerWeights<B>> {
    let q_w = mc.num_heads * mc.head_dim;
    let kv_w = mc.num_kv_heads * mc.head_dim;
    let qkvg_out = q_w + 2 * kv_w + if mc.attention_gate { q_w } else { 0 };
    Ok(MtpLayerWeights {
        embedding: dev
            .device_buffer_from_slice(&read_bf16(st, &format!("{p}.embedding.weight"))?)?,
        e_norm: dev.device_buffer_from_slice(&read_bf16(st, &format!("{p}.e_norm.weight"))?)?,
        h_norm: dev.device_buffer_from_slice(&read_bf16(st, &format!("{p}.h_norm.weight"))?)?,
        merge: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{p}.merge.weight"))?,
            mc.dim,
            2 * mc.dim,
            qbits,
            true,
        )?,
        attn_norm: dev
            .device_buffer_from_slice(&read_bf16(st, &format!("{p}.attn_norm.weight"))?)?,
        qkvg: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{p}.attn.qkvg.weight"))?,
            qkvg_out,
            mc.dim,
            qbits,
            true,
        )?,
        q_norm: dev
            .device_buffer_from_slice(&read_bf16(st, &format!("{p}.attn.q_norm.weight"))?)?,
        k_norm: dev
            .device_buffer_from_slice(&read_bf16(st, &format!("{p}.attn.k_norm.weight"))?)?,
        out_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{p}.attn.out.weight"))?,
            mc.dim,
            q_w,
            qbits,
            true,
        )?,
        ffn_norm: dev.device_buffer_from_slice(&read_bf16(st, &format!("{p}.ffn_norm.weight"))?)?,
        gate: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{p}.gate.weight"))?,
            mc.intermediate_size,
            mc.dim,
            qbits,
            true,
        )?,
        up: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{p}.up.weight"))?,
            mc.intermediate_size,
            mc.dim,
            qbits,
            true,
        )?,
        down: SharedLinearWeight::from_bf16_bytes(
            dev,
            &read_bf16(st, &format!("{p}.down.weight"))?,
            mc.dim,
            mc.intermediate_size,
            qbits,
            true,
        )?,
        final_norm: if has_final_norm {
            Some(dev.device_buffer_from_slice(&read_bf16(st, &format!("{p}.final_norm.weight"))?)?)
        } else {
            None
        },
    })
}

fn synth_backbone_layer<B: Backend>(
    dev: &B,
    tc: &TalkerBackboneConfig,
    qbits: LoadTimeQuantBits,
    rng: &mut DetRng,
) -> Result<TalkerBackboneLayerWeights<B>> {
    let q_w = tc.num_attention_heads * tc.head_dim;
    let kv_w = tc.num_key_value_heads * tc.head_dim;
    Ok(TalkerBackboneLayerWeights {
        input_norm: dev.device_buffer_from_slice(&ones_bf16(tc.hidden_size))?,
        qkv_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16((q_w + 2 * kv_w) * tc.hidden_size, 0.02),
            q_w + 2 * kv_w,
            tc.hidden_size,
            qbits,
            true,
        )?,
        q_norm: dev.device_buffer_from_slice(&ones_bf16(tc.head_dim))?,
        k_norm: dev.device_buffer_from_slice(&ones_bf16(tc.head_dim))?,
        o_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(tc.hidden_size * q_w, 0.02),
            tc.hidden_size,
            q_w,
            qbits,
            true,
        )?,
        post_norm: dev.device_buffer_from_slice(&ones_bf16(tc.hidden_size))?,
        gate_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(tc.intermediate_size * tc.hidden_size, 0.02),
            tc.intermediate_size,
            tc.hidden_size,
            qbits,
            true,
        )?,
        up_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(tc.intermediate_size * tc.hidden_size, 0.02),
            tc.intermediate_size,
            tc.hidden_size,
            qbits,
            true,
        )?,
        down_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(tc.hidden_size * tc.intermediate_size, 0.02),
            tc.hidden_size,
            tc.intermediate_size,
            qbits,
            true,
        )?,
    })
}

fn synth_mtp_layer<B: Backend>(
    dev: &B,
    mc: &TemporalMtpConfig,
    has_final_norm: bool,
    qbits: LoadTimeQuantBits,
    rng: &mut DetRng,
) -> Result<MtpLayerWeights<B>> {
    let q_w = mc.num_heads * mc.head_dim;
    let kv_w = mc.num_kv_heads * mc.head_dim;
    let qkvg_out = q_w + 2 * kv_w + if mc.attention_gate { q_w } else { 0 };
    Ok(MtpLayerWeights {
        embedding: dev.device_buffer_from_slice(&rng.bf16(mc.vocab_size * mc.dim, 0.04))?,
        e_norm: dev.device_buffer_from_slice(&ones_bf16(mc.dim))?,
        h_norm: dev.device_buffer_from_slice(&ones_bf16(mc.dim))?,
        merge: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(mc.dim * 2 * mc.dim, 0.02),
            mc.dim,
            2 * mc.dim,
            qbits,
            true,
        )?,
        attn_norm: dev.device_buffer_from_slice(&ones_bf16(mc.dim))?,
        qkvg: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(qkvg_out * mc.dim, 0.02),
            qkvg_out,
            mc.dim,
            qbits,
            true,
        )?,
        q_norm: dev.device_buffer_from_slice(&ones_bf16(mc.head_dim))?,
        k_norm: dev.device_buffer_from_slice(&ones_bf16(mc.head_dim))?,
        out_proj: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(mc.dim * q_w, 0.02),
            mc.dim,
            q_w,
            qbits,
            true,
        )?,
        ffn_norm: dev.device_buffer_from_slice(&ones_bf16(mc.dim))?,
        gate: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(mc.intermediate_size * mc.dim, 0.02),
            mc.intermediate_size,
            mc.dim,
            qbits,
            true,
        )?,
        up: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(mc.intermediate_size * mc.dim, 0.02),
            mc.intermediate_size,
            mc.dim,
            qbits,
            true,
        )?,
        down: SharedLinearWeight::from_bf16_bytes(
            dev,
            &rng.bf16(mc.dim * mc.intermediate_size, 0.02),
            mc.dim,
            mc.intermediate_size,
            qbits,
            true,
        )?,
        final_norm: if has_final_norm {
            Some(dev.device_buffer_from_slice(&ones_bf16(mc.dim))?)
        } else {
            None
        },
    })
}

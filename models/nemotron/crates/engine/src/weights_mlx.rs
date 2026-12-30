//! MLX-Affine Q4/Q8 weight backend (`mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`)
//! with 3D pre-stacked `switch_mlp.{fc1,fc2}` experts (`clade:RFC-160`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, SafetensorsRepo};
use tensa_ops::{
    Relu2MoeParams,
    moe_relu2::MoeDownSharedAddParams,
    quant_ops::{MarlinAffineWeight, should_repack_affine_marlin},
};

use crate::{
    config::{LayerSlot, MoeSlotIdx, NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    ops::NemotronOps,
    weights::{
        NemotronLinearTag, NemotronSideWeights, NemotronWeightBackend, NemotronWeightFormat,
        side_weights_bytes,
    },
    weights_io::{load_bf16_buf, load_mlx_marlin_weight, load_mlx_quant_weight},
};

#[derive(Debug)]
enum QuantOrBf16<B: Backend> {
    Quant(tensa_core::QuantWeight<B>),
    Marlin(MarlinAffineWeight<B>),
    Bf16 {
        buf: B::Buffer,
        out_dim: usize,
        in_dim: usize,
    },
}

impl<B: Backend> QuantOrBf16<B> {
    #[allow(clippy::too_many_arguments)]
    fn load_mlx_or_bf16(
        dev: &B,
        repo: &SafetensorsRepo,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bits: u32,
        group_size: u32,
        allow_marlin: bool,
    ) -> Result<Self> {
        if repo.contains(&format!("{prefix}.scales")) {
            if allow_marlin && matches!(bits, 4 | 8) && should_repack_affine_marlin(dev) {
                Ok(Self::Marlin(load_mlx_marlin_weight(
                    dev, repo, prefix, out_dim, in_dim, bits, group_size,
                )?))
            } else {
                Ok(Self::Quant(load_mlx_quant_weight(
                    dev, repo, prefix, out_dim, in_dim, bits, group_size,
                )?))
            }
        } else {
            Ok(Self::Bf16 {
                buf: load_bf16_buf(dev, repo, &format!("{prefix}.weight"), out_dim * in_dim)?,
                out_dim,
                in_dim,
            })
        }
    }

    fn linear_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        match self {
            Self::Quant(q) => {
                let m_u = u32::try_from(m)
                    .map_err(|_| NemotronError::InvalidArgument(format!("m overflow: {m}")))?;
                ops.quant
                    .linear_affine_quantized(enc, x_bf16, q.as_view(), out_bf16, m_u)?;
                Ok(())
            }
            Self::Marlin(mw) => {
                let m_u = u32::try_from(m)
                    .map_err(|_| NemotronError::InvalidArgument(format!("m overflow: {m}")))?;
                ops.quant
                    .linear_marlin_affine(enc, x_bf16, mw.as_view(), out_bf16, m_u)?;
                Ok(())
            }
            Self::Bf16 {
                buf,
                out_dim,
                in_dim,
            } => {
                ops.linear_bf16(enc, x_bf16, buf.view(), out_bf16, m, *in_dim, *out_dim)?;
                Ok(())
            }
        }
    }

    fn lm_head_argmax_u32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        partial_vals_f32: B::View<'_>,
        partial_idxs_u32: B::View<'_>,
        out_idx_u32: B::View<'_>,
    ) -> Result<bool> {
        match self {
            Self::Quant(q) => {
                ops.quant.lm_head_argmax_quantized(
                    enc,
                    x_bf16,
                    q.as_view(),
                    partial_vals_f32,
                    partial_idxs_u32,
                    out_idx_u32,
                )?;
                Ok(true)
            }
            Self::Marlin(_) => Ok(false),
            Self::Bf16 {
                buf,
                out_dim,
                in_dim,
            } => {
                ops.quant.lm_head_argmax_bf16(
                    enc,
                    x_bf16,
                    buf.view(),
                    partial_vals_f32,
                    partial_idxs_u32,
                    out_idx_u32,
                    *out_dim as u32,
                    *in_dim as u32,
                )?;
                Ok(true)
            }
        }
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::Quant(q) => q.memory_bytes() as u64,
            Self::Marlin(mw) => mw.memory_bytes() as u64,
            Self::Bf16 { buf, .. } => buf.len_bytes() as u64,
        }
    }
}

#[derive(Debug)]
struct MlxStackedExperts<B: Backend> {
    w1_q: B::Buffer,
    s1: B::Buffer,
    z1: B::Buffer,
    w2_q: B::Buffer,
    s2: B::Buffer,
    z2: B::Buffer,
    shared_up: Option<QuantOrBf16<B>>,
    shared_down: Option<QuantOrBf16<B>>,
}

/// MLX-Affine Q4/Q8 weight backend (`mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`).
#[derive(Debug)]
pub struct MlxAffineWeights<B: Backend> {
    cfg: NemotronConfig,
    bits: u32,
    group_size: u32,
    embeddings: QuantOrBf16<B>,
    lm_head: Option<QuantOrBf16<B>>,
    mamba_in: Vec<QuantOrBf16<B>>,
    mamba_out: Vec<QuantOrBf16<B>>,
    attn_q: Vec<QuantOrBf16<B>>,
    attn_k: Vec<QuantOrBf16<B>>,
    attn_v: Vec<QuantOrBf16<B>>,
    attn_o: Vec<QuantOrBf16<B>>,
    moe: Vec<MlxStackedExperts<B>>,
    mlp_up: Vec<QuantOrBf16<B>>,
    mlp_down: Vec<QuantOrBf16<B>>,
    side: NemotronSideWeights<B>,
    bytes: u64,
}

impl<B: Backend> MlxAffineWeights<B> {
    pub(crate) fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        cfg: &NemotronConfig,
        schedule: &NemotronSchedule,
        side: NemotronSideWeights<B>,
        bits: u32,
        group_size: u32,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let embeddings = QuantOrBf16::load_mlx_or_bf16(
            dev,
            repo,
            "backbone.embeddings",
            cfg.vocab_size,
            d,
            bits,
            group_size,
            false,
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(QuantOrBf16::load_mlx_or_bf16(
                dev,
                repo,
                "lm_head",
                cfg.vocab_size,
                d,
                bits,
                group_size,
                false,
            )?)
        };

        let mut mamba_in = Vec::with_capacity(schedule.num_mamba);
        let mut mamba_out = Vec::with_capacity(schedule.num_mamba);
        let mut attn_q = Vec::with_capacity(schedule.num_attention);
        let mut attn_k = Vec::with_capacity(schedule.num_attention);
        let mut attn_v = Vec::with_capacity(schedule.num_attention);
        let mut attn_o = Vec::with_capacity(schedule.num_attention);
        let mut moe = Vec::with_capacity(schedule.num_moe);
        let mut mlp_up = Vec::with_capacity(schedule.num_mlp);
        let mut mlp_down = Vec::with_capacity(schedule.num_mlp);

        let e = cfg.n_routed_experts;
        let inter = cfg.moe_intermediate_size;

        for slot in &schedule.slots {
            match *slot {
                LayerSlot::Mamba { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    mamba_in.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.in_proj"),
                        cfg.mamba_in_proj_dim(),
                        d,
                        bits,
                        group_size,
                        true,
                    )?);
                    mamba_out.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.out_proj"),
                        d,
                        cfg.mamba_d_inner(),
                        bits,
                        group_size,
                        true,
                    )?);
                }
                LayerSlot::Attention { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    let q_dim = cfg.num_attention_heads * cfg.head_dim;
                    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                    attn_q.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.q_proj"),
                        q_dim,
                        d,
                        bits,
                        group_size,
                        true,
                    )?);
                    attn_k.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.k_proj"),
                        kv_dim,
                        d,
                        bits,
                        group_size,
                        true,
                    )?);
                    attn_v.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.v_proj"),
                        kv_dim,
                        d,
                        bits,
                        group_size,
                        true,
                    )?);
                    attn_o.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.o_proj"),
                        d,
                        q_dim,
                        bits,
                        group_size,
                        true,
                    )?);
                }
                LayerSlot::Moe { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    let fc1 = load_mlx_quant_weight(
                        dev,
                        repo,
                        &format!("{pfx}.switch_mlp.fc1"),
                        e * inter,
                        d,
                        bits,
                        group_size,
                    )?;
                    let fc2 = load_mlx_quant_weight(
                        dev,
                        repo,
                        &format!("{pfx}.switch_mlp.fc2"),
                        e * d,
                        inter,
                        bits,
                        group_size,
                    )?;
                    let (shared_up, shared_down) = if cfg.n_shared_experts == 1 {
                        let i_sh = cfg.moe_shared_expert_intermediate_size;
                        (
                            Some(QuantOrBf16::load_mlx_or_bf16(
                                dev,
                                repo,
                                &format!("{pfx}.shared_experts.up_proj"),
                                i_sh,
                                d,
                                bits,
                                group_size,
                                true,
                            )?),
                            Some(QuantOrBf16::load_mlx_or_bf16(
                                dev,
                                repo,
                                &format!("{pfx}.shared_experts.down_proj"),
                                d,
                                i_sh,
                                bits,
                                group_size,
                                true,
                            )?),
                        )
                    } else {
                        (None, None)
                    };
                    moe.push(MlxStackedExperts {
                        w1_q: fc1.w_q,
                        s1: fc1.scales,
                        z1: fc1.biases,
                        w2_q: fc2.w_q,
                        s2: fc2.scales,
                        z2: fc2.biases,
                        shared_up,
                        shared_down,
                    });
                }
                LayerSlot::Mlp { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    mlp_up.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.up_proj"),
                        cfg.intermediate_size,
                        d,
                        bits,
                        group_size,
                        true,
                    )?);
                    mlp_down.push(QuantOrBf16::load_mlx_or_bf16(
                        dev,
                        repo,
                        &format!("{pfx}.down_proj"),
                        d,
                        cfg.intermediate_size,
                        bits,
                        group_size,
                        true,
                    )?);
                }
            }
        }

        let mut bytes = side_weights_bytes(&side)
            + embeddings.memory_bytes()
            + lm_head.as_ref().map_or(0, QuantOrBf16::memory_bytes);
        for v in [
            &mamba_in, &mamba_out, &attn_q, &attn_k, &attn_v, &attn_o, &mlp_up, &mlp_down,
        ] {
            for item in v {
                bytes += item.memory_bytes();
            }
        }
        for m in &moe {
            bytes += (m.w1_q.len_bytes()
                + m.s1.len_bytes()
                + m.z1.len_bytes()
                + m.w2_q.len_bytes()
                + m.s2.len_bytes()
                + m.z2.len_bytes()) as u64
                + m.shared_up.as_ref().map_or(0, QuantOrBf16::memory_bytes)
                + m.shared_down.as_ref().map_or(0, QuantOrBf16::memory_bytes);
        }

        Ok(Self {
            cfg: cfg.clone(),
            bits,
            group_size,
            embeddings,
            lm_head,
            mamba_in,
            mamba_out,
            attn_q,
            attn_k,
            attn_v,
            attn_o,
            moe,
            mlp_up,
            mlp_down,
            side,
            bytes,
        })
    }
}

impl<B: Backend> NemotronWeightBackend<B> for MlxAffineWeights<B> {
    fn format(&self) -> NemotronWeightFormat {
        NemotronWeightFormat::MlxAffine {
            bits: self.bits,
            group_size: self.group_size,
        }
    }

    fn embed_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        token_ids: B::View<'_>,
        out_bf16: B::View<'_>,
        seq_len: usize,
    ) -> Result<()> {
        match &self.embeddings {
            QuantOrBf16::Quant(q) => {
                let s_u = u32::try_from(seq_len).map_err(|_| {
                    NemotronError::InvalidArgument(format!("seq_len overflow: {seq_len}"))
                })?;
                ops.quant.embed_lookup_affine_quantized(
                    enc,
                    token_ids,
                    q.as_view(),
                    out_bf16,
                    s_u,
                    1.0,
                )?;
                Ok(())
            }
            QuantOrBf16::Bf16 { buf, .. } => {
                ops.embed_bf16(
                    enc,
                    token_ids,
                    buf.view(),
                    out_bf16,
                    seq_len,
                    self.cfg.hidden_size,
                    self.cfg.vocab_size,
                )?;
                Ok(())
            }
            QuantOrBf16::Marlin(_) => Err(NemotronError::InvalidArgument(
                "embedding table cannot use Marlin-repacked weights".to_owned(),
            )),
        }
    }

    fn linear_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        tag: NemotronLinearTag,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        let w = match tag {
            NemotronLinearTag::MambaIn(s) => self.mamba_in.get(s.0),
            NemotronLinearTag::MambaOut(s) => self.mamba_out.get(s.0),
            NemotronLinearTag::AttnQ(s) => self.attn_q.get(s.0),
            NemotronLinearTag::AttnK(s) => self.attn_k.get(s.0),
            NemotronLinearTag::AttnV(s) => self.attn_v.get(s.0),
            NemotronLinearTag::AttnO(s) => self.attn_o.get(s.0),
            NemotronLinearTag::MoeSharedUp(s) => {
                self.moe.get(s.0).and_then(|e| e.shared_up.as_ref())
            }
            NemotronLinearTag::MoeSharedDown(s) => {
                self.moe.get(s.0).and_then(|e| e.shared_down.as_ref())
            }
            NemotronLinearTag::MlpUp(s) => self.mlp_up.get(s.0),
            NemotronLinearTag::MlpDown(s) => self.mlp_down.get(s.0),
        }
        .ok_or_else(|| {
            NemotronError::InvalidArgument(format!("missing linear weight for {tag:?}"))
        })?;
        w.linear_bf16(enc, ops, x_bf16, out_bf16, m)
    }

    fn moe_routed_f32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        num_tokens: usize,
    ) -> Result<()> {
        let m = self
            .moe
            .get(slot.0)
            .ok_or_else(|| NemotronError::InvalidArgument(format!("invalid MoE slot {slot:?}")))?;
        let p = Relu2MoeParams {
            num_tokens: num_tokens as u32,
            top_k: self.cfg.num_experts_per_tok as u32,
            hidden_dim: self.cfg.hidden_size as u32,
            inter_dim: self.cfg.moe_intermediate_size as u32,
            num_experts: self.cfg.n_routed_experts as u32,
            group_size: self.group_size,
            outer_denom: 1.0,
            pad0: 0,
        };
        ops.relu2_moe.mlx_moe_relu2_forward_f32(
            enc,
            self.bits,
            x_bf16,
            m.w1_q.view(),
            m.s1.view(),
            m.z1.view(),
            m.w2_q.view(),
            m.s2.view(),
            m.z2.view(),
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            p,
        )?;
        Ok(())
    }

    fn supports_split_moe_small(&self) -> bool {
        true
    }

    fn moe_routed_up_small_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        num_tokens: usize,
    ) -> Result<()> {
        let m = self
            .moe
            .get(slot.0)
            .ok_or_else(|| NemotronError::InvalidArgument(format!("invalid MoE slot {slot:?}")))?;
        let p = Relu2MoeParams {
            num_tokens: num_tokens as u32,
            top_k: self.cfg.num_experts_per_tok as u32,
            hidden_dim: self.cfg.hidden_size as u32,
            inter_dim: self.cfg.moe_intermediate_size as u32,
            num_experts: self.cfg.n_routed_experts as u32,
            group_size: self.group_size,
            outer_denom: 1.0,
            pad0: 0,
        };
        ops.relu2_moe.mlx_moe_up_relu2_bf16(
            enc,
            self.bits,
            x_bf16,
            m.w1_q.view(),
            m.s1.view(),
            m.z1.view(),
            topk_idx_u32,
            inter_bf16,
            p,
        )?;
        Ok(())
    }

    fn moe_routed_down_small_f32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        inter_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        num_tokens: usize,
    ) -> Result<()> {
        let m = self
            .moe
            .get(slot.0)
            .ok_or_else(|| NemotronError::InvalidArgument(format!("invalid MoE slot {slot:?}")))?;
        let p = Relu2MoeParams {
            num_tokens: num_tokens as u32,
            top_k: self.cfg.num_experts_per_tok as u32,
            hidden_dim: self.cfg.hidden_size as u32,
            inter_dim: self.cfg.moe_intermediate_size as u32,
            num_experts: self.cfg.n_routed_experts as u32,
            group_size: self.group_size,
            outer_denom: 1.0,
            pad0: 0,
        };
        ops.relu2_moe.mlx_moe_down_combine_f32(
            enc,
            self.bits,
            inter_bf16,
            m.w2_q.view(),
            m.s2.view(),
            m.z2.view(),
            topk_idx_u32,
            topk_w_f32,
            out_f32,
            p,
        )?;
        Ok(())
    }

    fn try_moe_down_shared_add_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        inter_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        shared_inter_bf16: B::View<'_>,
        hidden_bf16: B::View<'_>,
        num_tokens: usize,
    ) -> Result<bool> {
        if self.bits != 4 {
            return Ok(false);
        }
        let Some(m) = self.moe.get(slot.0) else {
            return Ok(false);
        };
        let Some(QuantOrBf16::Quant(sh_q)) = m.shared_down.as_ref() else {
            return Ok(false);
        };
        if sh_q.bits != 4 {
            return Ok(false);
        }
        let p = MoeDownSharedAddParams {
            num_tokens: num_tokens as u32,
            top_k: self.cfg.num_experts_per_tok as u32,
            hidden_dim: self.cfg.hidden_size as u32,
            inter_dim: self.cfg.moe_intermediate_size as u32,
            num_experts: self.cfg.n_routed_experts as u32,
            group_size: self.group_size,
            shared_inter_dim: self.cfg.moe_shared_expert_intermediate_size as u32,
            shared_group_size: sh_q.group_size,
        };
        Ok(ops.relu2_moe.try_mlx_moe_down_shared_add_4b_bf16(
            enc,
            inter_bf16,
            m.w2_q.view(),
            m.s2.view(),
            m.z2.view(),
            topk_idx_u32,
            topk_w_f32,
            shared_inter_bf16,
            sh_q.w_q.view(),
            sh_q.scales.view(),
            sh_q.biases.view(),
            hidden_bf16,
            p,
        )?)
    }

    fn lm_head_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        logits_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        let head = self.lm_head.as_ref().unwrap_or(&self.embeddings);
        head.linear_bf16(enc, ops, x_bf16, logits_bf16, m)
    }

    fn lm_head_argmax_u32(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        partial_vals_f32: B::View<'_>,
        partial_idxs_u32: B::View<'_>,
        out_idx_u32: B::View<'_>,
    ) -> Result<bool> {
        let head = self.lm_head.as_ref().unwrap_or(&self.embeddings);
        head.lm_head_argmax_u32(
            enc,
            ops,
            x_bf16,
            partial_vals_f32,
            partial_idxs_u32,
            out_idx_u32,
        )
    }

    fn side_weights(&self) -> &NemotronSideWeights<B> {
        &self.side
    }

    fn resident_bytes(&self) -> u64 {
        self.bytes
    }
}

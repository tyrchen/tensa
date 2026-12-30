//! Official uncompressed BF16 weight backend (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) for
//! `tensa-nemotron` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, QuantWeight, SafetensorsRepo};
use tensa_ops::{Relu2MoeParams, moe_relu2::MoeDownSharedAddParams};

use crate::{
    config::{LayerSlot, LoadTimeQuantBits, MoeSlotIdx, NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    ops::NemotronOps,
    weights::{
        NemotronLinearTag, NemotronSideWeights, NemotronWeightBackend, NemotronWeightFormat,
        side_weights_bytes,
    },
    weights_io::{load_bf16_buf, read_raw_bytes, to_bf16_bytes, try_load_bf16_as_quant},
};

#[derive(Debug)]
enum Bf16OrQuant<B: Backend> {
    Bf16(B::Buffer),
    Quant(QuantWeight<B>),
}

impl<B: Backend> Bf16OrQuant<B> {
    fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        name: &str,
        out_dim: usize,
        in_dim: usize,
        quant_bits: LoadTimeQuantBits,
    ) -> Result<Self> {
        if let Some(qw) = try_load_bf16_as_quant(dev, repo, name, out_dim, in_dim, quant_bits)? {
            Ok(Self::Quant(qw))
        } else {
            Ok(Self::Bf16(load_bf16_buf(
                dev,
                repo,
                name,
                out_dim * in_dim,
            )?))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        match self {
            Self::Bf16(buf) => {
                ops.linear_bf16(enc, x_bf16, buf.view(), out_bf16, m, in_dim, out_dim)?;
                Ok(())
            }
            Self::Quant(q) => {
                let m_u = u32::try_from(m)
                    .map_err(|_| NemotronError::InvalidArgument(format!("m overflow: {m}")))?;
                ops.quant
                    .linear_affine_quantized(enc, x_bf16, q.as_view(), out_bf16, m_u)?;
                Ok(())
            }
        }
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::Bf16(b) => b.len_bytes() as u64,
            Self::Quant(q) => q.memory_bytes() as u64,
        }
    }
}

#[derive(Debug)]
struct Bf16StackedExperts<B: Backend> {
    w1: B::Buffer,
    w2: B::Buffer,
    shared_up: Option<B::Buffer>,
    shared_down: Option<B::Buffer>,
}

/// Official uncompressed BF16 weight backend (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B` and
/// synthetic parity checkpoints).
#[derive(Debug)]
pub struct Bf16Weights<B: Backend> {
    cfg: NemotronConfig,
    embeddings: B::Buffer,
    lm_head: Option<Bf16OrQuant<B>>,
    mamba_in: Vec<B::Buffer>,
    mamba_out: Vec<B::Buffer>,
    attn_q: Vec<Bf16OrQuant<B>>,
    attn_k: Vec<Bf16OrQuant<B>>,
    attn_v: Vec<Bf16OrQuant<B>>,
    attn_o: Vec<Bf16OrQuant<B>>,
    moe: Vec<Bf16StackedExperts<B>>,
    mlp_up: Vec<B::Buffer>,
    mlp_down: Vec<B::Buffer>,
    side: NemotronSideWeights<B>,
    bytes: u64,
}

impl<B: Backend> Bf16Weights<B> {
    pub(crate) fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        cfg: &NemotronConfig,
        schedule: &NemotronSchedule,
        side: NemotronSideWeights<B>,
    ) -> Result<Self> {
        let d = cfg.hidden_size;
        let embeddings =
            load_bf16_buf(dev, repo, "backbone.embeddings.weight", cfg.vocab_size * d)?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(Bf16OrQuant::load(
                dev,
                repo,
                "lm_head.weight",
                cfg.vocab_size,
                d,
                cfg.lm_head_quant,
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

        let e_cnt = cfg.n_routed_experts;
        let inter = cfg.moe_intermediate_size;

        for slot in &schedule.slots {
            match *slot {
                LayerSlot::Mamba { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    mamba_in.push(load_bf16_buf(
                        dev,
                        repo,
                        &format!("{pfx}.in_proj.weight"),
                        cfg.mamba_in_proj_dim() * d,
                    )?);
                    mamba_out.push(load_bf16_buf(
                        dev,
                        repo,
                        &format!("{pfx}.out_proj.weight"),
                        d * cfg.mamba_d_inner(),
                    )?);
                }
                LayerSlot::Attention { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    let q_dim = cfg.num_attention_heads * cfg.head_dim;
                    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                    attn_q.push(Bf16OrQuant::load(
                        dev,
                        repo,
                        &format!("{pfx}.q_proj.weight"),
                        q_dim,
                        d,
                        cfg.attn_proj_quant,
                    )?);
                    attn_k.push(Bf16OrQuant::load(
                        dev,
                        repo,
                        &format!("{pfx}.k_proj.weight"),
                        kv_dim,
                        d,
                        cfg.attn_proj_quant,
                    )?);
                    attn_v.push(Bf16OrQuant::load(
                        dev,
                        repo,
                        &format!("{pfx}.v_proj.weight"),
                        kv_dim,
                        d,
                        cfg.attn_proj_quant,
                    )?);
                    attn_o.push(Bf16OrQuant::load(
                        dev,
                        repo,
                        &format!("{pfx}.o_proj.weight"),
                        d,
                        q_dim,
                        cfg.attn_proj_quant,
                    )?);
                }
                LayerSlot::Moe { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    let mut w1_all = Vec::with_capacity(e_cnt * inter * d * 2);
                    let mut w2_all = Vec::with_capacity(e_cnt * d * inter * 2);
                    for ei in 0..e_cnt {
                        let up_name = format!("{pfx}.experts.{ei}.up_proj.weight");
                        let (dt1, sh1, raw1) = read_raw_bytes(repo, &up_name)?;
                        if sh1.iter().product::<usize>() != inter * d {
                            return Err(NemotronError::Weights(format!(
                                "bad shape for `{up_name}`: {sh1:?}"
                            )));
                        }
                        w1_all.extend_from_slice(&to_bf16_bytes(&up_name, dt1, &raw1)?);

                        let dn_name = format!("{pfx}.experts.{ei}.down_proj.weight");
                        let (dt2, sh2, raw2) = read_raw_bytes(repo, &dn_name)?;
                        if sh2.iter().product::<usize>() != d * inter {
                            return Err(NemotronError::Weights(format!(
                                "bad shape for `{dn_name}`: {sh2:?}"
                            )));
                        }
                        w2_all.extend_from_slice(&to_bf16_bytes(&dn_name, dt2, &raw2)?);
                    }
                    let (shared_up, shared_down) = if cfg.n_shared_experts == 1 {
                        let i_sh = cfg.moe_shared_expert_intermediate_size;
                        (
                            Some(load_bf16_buf(
                                dev,
                                repo,
                                &format!("{pfx}.shared_experts.up_proj.weight"),
                                i_sh * d,
                            )?),
                            Some(load_bf16_buf(
                                dev,
                                repo,
                                &format!("{pfx}.shared_experts.down_proj.weight"),
                                d * i_sh,
                            )?),
                        )
                    } else {
                        (None, None)
                    };
                    moe.push(Bf16StackedExperts {
                        w1: dev.device_buffer_from_slice(&w1_all)?,
                        w2: dev.device_buffer_from_slice(&w2_all)?,
                        shared_up,
                        shared_down,
                    });
                }
                LayerSlot::Mlp { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    mlp_up.push(load_bf16_buf(
                        dev,
                        repo,
                        &format!("{pfx}.up_proj.weight"),
                        cfg.intermediate_size * d,
                    )?);
                    mlp_down.push(load_bf16_buf(
                        dev,
                        repo,
                        &format!("{pfx}.down_proj.weight"),
                        d * cfg.intermediate_size,
                    )?);
                }
            }
        }

        let mut bytes = side_weights_bytes(&side)
            + embeddings.len_bytes() as u64
            + lm_head.as_ref().map_or(0, Bf16OrQuant::memory_bytes);
        for v in [&mamba_in, &mamba_out, &mlp_up, &mlp_down] {
            for b in v {
                bytes += b.len_bytes() as u64;
            }
        }
        for v in [&attn_q, &attn_k, &attn_v, &attn_o] {
            for item in v {
                bytes += item.memory_bytes();
            }
        }
        for m in &moe {
            let m: &Bf16StackedExperts<B> = m;
            let m_bytes = m.w1.len_bytes()
                + m.w2.len_bytes()
                + m.shared_up.as_ref().map_or(0, |b| b.len_bytes())
                + m.shared_down.as_ref().map_or(0, |b| b.len_bytes());
            bytes += m_bytes as u64;
        }

        Ok(Self {
            cfg: cfg.clone(),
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

impl<B: Backend> NemotronWeightBackend<B> for Bf16Weights<B> {
    fn format(&self) -> NemotronWeightFormat {
        NemotronWeightFormat::Bf16
    }

    fn embed_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        token_ids: B::View<'_>,
        out_bf16: B::View<'_>,
        seq_len: usize,
    ) -> Result<()> {
        ops.embed_bf16(
            enc,
            token_ids,
            self.embeddings.view(),
            out_bf16,
            seq_len,
            self.cfg.hidden_size,
            self.cfg.vocab_size,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        tag: NemotronLinearTag,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        match tag {
            NemotronLinearTag::AttnQ(s) => {
                let w = self.attn_q.get(s.0).ok_or_else(|| {
                    NemotronError::InvalidArgument(format!("missing BF16 weight for {tag:?}"))
                })?;
                return w.linear_bf16(
                    enc,
                    ops,
                    x_bf16,
                    out_bf16,
                    m,
                    d,
                    self.cfg.num_attention_heads * self.cfg.head_dim,
                );
            }
            NemotronLinearTag::AttnK(s) => {
                let w = self.attn_k.get(s.0).ok_or_else(|| {
                    NemotronError::InvalidArgument(format!("missing BF16 weight for {tag:?}"))
                })?;
                return w.linear_bf16(
                    enc,
                    ops,
                    x_bf16,
                    out_bf16,
                    m,
                    d,
                    self.cfg.num_key_value_heads * self.cfg.head_dim,
                );
            }
            NemotronLinearTag::AttnV(s) => {
                let w = self.attn_v.get(s.0).ok_or_else(|| {
                    NemotronError::InvalidArgument(format!("missing BF16 weight for {tag:?}"))
                })?;
                return w.linear_bf16(
                    enc,
                    ops,
                    x_bf16,
                    out_bf16,
                    m,
                    d,
                    self.cfg.num_key_value_heads * self.cfg.head_dim,
                );
            }
            NemotronLinearTag::AttnO(s) => {
                let w = self.attn_o.get(s.0).ok_or_else(|| {
                    NemotronError::InvalidArgument(format!("missing BF16 weight for {tag:?}"))
                })?;
                return w.linear_bf16(
                    enc,
                    ops,
                    x_bf16,
                    out_bf16,
                    m,
                    self.cfg.num_attention_heads * self.cfg.head_dim,
                    d,
                );
            }
            _ => {}
        }
        let (buf, in_dim, out_dim) = match tag {
            NemotronLinearTag::MambaIn(s) => {
                (self.mamba_in.get(s.0), d, self.cfg.mamba_in_proj_dim())
            }
            NemotronLinearTag::MambaOut(s) => {
                (self.mamba_out.get(s.0), self.cfg.mamba_d_inner(), d)
            }
            NemotronLinearTag::MoeSharedUp(s) => (
                self.moe.get(s.0).and_then(|e| e.shared_up.as_ref()),
                d,
                self.cfg.moe_shared_expert_intermediate_size,
            ),
            NemotronLinearTag::MoeSharedDown(s) => (
                self.moe.get(s.0).and_then(|e| e.shared_down.as_ref()),
                self.cfg.moe_shared_expert_intermediate_size,
                d,
            ),
            NemotronLinearTag::MlpUp(s) => (self.mlp_up.get(s.0), d, self.cfg.intermediate_size),
            NemotronLinearTag::MlpDown(s) => {
                (self.mlp_down.get(s.0), self.cfg.intermediate_size, d)
            }
            NemotronLinearTag::AttnQ(_)
            | NemotronLinearTag::AttnK(_)
            | NemotronLinearTag::AttnV(_)
            | NemotronLinearTag::AttnO(_) => (None, 0, 0),
        };
        let b = buf.ok_or_else(|| {
            NemotronError::InvalidArgument(format!("missing BF16 weight for {tag:?}"))
        })?;
        ops.linear_bf16(enc, x_bf16, b.view(), out_bf16, m, in_dim, out_dim)?;
        Ok(())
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
            group_size: 1,
            outer_denom: 1.0,
            pad0: 0,
        };
        ops.relu2_moe.bf16_moe_forward_grouped_f32(
            enc,
            x_bf16,
            m.w1.view(),
            m.w2.view(),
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
            group_size: 1,
            outer_denom: 1.0,
            pad0: 0,
        };
        ops.relu2_moe.bf16_moe_up_relu2_bf16(
            enc,
            x_bf16,
            m.w1.view(),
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
            group_size: 1,
            outer_denom: 1.0,
            pad0: 0,
        };
        ops.relu2_moe.bf16_moe_down_combine_f32(
            enc,
            inter_bf16,
            m.w2.view(),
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
        let Some(m) = self.moe.get(slot.0) else {
            return Ok(false);
        };
        let Some(sh_w2) = m.shared_down.as_ref() else {
            return Ok(false);
        };
        let p = MoeDownSharedAddParams {
            num_tokens: num_tokens as u32,
            top_k: self.cfg.num_experts_per_tok as u32,
            hidden_dim: self.cfg.hidden_size as u32,
            inter_dim: self.cfg.moe_intermediate_size as u32,
            num_experts: self.cfg.n_routed_experts as u32,
            group_size: 1,
            shared_inter_dim: self.cfg.moe_shared_expert_intermediate_size as u32,
            shared_group_size: 1,
        };
        Ok(ops.relu2_moe.try_bf16_moe_down_shared_add_bf16(
            enc,
            inter_bf16,
            m.w2.view(),
            topk_idx_u32,
            topk_w_f32,
            shared_inter_bf16,
            sh_w2.view(),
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
        if let Some(ref head) = self.lm_head {
            head.linear_bf16(
                enc,
                ops,
                x_bf16,
                logits_bf16,
                m,
                self.cfg.hidden_size,
                self.cfg.vocab_size,
            )
        } else {
            ops.linear_bf16(
                enc,
                x_bf16,
                self.embeddings.view(),
                logits_bf16,
                m,
                self.cfg.hidden_size,
                self.cfg.vocab_size,
            )?;
            Ok(())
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
        match self.lm_head.as_ref() {
            Some(Bf16OrQuant::Quant(q)) => {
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
            Some(Bf16OrQuant::Bf16(buf)) => {
                ops.quant.lm_head_argmax_bf16(
                    enc,
                    x_bf16,
                    buf.view(),
                    partial_vals_f32,
                    partial_idxs_u32,
                    out_idx_u32,
                    self.cfg.vocab_size as u32,
                    self.cfg.hidden_size as u32,
                )?;
                Ok(true)
            }
            None => {
                ops.quant.lm_head_argmax_bf16(
                    enc,
                    x_bf16,
                    self.embeddings.view(),
                    partial_vals_f32,
                    partial_idxs_u32,
                    out_idx_u32,
                    self.cfg.vocab_size as u32,
                    self.cfg.hidden_size as u32,
                )?;
                Ok(true)
            }
        }
    }

    fn side_weights(&self) -> &NemotronSideWeights<B> {
        &self.side
    }

    fn resident_bytes(&self) -> u64 {
        self.bytes
    }
}

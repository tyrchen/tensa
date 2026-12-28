//! NVIDIA ModelOpt NVFP4 weight backend (`weight` + `weight_scale` + `weight_scale_2` + BF16
//! attention) for `tensa-nemotron` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, SafetensorsRepo};
use tensa_ops::{Nvfp4View, Relu2MoeParams};

use crate::{
    config::{LayerSlot, MoeSlotIdx, NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    ops::NemotronOps,
    weights::{
        NemotronLinearTag, NemotronSideWeights, NemotronWeightBackend, NemotronWeightFormat,
        side_weights_bytes,
    },
    weights_io::{load_bf16_buf, load_scalar_f32, load_u8_bytes},
};

#[derive(Debug)]
enum Nvfp4OrBf16<B: Backend> {
    Nvfp4 {
        packed: B::Buffer,
        scales: B::Buffer,
        outer_scale: f32,
        out_dim: usize,
        in_dim: usize,
    },
    Bf16 {
        buf: B::Buffer,
        out_dim: usize,
        in_dim: usize,
    },
}

impl<B: Backend> Nvfp4OrBf16<B> {
    fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self> {
        let sc2_name = format!("{prefix}.weight_scale_2");
        if repo.contains(&sc2_name) {
            let pk = load_u8_bytes(repo, &format!("{prefix}.weight"), out_dim * (in_dim / 2))?;
            let sc = load_u8_bytes(
                repo,
                &format!("{prefix}.weight_scale"),
                out_dim * (in_dim / 16),
            )?;
            let outer_scale = load_scalar_f32(repo, &sc2_name)?;
            Ok(Self::Nvfp4 {
                packed: dev.device_buffer_from_slice(&pk)?,
                scales: dev.device_buffer_from_slice(&sc)?,
                outer_scale,
                out_dim,
                in_dim,
            })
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
            Self::Nvfp4 {
                packed,
                scales,
                outer_scale,
                out_dim,
                in_dim,
            } => {
                ops.nvfp.linear_nvfp4(
                    enc,
                    x_bf16,
                    Nvfp4View {
                        packed: packed.view(),
                        scales: scales.view(),
                        outer_scale: *outer_scale,
                        out_dim: *out_dim,
                        in_dim: *in_dim,
                    },
                    out_bf16,
                    m,
                    false,
                )?;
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

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::Nvfp4 { packed, scales, .. } => (packed.len_bytes() + scales.len_bytes()) as u64,
            Self::Bf16 { buf, .. } => buf.len_bytes() as u64,
        }
    }
}

#[derive(Debug)]
struct Nvfp4StackedExperts<B: Backend> {
    w1: B::Buffer,
    ws1: B::Buffer,
    amax1: B::Buffer,
    w2: B::Buffer,
    ws2: B::Buffer,
    amax2: B::Buffer,
    shared_up: Option<Nvfp4OrBf16<B>>,
    shared_down: Option<Nvfp4OrBf16<B>>,
}

/// NVIDIA ModelOpt NVFP4 weight backend (`weight` + `weight_scale` + `weight_scale_2` + BF16
/// attention).
#[derive(Debug)]
pub struct Nvfp4ModelOptWeights<B: Backend> {
    cfg: NemotronConfig,
    embeddings: B::Buffer,
    lm_head: Option<Nvfp4OrBf16<B>>,
    mamba_in: Vec<Nvfp4OrBf16<B>>,
    mamba_out: Vec<Nvfp4OrBf16<B>>,
    attn_q: Vec<Nvfp4OrBf16<B>>,
    attn_k: Vec<Nvfp4OrBf16<B>>,
    attn_v: Vec<Nvfp4OrBf16<B>>,
    attn_o: Vec<Nvfp4OrBf16<B>>,
    moe: Vec<Nvfp4StackedExperts<B>>,
    mlp_up: Vec<Nvfp4OrBf16<B>>,
    mlp_down: Vec<Nvfp4OrBf16<B>>,
    side: NemotronSideWeights<B>,
    bytes: u64,
}

impl<B: Backend> Nvfp4ModelOptWeights<B> {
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
            Some(Nvfp4OrBf16::load(dev, repo, "lm_head", cfg.vocab_size, d)?)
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
                    mamba_in.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.in_proj"),
                        cfg.mamba_in_proj_dim(),
                        d,
                    )?);
                    mamba_out.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.out_proj"),
                        d,
                        cfg.mamba_d_inner(),
                    )?);
                }
                LayerSlot::Attention { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    let q_dim = cfg.num_attention_heads * cfg.head_dim;
                    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                    attn_q.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.q_proj"),
                        q_dim,
                        d,
                    )?);
                    attn_k.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.k_proj"),
                        kv_dim,
                        d,
                    )?);
                    attn_v.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.v_proj"),
                        kv_dim,
                        d,
                    )?);
                    attn_o.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.o_proj"),
                        d,
                        q_dim,
                    )?);
                }
                LayerSlot::Moe { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    let mut w1_all = Vec::with_capacity(e_cnt * inter * (d / 2));
                    let mut ws1_all = Vec::with_capacity(e_cnt * inter * (d / 16));
                    let mut amax1_all = Vec::with_capacity(e_cnt * 4);
                    let mut w2_all = Vec::with_capacity(e_cnt * d * (inter / 2));
                    let mut ws2_all = Vec::with_capacity(e_cnt * d * (inter / 16));
                    let mut amax2_all = Vec::with_capacity(e_cnt * 4);

                    for ei in 0..e_cnt {
                        let up_p = format!("{pfx}.experts.{ei}.up_proj");
                        w1_all.extend_from_slice(&load_u8_bytes(
                            repo,
                            &format!("{up_p}.weight"),
                            inter * (d / 2),
                        )?);
                        ws1_all.extend_from_slice(&load_u8_bytes(
                            repo,
                            &format!("{up_p}.weight_scale"),
                            inter * (d / 16),
                        )?);
                        amax1_all.extend_from_slice(
                            &load_scalar_f32(repo, &format!("{up_p}.weight_scale_2"))?
                                .to_le_bytes(),
                        );

                        let dn_p = format!("{pfx}.experts.{ei}.down_proj");
                        w2_all.extend_from_slice(&load_u8_bytes(
                            repo,
                            &format!("{dn_p}.weight"),
                            d * (inter / 2),
                        )?);
                        ws2_all.extend_from_slice(&load_u8_bytes(
                            repo,
                            &format!("{dn_p}.weight_scale"),
                            d * (inter / 16),
                        )?);
                        amax2_all.extend_from_slice(
                            &load_scalar_f32(repo, &format!("{dn_p}.weight_scale_2"))?
                                .to_le_bytes(),
                        );
                    }

                    let (shared_up, shared_down) = if cfg.n_shared_experts == 1 {
                        let i_sh = cfg.moe_shared_expert_intermediate_size;
                        (
                            Some(Nvfp4OrBf16::load(
                                dev,
                                repo,
                                &format!("{pfx}.shared_experts.up_proj"),
                                i_sh,
                                d,
                            )?),
                            Some(Nvfp4OrBf16::load(
                                dev,
                                repo,
                                &format!("{pfx}.shared_experts.down_proj"),
                                d,
                                i_sh,
                            )?),
                        )
                    } else {
                        (None, None)
                    };

                    moe.push(Nvfp4StackedExperts {
                        w1: dev.device_buffer_from_slice(&w1_all)?,
                        ws1: dev.device_buffer_from_slice(&ws1_all)?,
                        amax1: dev.device_buffer_from_slice(&amax1_all)?,
                        w2: dev.device_buffer_from_slice(&w2_all)?,
                        ws2: dev.device_buffer_from_slice(&ws2_all)?,
                        amax2: dev.device_buffer_from_slice(&amax2_all)?,
                        shared_up,
                        shared_down,
                    });
                }
                LayerSlot::Mlp { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    mlp_up.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.up_proj"),
                        cfg.intermediate_size,
                        d,
                    )?);
                    mlp_down.push(Nvfp4OrBf16::load(
                        dev,
                        repo,
                        &format!("{pfx}.down_proj"),
                        d,
                        cfg.intermediate_size,
                    )?);
                }
            }
        }

        let mut bytes = side_weights_bytes(&side)
            + embeddings.len_bytes() as u64
            + lm_head.as_ref().map_or(0, Nvfp4OrBf16::memory_bytes);
        for v in [
            &mamba_in, &mamba_out, &attn_q, &attn_k, &attn_v, &attn_o, &mlp_up, &mlp_down,
        ] {
            for item in v {
                bytes += item.memory_bytes();
            }
        }
        for m in &moe {
            bytes += (m.w1.len_bytes()
                + m.ws1.len_bytes()
                + m.amax1.len_bytes()
                + m.w2.len_bytes()
                + m.ws2.len_bytes()
                + m.amax2.len_bytes()) as u64
                + m.shared_up.as_ref().map_or(0, Nvfp4OrBf16::memory_bytes)
                + m.shared_down.as_ref().map_or(0, Nvfp4OrBf16::memory_bytes);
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

impl<B: Backend> NemotronWeightBackend<B> for Nvfp4ModelOptWeights<B> {
    fn format(&self) -> NemotronWeightFormat {
        NemotronWeightFormat::Nvfp4ModelOpt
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
            group_size: 16,
            outer_denom: 1.0,
            pad0: 0,
        };
        ops.relu2_moe.nvfp4_moe_relu2_forward_f32(
            enc,
            &ops.nvfp,
            x_bf16,
            m.w1.view(),
            m.ws1.view(),
            m.amax1.view(),
            m.w2.view(),
            m.ws2.view(),
            m.amax2.view(),
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            p,
        )?;
        Ok(())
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
            head.linear_bf16(enc, ops, x_bf16, logits_bf16, m)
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
        let bf16_buf = match self.lm_head.as_ref() {
            Some(Nvfp4OrBf16::Bf16 { buf, .. }) => Some(buf),
            Some(Nvfp4OrBf16::Nvfp4 { .. }) => None,
            None => Some(&self.embeddings),
        };
        if let Some(buf) = bf16_buf {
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
        } else {
            Ok(false)
        }
    }

    fn side_weights(&self) -> &NemotronSideWeights<B> {
        &self.side
    }

    fn resident_bytes(&self) -> u64 {
        self.bytes
    }
}

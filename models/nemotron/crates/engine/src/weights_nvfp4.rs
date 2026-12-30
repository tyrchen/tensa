//! NVIDIA ModelOpt NVFP4 weight backend (`weight` + `weight_scale` + `weight_scale_2` + BF16
//! attention) for `tensa-nemotron` (`clade:RFC-160`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceKind, QuantWeight, SafetensorsRepo};
use tensa_ops::{Nvfp4View, Relu2MoeParams, repack_nvfp4_marlin_2d};

fn should_repack_sm80_marlin<B: Backend>(dev: &B) -> bool {
    let caps = dev.caps();
    caps.kind == DeviceKind::Cuda
        && caps.has_matrix_units
        && caps
            .compute_capability
            .is_some_and(|cc| ((8, 0)..(12, 0)).contains(&cc))
}

use crate::{
    config::{LayerSlot, LoadTimeQuantBits, MoeSlotIdx, NemotronConfig, NemotronSchedule},
    error::{NemotronError, Result},
    ops::NemotronOps,
    weights::{
        NemotronLinearTag, NemotronSideWeights, NemotronWeightBackend, NemotronWeightFormat,
        side_weights_bytes,
    },
    weights_io::{load_bf16_buf, load_scalar_f32, load_u8_bytes, try_load_bf16_as_quant},
};

#[derive(Debug)]
enum Nvfp4OrBf16<B: Backend> {
    Nvfp4 {
        packed: B::Buffer,
        scales: B::Buffer,
        outer_scale: f32,
        input_scale: f32,
        out_dim: usize,
        in_dim: usize,
        marlin_repacked: bool,
    },
    Quant(QuantWeight<B>),
    Bf16 {
        buf: B::Buffer,
        out_dim: usize,
        in_dim: usize,
    },
}

fn load_opt_input_scale(repo: &SafetensorsRepo, prefix: &str) -> Result<f32> {
    let name = format!("{prefix}.input_scale");
    if repo.contains(&name) {
        let s = load_scalar_f32(repo, &name)?;
        Ok(if s.is_finite() && s > 0.0 { s } else { 1.0 })
    } else {
        Ok(1.0)
    }
}

impl<B: Backend> Nvfp4OrBf16<B> {
    fn load(
        dev: &B,
        repo: &SafetensorsRepo,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self> {
        Self::load_with_bf16_quant(dev, repo, prefix, out_dim, in_dim, LoadTimeQuantBits::None)
    }

    fn load_with_bf16_quant(
        dev: &B,
        repo: &SafetensorsRepo,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        bf16_quant: LoadTimeQuantBits,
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
            let input_scale = load_opt_input_scale(repo, prefix)?;
            let marlin_repacked = should_repack_sm80_marlin(dev)
                && out_dim.is_multiple_of(16)
                && in_dim.is_multiple_of(64);
            let (pk_dev, sc_dev) = if marlin_repacked {
                let (mpk, msc) = repack_nvfp4_marlin_2d(&pk, &sc, out_dim, in_dim)?;
                (
                    dev.device_buffer_from_slice(&mpk)?,
                    dev.device_buffer_from_slice(&msc)?,
                )
            } else {
                (
                    dev.device_buffer_from_slice(&pk)?,
                    dev.device_buffer_from_slice(&sc)?,
                )
            };
            Ok(Self::Nvfp4 {
                packed: pk_dev,
                scales: sc_dev,
                outer_scale,
                input_scale,
                out_dim,
                in_dim,
                marlin_repacked,
            })
        } else if let Some(qw) = try_load_bf16_as_quant(
            dev,
            repo,
            &format!("{prefix}.weight"),
            out_dim,
            in_dim,
            bf16_quant,
        )? {
            Ok(Self::Quant(qw))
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
        preq_buf: Option<B::View<'_>>,
        m: usize,
    ) -> Result<()> {
        let _ = self.linear_opt_bf16(enc, ops, x_bf16, out_bf16, preq_buf, false, false, m)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_opt_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        preq_buf: Option<B::View<'_>>,
        preq_ready: bool,
        apply_relu2: bool,
        m: usize,
    ) -> Result<bool> {
        match self {
            Self::Nvfp4 {
                packed,
                scales,
                outer_scale,
                input_scale,
                out_dim,
                in_dim,
                marlin_repacked,
            } => {
                let view = Nvfp4View {
                    packed: packed.view(),
                    scales: scales.view(),
                    outer_scale: *outer_scale,
                    out_dim: *out_dim,
                    in_dim: *in_dim,
                };
                if *marlin_repacked {
                    Ok(ops.nvfp.linear_nvfp4_marlin_ext(
                        enc,
                        x_bf16,
                        view,
                        out_bf16,
                        m,
                        false,
                        apply_relu2,
                    )?)
                } else {
                    Ok(ops.nvfp.linear_nvfp4_w4a4_preq_ext(
                        enc,
                        x_bf16,
                        view,
                        *input_scale,
                        out_bf16,
                        preq_buf,
                        preq_ready,
                        apply_relu2,
                        m,
                        false,
                    )?)
                }
            }
            Self::Quant(q) => {
                let m_u = u32::try_from(m)
                    .map_err(|_| NemotronError::InvalidArgument(format!("m overflow: {m}")))?;
                ops.quant
                    .linear_affine_quantized(enc, x_bf16, q.as_view(), out_bf16, m_u)?;
                Ok(false)
            }
            Self::Bf16 {
                buf,
                out_dim,
                in_dim,
            } => {
                ops.linear_bf16(enc, x_bf16, buf.view(), out_bf16, m, *in_dim, *out_dim)?;
                Ok(false)
            }
        }
    }

    fn memory_bytes(&self) -> u64 {
        match self {
            Self::Nvfp4 { packed, scales, .. } => (packed.len_bytes() + scales.len_bytes()) as u64,
            Self::Quant(q) => q.memory_bytes() as u64,
            Self::Bf16 { buf, .. } => buf.len_bytes() as u64,
        }
    }
}

#[derive(Debug)]
struct Nvfp4StackedExperts<B: Backend> {
    w1: B::Buffer,
    ws1: B::Buffer,
    amax1: B::Buffer,
    in_scale1: B::Buffer,
    w2: B::Buffer,
    ws2: B::Buffer,
    amax2: B::Buffer,
    in_scale2: B::Buffer,
    marlin_repacked: bool,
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
            Some(Nvfp4OrBf16::load_with_bf16_quant(
                dev,
                repo,
                "lm_head",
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
                    attn_q.push(Nvfp4OrBf16::load_with_bf16_quant(
                        dev,
                        repo,
                        &format!("{pfx}.q_proj"),
                        q_dim,
                        d,
                        cfg.attn_proj_quant,
                    )?);
                    attn_k.push(Nvfp4OrBf16::load_with_bf16_quant(
                        dev,
                        repo,
                        &format!("{pfx}.k_proj"),
                        kv_dim,
                        d,
                        cfg.attn_proj_quant,
                    )?);
                    attn_v.push(Nvfp4OrBf16::load_with_bf16_quant(
                        dev,
                        repo,
                        &format!("{pfx}.v_proj"),
                        kv_dim,
                        d,
                        cfg.attn_proj_quant,
                    )?);
                    attn_o.push(Nvfp4OrBf16::load_with_bf16_quant(
                        dev,
                        repo,
                        &format!("{pfx}.o_proj"),
                        d,
                        q_dim,
                        cfg.attn_proj_quant,
                    )?);
                }
                LayerSlot::Moe { global, .. } => {
                    let pfx = format!("backbone.layers.{}.mixer", global.0);
                    let w1_stride = inter * (d / 2);
                    let ws1_stride = inter * (d / 16);
                    let w2_stride = d * (inter / 2);
                    let ws2_stride = d * (inter / 16);
                    let mut w1_all = vec![0u8; e_cnt * w1_stride];
                    let mut ws1_all = vec![0u8; e_cnt * ws1_stride];
                    let mut amax1_all = vec![0u8; e_cnt * 4];
                    let mut in_scale1_all = vec![0u8; e_cnt * 4];
                    let mut w2_all = vec![0u8; e_cnt * w2_stride];
                    let mut ws2_all = vec![0u8; e_cnt * ws2_stride];
                    let mut amax2_all = vec![0u8; e_cnt * 4];
                    let mut in_scale2_all = vec![0u8; e_cnt * 4];

                    let workers = std::thread::available_parallelism()
                        .map_or(4, std::num::NonZeroUsize::get)
                        .clamp(1, 8)
                        .min(e_cnt.max(1));
                    let experts_per_worker = e_cnt.div_ceil(workers);
                    let marlin_repack_moe = should_repack_sm80_marlin(dev)
                        && d.is_multiple_of(64)
                        && inter.is_multiple_of(64);
                    let load_res: Result<()> = std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(workers);
                        let pfx_ref = pfx.as_str();
                        let w1_chunks = w1_all.chunks_mut(experts_per_worker * w1_stride);
                        let ws1_chunks = ws1_all.chunks_mut(experts_per_worker * ws1_stride);
                        let am1_chunks = amax1_all.chunks_mut(experts_per_worker * 4);
                        let is1_chunks = in_scale1_all.chunks_mut(experts_per_worker * 4);
                        let w2_chunks = w2_all.chunks_mut(experts_per_worker * w2_stride);
                        let ws2_chunks = ws2_all.chunks_mut(experts_per_worker * ws2_stride);
                        let am2_chunks = amax2_all.chunks_mut(experts_per_worker * 4);
                        let is2_chunks = in_scale2_all.chunks_mut(experts_per_worker * 4);
                        for (wi, (((((((w1c, ws1c), am1c), is1c), w2c), ws2c), am2c), is2c)) in
                            w1_chunks
                                .zip(ws1_chunks)
                                .zip(am1_chunks)
                                .zip(is1_chunks)
                                .zip(w2_chunks)
                                .zip(ws2_chunks)
                                .zip(am2_chunks)
                                .zip(is2_chunks)
                                .enumerate()
                        {
                            let e_start = wi * experts_per_worker;
                            let e_end = (e_start + experts_per_worker).min(e_cnt);
                            handles.push(s.spawn(move || -> Result<()> {
                                for (local_i, ei) in (e_start..e_end).enumerate() {
                                    let up_p = format!("{pfx_ref}.experts.{ei}.up_proj");
                                    let w1 =
                                        load_u8_bytes(repo, &format!("{up_p}.weight"), w1_stride)?;
                                    let ws1 = load_u8_bytes(
                                        repo,
                                        &format!("{up_p}.weight_scale"),
                                        ws1_stride,
                                    )?;
                                    if marlin_repack_moe {
                                        let (mw1, mws1) =
                                            repack_nvfp4_marlin_2d(&w1, &ws1, inter, d)?;
                                        w1c[local_i * w1_stride..(local_i + 1) * w1_stride]
                                            .copy_from_slice(&mw1);
                                        ws1c[local_i * ws1_stride..(local_i + 1) * ws1_stride]
                                            .copy_from_slice(&mws1);
                                    } else {
                                        w1c[local_i * w1_stride..(local_i + 1) * w1_stride]
                                            .copy_from_slice(&w1);
                                        ws1c[local_i * ws1_stride..(local_i + 1) * ws1_stride]
                                            .copy_from_slice(&ws1);
                                    }
                                    let a1 =
                                        load_scalar_f32(repo, &format!("{up_p}.weight_scale_2"))?
                                            .to_le_bytes();
                                    am1c[local_i * 4..(local_i + 1) * 4].copy_from_slice(&a1);
                                    let i1 = load_opt_input_scale(repo, &up_p)?.to_le_bytes();
                                    is1c[local_i * 4..(local_i + 1) * 4].copy_from_slice(&i1);

                                    let dn_p = format!("{pfx_ref}.experts.{ei}.down_proj");
                                    let w2 =
                                        load_u8_bytes(repo, &format!("{dn_p}.weight"), w2_stride)?;
                                    let ws2 = load_u8_bytes(
                                        repo,
                                        &format!("{dn_p}.weight_scale"),
                                        ws2_stride,
                                    )?;
                                    if marlin_repack_moe {
                                        let (mw2, mws2) =
                                            repack_nvfp4_marlin_2d(&w2, &ws2, d, inter)?;
                                        w2c[local_i * w2_stride..(local_i + 1) * w2_stride]
                                            .copy_from_slice(&mw2);
                                        ws2c[local_i * ws2_stride..(local_i + 1) * ws2_stride]
                                            .copy_from_slice(&mws2);
                                    } else {
                                        w2c[local_i * w2_stride..(local_i + 1) * w2_stride]
                                            .copy_from_slice(&w2);
                                        ws2c[local_i * ws2_stride..(local_i + 1) * ws2_stride]
                                            .copy_from_slice(&ws2);
                                    }
                                    let a2 =
                                        load_scalar_f32(repo, &format!("{dn_p}.weight_scale_2"))?
                                            .to_le_bytes();
                                    am2c[local_i * 4..(local_i + 1) * 4].copy_from_slice(&a2);
                                    let i2 = load_opt_input_scale(repo, &dn_p)?.to_le_bytes();
                                    is2c[local_i * 4..(local_i + 1) * 4].copy_from_slice(&i2);
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            match h.join() {
                                Ok(r) => r?,
                                Err(_) => {
                                    return Err(NemotronError::Weights(
                                        "parallel NVFP4 MoE loader thread panicked".to_owned(),
                                    ));
                                }
                            }
                        }
                        Ok(())
                    });
                    load_res?;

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
                        in_scale1: dev.device_buffer_from_slice(&in_scale1_all)?,
                        w2: dev.device_buffer_from_slice(&w2_all)?,
                        ws2: dev.device_buffer_from_slice(&ws2_all)?,
                        amax2: dev.device_buffer_from_slice(&amax2_all)?,
                        in_scale2: dev.device_buffer_from_slice(&in_scale2_all)?,
                        marlin_repacked: marlin_repack_moe,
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
                + m.in_scale1.len_bytes()
                + m.w2.len_bytes()
                + m.ws2.len_bytes()
                + m.amax2.len_bytes()
                + m.in_scale2.len_bytes()) as u64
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

    fn linear_weight(&self, tag: NemotronLinearTag) -> Option<&Nvfp4OrBf16<B>> {
        match tag {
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
        let w = self.linear_weight(tag).ok_or_else(|| {
            NemotronError::InvalidArgument(format!("missing linear weight for {tag:?}"))
        })?;
        w.linear_bf16(enc, ops, x_bf16, out_bf16, None, m)
    }

    fn linear_preq_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        tag: NemotronLinearTag,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        preq_buf: Option<B::View<'_>>,
        m: usize,
    ) -> Result<()> {
        let _ =
            self.linear_preq_opt_bf16(enc, ops, tag, x_bf16, out_bf16, preq_buf, false, false, m)?;
        Ok(())
    }

    fn nvfp4_input_scale(&self, tag: NemotronLinearTag) -> Option<f32> {
        match self.linear_weight(tag)? {
            Nvfp4OrBf16::Nvfp4 { input_scale, .. } => Some(*input_scale),
            Nvfp4OrBf16::Bf16 { .. } | Nvfp4OrBf16::Quant(_) => None,
        }
    }

    fn linear_preq_opt_bf16(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        tag: NemotronLinearTag,
        x_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        preq_buf: Option<B::View<'_>>,
        preq_ready: bool,
        apply_relu2: bool,
        m: usize,
    ) -> Result<bool> {
        let w = self.linear_weight(tag).ok_or_else(|| {
            NemotronError::InvalidArgument(format!("missing linear weight for {tag:?}"))
        })?;
        w.linear_opt_bf16(
            enc,
            ops,
            x_bf16,
            out_bf16,
            preq_buf,
            preq_ready,
            apply_relu2,
            m,
        )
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
        self.moe_routed_w4a4_preq_f32(
            enc,
            ops,
            slot,
            x_bf16,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            None,
            num_tokens,
        )
    }

    fn moe_routed_w4a4_preq_f32(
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
        preq_buf: Option<B::View<'_>>,
        num_tokens: usize,
    ) -> Result<()> {
        self.moe_routed_w4a4_preq_a_f32(
            enc,
            ops,
            slot,
            x_bf16,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            preq_buf,
            None,
            num_tokens,
        )
    }

    fn moe_routed_w4a4_preq_a_f32(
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
        preq_buf: Option<B::View<'_>>,
        x_preq_ready: Option<B::View<'_>>,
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
        if m.marlin_repacked {
            ops.relu2_moe.nvfp4_moe_relu2_marlin_forward_f32(
                enc,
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
        } else {
            ops.relu2_moe.nvfp4_moe_relu2_forward_w4a4_preq_a_f32(
                enc,
                &ops.nvfp,
                x_bf16,
                m.w1.view(),
                m.ws1.view(),
                m.amax1.view(),
                m.w2.view(),
                m.ws2.view(),
                m.amax2.view(),
                Some((m.in_scale1.view(), m.in_scale2.view())),
                topk_idx_u32,
                topk_w_f32,
                inter_bf16,
                out_f32,
                grouped_scratch,
                preq_buf,
                x_preq_ready,
                p,
            )?;
        }
        Ok(())
    }

    fn try_shared_mlp_fused_fp4(
        &self,
        enc: &mut B::Batch,
        ops: &NemotronOps<B>,
        slot: MoeSlotIdx,
        x_preq_buf: B::View<'_>,
        sh_preq_buf: B::View<'_>,
        sh_out_bf16: B::View<'_>,
        num_tokens: usize,
    ) -> Result<bool> {
        let Some(m) = self.moe.get(slot.0) else {
            return Ok(false);
        };
        let (
            Some(Nvfp4OrBf16::Nvfp4 {
                packed: up_pk,
                scales: up_sc,
                outer_scale: up_outer,
                out_dim: up_n,
                in_dim: up_k,
                ..
            }),
            Some(
                down_w @ Nvfp4OrBf16::Nvfp4 {
                    input_scale: down_in_sc,
                    ..
                },
            ),
        ) = (m.shared_up.as_ref(), m.shared_down.as_ref())
        else {
            return Ok(false);
        };
        let dispatched = ops.nvfp.linear_nvfp4_w4a4_preq_relu2_to_fp4(
            enc,
            x_preq_buf,
            Nvfp4View {
                packed: up_pk.view(),
                scales: up_sc.view(),
                outer_scale: *up_outer,
                out_dim: *up_n,
                in_dim: *up_k,
            },
            *down_in_sc,
            B::reborrow(sh_preq_buf),
            num_tokens,
        )?;
        if !dispatched {
            return Ok(false);
        }
        enc.barrier()?;
        // `sh_preq_buf` already holds quantized FP4 activations (`preq_ready = true`), so
        // `linear_nvfp4_w4a4_preq_ext` reads only `sh_preq_buf` and ignores `a_bf16`.
        let _ = down_w.linear_opt_bf16(
            enc,
            ops,
            B::reborrow(sh_out_bf16),
            sh_out_bf16,
            Some(sh_preq_buf),
            true,
            false,
            num_tokens,
        )?;
        Ok(true)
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
            head.linear_bf16(enc, ops, x_bf16, logits_bf16, None, m)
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
            Some(Nvfp4OrBf16::Quant(q)) => {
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
            Some(Nvfp4OrBf16::Bf16 { buf, .. }) => {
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
            Some(Nvfp4OrBf16::Nvfp4 { .. }) => Ok(false),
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

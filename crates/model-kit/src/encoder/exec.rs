//! Static-dispatch GPU (`tensa-ops`) execution engine for [`super::BidirectionalEncoder`].
//!
//! Uses pre-allocated scratch buffers (zero per-call GPU allocations once warmed to `cap_seq`),
//! zero `Box<dyn ...>` dispatch, zero D2H syncs inside the layer loop, and zero custom shaders.
#![forbid(unsafe_code)]

use std::fmt;

use half::bf16;
use tensa_core::{
    Backend, BatchOptions, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement,
};
use tensa_ops::{
    ActivationDType, InferPagedAttnParams, SharedDenseBf16Ops, SharedDiffusionOps, SharedGgufOps,
    SharedInferOps, SharedLinearWeight, SharedNvfpOps, SharedQuantOps, UnifiedLinearOps,
};

use super::{
    config::{
        EncoderAttentionKind, EncoderConfig, EncoderMlpSpec, EncoderNormPlacement,
        EncoderPosEncodingSpec,
    },
    cpu_exec::bf16_bytes_to_f32,
    weights::{EncoderMlpWeights, EncoderNormWeights, EncoderWeights, LinearWithBias},
};
use crate::error::{ModelKitError, Result};

/// Pre-compiled `tensa-ops` compute pipelines for [`super::BidirectionalEncoder`].
pub(crate) struct EncoderGpuOps<B: Backend> {
    pub(crate) dense: SharedDenseBf16Ops<B>,
    pub(crate) quant: SharedQuantOps<B>,
    pub(crate) infer: SharedInferOps<B>,
    pub(crate) diffusion: SharedDiffusionOps<B>,
    pub(crate) gguf: Option<SharedGgufOps<B>>,
    pub(crate) nvfp: Option<SharedNvfpOps<B>>,
    pub(crate) geglu_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for EncoderGpuOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderGpuOps")
            .field("has_gguf", &self.gguf.is_some())
            .field("has_nvfp", &self.nvfp.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> EncoderGpuOps<B> {
    pub(crate) fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        Ok(Self {
            dense: SharedDenseBf16Ops::from_library(dev, lib)?,
            quant: SharedQuantOps::from_library(dev, lib)?,
            infer: SharedInferOps::from_library(lib, ActivationDType::Bf16)?,
            diffusion: SharedDiffusionOps::from_library(lib)?,
            gguf: SharedGgufOps::from_library(lib).ok(),
            nvfp: SharedNvfpOps::from_library(dev, lib).ok(),
            geglu_bf16: lib.kernel("geglu_bf16")?,
        })
    }

    #[inline]
    fn unified_linear_ops(&self) -> UnifiedLinearOps<'_, B> {
        let mut uops = UnifiedLinearOps::new(&self.dense, &self.quant).with_infer(&self.infer);
        if let Some(ref g) = self.gguf {
            uops = uops.with_gguf(g);
        }
        if let Some(ref n) = self.nvfp {
            uops = uops.with_nvfp(n);
        }
        uops
    }

    fn linear_with_bias(
        &self,
        batch: &mut B::Batch,
        proj: &LinearWithBias<B>,
        x: B::View<'_>,
        y: B::View<'_>,
        ones: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        let (out_dim, in_dim) = proj.weight.dims();
        // Preserve single-kernel fused BF16 bias epilogue on dense BF16 weights.
        if let (SharedLinearWeight::Bf16 { buf, .. }, Some(bias)) = (&proj.weight, &proj.bias) {
            self.dense.linear_bf16(
                batch,
                x,
                buf.view(),
                Some(bias.view()),
                y,
                m,
                in_dim,
                out_dim,
                true,
            )?;
            return Ok(());
        }
        let uops = self.unified_linear_ops();
        proj.weight
            .encode_forward_bf16(batch, &uops, x, B::reborrow(y), m)?;
        if let Some(ref b) = proj.bias {
            let ones_bytes = m.saturating_mul(out_dim).saturating_mul(2);
            self.diffusion.gated_residual_add_bf16(
                batch,
                B::reborrow(y),
                ones.subslice(0, ones_bytes)?,
                b.view(),
                y,
                m,
                out_dim,
                true,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_norm(
        &self,
        batch: &mut B::Batch,
        norm: &EncoderNormWeights<B>,
        x: B::View<'_>,
        y: B::View<'_>,
        seq_len: usize,
        hidden_size: usize,
        is_rmsnorm: bool,
        eps: f32,
    ) -> Result<()> {
        if is_rmsnorm && !norm.has_bias {
            self.dense
                .rmsnorm_bf16(batch, x, norm.weight.view(), y, seq_len, hidden_size, eps)?;
        } else {
            self.diffusion.adaln_modulate_bf16(
                batch,
                x,
                norm.bias.view(),
                norm.scale_minus_one.view(),
                y,
                seq_len,
                hidden_size,
                true,
                is_rmsnorm,
                eps,
            )?;
        }
        Ok(())
    }

    fn geglu_bf16_dispatch(
        &self,
        batch: &mut B::Batch,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let n_u = u32::try_from(count)
            .map_err(|_| ModelKitError::InvalidInput("geglu count exceeds u32::MAX".to_owned()))?;
        batch.set_kernel(&self.geglu_bf16)?;
        batch.set_buffer(0, gate)?;
        batch.set_buffer(1, up)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &n_u)?;
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))?;
        Ok(())
    }
}

/// Reusable pre-allocated GPU scratch arena for [`super::BidirectionalEncoder`].
pub(crate) struct EncoderScratch<B: Backend> {
    cap_seq: usize,
    token_ids: B::Buffer,
    pos_ids: B::Buffer,
    rope_pos3: B::Buffer,
    global_slots: B::Buffer,
    global_lens: B::Buffer,
    local_slots: B::Buffer,
    local_lens: B::Buffer,
    h: B::Buffer,
    tmp_h: B::Buffer,
    norm_buf: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    attn_out: B::Buffer,
    proj_out: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    ones: B::Buffer,
}

impl<B: Backend> fmt::Debug for EncoderScratch<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderScratch")
            .field("cap_seq", &self.cap_seq)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> EncoderScratch<B> {
    pub(crate) fn allocate(dev: &B, cfg: &EncoderConfig, cap_seq: usize) -> Result<Self> {
        let cap = cap_seq.max(16);
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let h_bytes = cap.saturating_mul(h).saturating_mul(2).max(64);
        let i_bytes = cap.saturating_mul(inter).saturating_mul(2).max(64);
        let max_ones_elems = cap.saturating_mul(h.max(inter));
        let ones_bits = vec![bf16::from_f32(1.0).to_bits(); max_ones_elems.max(32)];

        let has_local = cfg
            .layers
            .iter()
            .any(|l| matches!(l.attention_kind, EncoderAttentionKind::SlidingWindow { .. }));
        let local_table_bytes = if has_local {
            cap.saturating_mul(cap).saturating_mul(4).max(64)
        } else {
            64
        };

        Ok(Self {
            cap_seq: cap,
            token_ids: dev.alloc_buffer(cap.saturating_mul(4).max(64), Placement::Host)?,
            pos_ids: dev.alloc_buffer(cap.saturating_mul(4).max(64), Placement::Host)?,
            rope_pos3: dev.alloc_buffer(cap.saturating_mul(12).max(64), Placement::Host)?,
            global_slots: dev.alloc_buffer(cap.saturating_mul(4).max(64), Placement::Host)?,
            global_lens: dev.alloc_buffer(cap.saturating_mul(4).max(64), Placement::Host)?,
            local_slots: dev.alloc_buffer(local_table_bytes, Placement::Host)?,
            local_lens: dev.alloc_buffer(cap.saturating_mul(4).max(64), Placement::Host)?,
            h: dev.alloc_buffer(h_bytes, Placement::Device)?,
            tmp_h: dev.alloc_buffer(h_bytes, Placement::Device)?,
            norm_buf: dev.alloc_buffer(h_bytes, Placement::Device)?,
            q: dev.alloc_buffer(h_bytes, Placement::Device)?,
            k: dev.alloc_buffer(h_bytes, Placement::Device)?,
            v: dev.alloc_buffer(h_bytes, Placement::Device)?,
            attn_out: dev.alloc_buffer(h_bytes, Placement::Device)?,
            proj_out: dev.alloc_buffer(h_bytes, Placement::Device)?,
            gate: dev.alloc_buffer(i_bytes, Placement::Device)?,
            up: dev.alloc_buffer(i_bytes, Placement::Device)?,
            ones: dev.device_buffer_from_slice(&ones_bits)?,
        })
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        dev: &B,
        cfg: &EncoderConfig,
        seq_len: usize,
    ) -> Result<()> {
        if seq_len <= self.cap_seq {
            return Ok(());
        }
        let next_cap = seq_len.next_power_of_two().max(self.cap_seq * 2);
        *self = Self::allocate(dev, cfg, next_cap)?;
        Ok(())
    }
}

/// Runs the full bidirectional encoder forward pass on GPU via `tensa-ops`, returning `[seq_len,
/// hidden_size]` FP32 hidden states (single final D2H read; zero D2H syncs inside layers).
pub(crate) fn forward_hidden_gpu<B: Backend>(
    dev: &B,
    ops: &EncoderGpuOps<B>,
    cfg: &EncoderConfig,
    weights: &EncoderWeights<B>,
    scratch: &mut EncoderScratch<B>,
    token_ids: &[u32],
) -> Result<Vec<f32>> {
    let seq_len = token_ids.len();
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    scratch.ensure_capacity(dev, cfg, seq_len)?;

    let seq_u32 = u32::try_from(seq_len)
        .map_err(|_| ModelKitError::InvalidInput("seq_len exceeds u32::MAX".to_owned()))?;
    let n_heads_u32 = u32::try_from(cfg.num_attention_heads)
        .map_err(|_| ModelKitError::InvalidConfig("num_attention_heads exceeds u32".to_owned()))?;
    let head_dim_u32 = u32::try_from(cfg.head_dim)
        .map_err(|_| ModelKitError::InvalidConfig("head_dim exceeds u32".to_owned()))?;

    dev.write_device_slice(&mut scratch.token_ids, token_ids)?;

    let pos_ids = cfg.position_ids_for_tokens(token_ids);
    if weights.position_embeddings.is_some() {
        dev.write_device_slice(&mut scratch.pos_ids, &pos_ids)?;
    }
    if matches!(cfg.pos_encoding, EncoderPosEncodingSpec::Rope { .. }) {
        let mut pos3 = Vec::with_capacity(seq_len * 3);
        for t in 0..seq_len {
            let ti = i32::try_from(t).unwrap_or(i32::MAX);
            pos3.push(ti);
            pos3.push(0);
            pos3.push(0);
        }
        dev.write_device_slice(&mut scratch.rope_pos3, &pos3)?;
    }

    let global_slots: Vec<u32> = (0..seq_u32).collect();
    let global_lens: Vec<u32> = vec![seq_u32; seq_len];
    dev.write_device_slice(&mut scratch.global_slots, &global_slots)?;
    dev.write_device_slice(&mut scratch.global_lens, &global_lens)?;

    let local_window = cfg.layers.iter().find_map(|l| match l.attention_kind {
        EncoderAttentionKind::SlidingWindow { window_size } => Some(window_size),
        EncoderAttentionKind::Global => None,
    });
    if let Some(win) = local_window {
        let radius = win / 2;
        let mut table = vec![0_u32; seq_len * seq_len];
        let mut lens = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let lo = t.saturating_sub(radius);
            let hi = t.saturating_add(radius).min(seq_len - 1);
            let len = hi - lo + 1;
            lens.push(u32::try_from(len).unwrap_or(seq_u32));
            let base = t * seq_len;
            for (k, pos) in (lo..=hi).enumerate() {
                table[base + k] = u32::try_from(pos).unwrap_or(0);
            }
        }
        dev.write_device_slice(&mut scratch.local_slots, &table)?;
        dev.write_device_slice(&mut scratch.local_lens, &lens)?;
    }

    let h_bytes = seq_len.saturating_mul(h).saturating_mul(2);
    let i_bytes = seq_len.saturating_mul(inter).saturating_mul(2);
    let h_elems = seq_len.saturating_mul(h);
    let i_elems = seq_len.saturating_mul(inter);
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (cfg.head_dim as f32).sqrt();
    let is_rms = cfg.norm.is_rmsnorm();
    let norm_eps = cfg.norm.eps();

    let mut batch = dev.begin(BatchOptions::default())?;

    // 1. Word + Position + Token-Type embeddings
    ops.dense.embed_lookup_bf16(
        &mut batch,
        scratch.token_ids.slice(0, seq_len * 4)?,
        weights.word_embeddings.view(),
        scratch.h.slice(0, h_bytes)?,
        seq_len,
        h,
        cfg.vocab_size,
        1.0,
    )?;
    if let Some(ref pos_emb) = weights.position_embeddings {
        ops.dense.embed_lookup_bf16(
            &mut batch,
            scratch.pos_ids.slice(0, seq_len * 4)?,
            pos_emb.view(),
            scratch.tmp_h.slice(0, h_bytes)?,
            seq_len,
            h,
            cfg.max_position_embeddings,
            1.0,
        )?;
        ops.dense.add_scaled_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            scratch.tmp_h.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            1.0,
            h_elems,
        )?;
    }
    if let Some(ref tt0) = weights.token_type_zero {
        ops.diffusion.gated_residual_add_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            scratch.ones.slice(0, h_bytes)?,
            tt0.view(),
            scratch.h.slice(0, h_bytes)?,
            seq_len,
            h,
            true,
        )?;
    }
    if let Some(ref emb_norm) = weights.embed_norm {
        ops.apply_norm(
            &mut batch,
            emb_norm,
            scratch.h.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            seq_len,
            h,
            is_rms,
            norm_eps,
        )?;
    }

    // 2. Encoder transformer layers
    for (layer_cfg, lw) in cfg.layers.iter().zip(&weights.layers) {
        let attn_in = match cfg.norm_placement {
            EncoderNormPlacement::PreNorm => {
                if let Some(ref norm) = lw.attn_norm {
                    ops.apply_norm(
                        &mut batch,
                        norm,
                        scratch.h.slice(0, h_bytes)?,
                        scratch.norm_buf.slice(0, h_bytes)?,
                        seq_len,
                        h,
                        is_rms,
                        norm_eps,
                    )?;
                    scratch.norm_buf.slice(0, h_bytes)?
                } else {
                    scratch.h.slice(0, h_bytes)?
                }
            }
            EncoderNormPlacement::PostNorm => scratch.h.slice(0, h_bytes)?,
        };

        ops.linear_with_bias(
            &mut batch,
            &lw.q_proj,
            attn_in,
            scratch.q.slice(0, h_bytes)?,
            scratch.ones.view(),
            seq_len,
        )?;
        ops.linear_with_bias(
            &mut batch,
            &lw.k_proj,
            attn_in,
            scratch.k.slice(0, h_bytes)?,
            scratch.ones.view(),
            seq_len,
        )?;
        ops.linear_with_bias(
            &mut batch,
            &lw.v_proj,
            attn_in,
            scratch.v.slice(0, h_bytes)?,
            scratch.ones.view(),
            seq_len,
        )?;

        if let Some(theta) = layer_cfg.rope_theta {
            let axis_dims = [head_dim_u32 / 2, 0, 0];
            let pos3_view = scratch.rope_pos3.slice(0, seq_len * 12)?;
            ops.diffusion.rope_nd_bf16(
                &mut batch,
                scratch.q.slice(0, h_bytes)?,
                pos3_view,
                scratch.q.slice(0, h_bytes)?,
                seq_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                axis_dims,
                false,
                theta,
            )?;
            ops.diffusion.rope_nd_bf16(
                &mut batch,
                scratch.k.slice(0, h_bytes)?,
                pos3_view,
                scratch.k.slice(0, h_bytes)?,
                seq_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                axis_dims,
                false,
                theta,
            )?;
        }

        let (slots_view, lens_view, max_stride) = match layer_cfg.attention_kind {
            EncoderAttentionKind::Global => (
                scratch.global_slots.slice(0, seq_len * 4)?,
                scratch.global_lens.slice(0, seq_len * 4)?,
                0_u32,
            ),
            EncoderAttentionKind::SlidingWindow { .. } => (
                scratch.local_slots.slice(0, seq_len * seq_len * 4)?,
                scratch.local_lens.slice(0, seq_len * 4)?,
                seq_u32,
            ),
        };
        ops.infer.paged_gqa_attn(
            &mut batch,
            scratch.q.slice(0, h_bytes)?,
            scratch.k.slice(0, h_bytes)?,
            scratch.v.slice(0, h_bytes)?,
            slots_view,
            lens_view,
            scratch.attn_out.slice(0, h_bytes)?,
            InferPagedAttnParams {
                m: seq_u32,
                n_heads: n_heads_u32,
                n_kv: n_heads_u32,
                head_dim: head_dim_u32,
                max_seq_stride: max_stride,
                scale,
            },
        )?;

        ops.linear_with_bias(
            &mut batch,
            &lw.o_proj,
            scratch.attn_out.slice(0, h_bytes)?,
            scratch.proj_out.slice(0, h_bytes)?,
            scratch.ones.view(),
            seq_len,
        )?;
        ops.dense.add_scaled_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            scratch.proj_out.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            1.0,
            h_elems,
        )?;

        if cfg.norm_placement == EncoderNormPlacement::PostNorm
            && let Some(ref norm) = lw.attn_norm
        {
            ops.apply_norm(
                &mut batch,
                norm,
                scratch.h.slice(0, h_bytes)?,
                scratch.h.slice(0, h_bytes)?,
                seq_len,
                h,
                is_rms,
                norm_eps,
            )?;
        }

        let mlp_in = match cfg.norm_placement {
            EncoderNormPlacement::PreNorm => {
                ops.apply_norm(
                    &mut batch,
                    &lw.mlp_norm,
                    scratch.h.slice(0, h_bytes)?,
                    scratch.norm_buf.slice(0, h_bytes)?,
                    seq_len,
                    h,
                    is_rms,
                    norm_eps,
                )?;
                scratch.norm_buf.slice(0, h_bytes)?
            }
            EncoderNormPlacement::PostNorm => scratch.h.slice(0, h_bytes)?,
        };

        match &lw.mlp {
            EncoderMlpWeights::Gelu { up_proj, down_proj } => {
                ops.linear_with_bias(
                    &mut batch,
                    up_proj,
                    mlp_in,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.ones.view(),
                    seq_len,
                )?;
                ops.geglu_bf16_dispatch(
                    &mut batch,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.ones.slice(0, i_bytes)?,
                    scratch.gate.slice(0, i_bytes)?,
                    i_elems,
                )?;
                ops.linear_with_bias(
                    &mut batch,
                    down_proj,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.proj_out.slice(0, h_bytes)?,
                    scratch.ones.view(),
                    seq_len,
                )?;
            }
            EncoderMlpWeights::Gated {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                ops.linear_with_bias(
                    &mut batch,
                    gate_proj,
                    mlp_in,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.ones.view(),
                    seq_len,
                )?;
                ops.linear_with_bias(
                    &mut batch,
                    up_proj,
                    mlp_in,
                    scratch.up.slice(0, i_bytes)?,
                    scratch.ones.view(),
                    seq_len,
                )?;
                match cfg.mlp {
                    EncoderMlpSpec::GeGlu | EncoderMlpSpec::Gelu => {
                        ops.geglu_bf16_dispatch(
                            &mut batch,
                            scratch.gate.slice(0, i_bytes)?,
                            scratch.up.slice(0, i_bytes)?,
                            scratch.gate.slice(0, i_bytes)?,
                            i_elems,
                        )?;
                    }
                    EncoderMlpSpec::SwiGlu => {
                        ops.dense.swiglu_bf16(
                            &mut batch,
                            scratch.gate.slice(0, i_bytes)?,
                            scratch.up.slice(0, i_bytes)?,
                            scratch.gate.slice(0, i_bytes)?,
                            i_elems,
                        )?;
                    }
                }
                ops.linear_with_bias(
                    &mut batch,
                    down_proj,
                    scratch.gate.slice(0, i_bytes)?,
                    scratch.proj_out.slice(0, h_bytes)?,
                    scratch.ones.view(),
                    seq_len,
                )?;
            }
        }

        ops.dense.add_scaled_bf16(
            &mut batch,
            scratch.h.slice(0, h_bytes)?,
            scratch.proj_out.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            1.0,
            h_elems,
        )?;
        if cfg.norm_placement == EncoderNormPlacement::PostNorm {
            ops.apply_norm(
                &mut batch,
                &lw.mlp_norm,
                scratch.h.slice(0, h_bytes)?,
                scratch.h.slice(0, h_bytes)?,
                seq_len,
                h,
                is_rms,
                norm_eps,
            )?;
        }
    }

    if let Some(ref final_norm) = weights.final_norm {
        ops.apply_norm(
            &mut batch,
            final_norm,
            scratch.h.slice(0, h_bytes)?,
            scratch.h.slice(0, h_bytes)?,
            seq_len,
            h,
            is_rms,
            norm_eps,
        )?;
    }

    batch.commit_and_wait()?;

    let mut raw_bytes = vec![0_u8; h_bytes];
    dev.read_device_bytes_at(&scratch.h, 0, &mut raw_bytes)?;
    Ok(bf16_bytes_to_f32(&raw_bytes))
}

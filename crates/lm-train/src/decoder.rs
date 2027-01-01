//! Unified single-source-of-truth dense Causal LM decoder layer forward encoder shared across
//! LoRA training (`lora.rs`), KV-cached inference (`infer.rs`), GRPO rollouts (`sampler.rs`),
//! truncated-depth Model Router (`recipes/router.rs`), and Context Cartridge
//! (`recipes/cartridge.rs`).
//!
//! Supporting a new dense architecture feature (GeGLU, QK-norm, 4-norm Gemma 2/3, attention
//! scaling, etc.) only requires updating this single module.
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{SdpaFwdParams, SdpaVarlenParams};

use crate::{
    error::{LmTrainError, Result},
    fp8_delayed::{Fp8ProjKind, LayerFp8Forward},
    lora::{PackedSeq, RopeCache},
    model::{CausalDecoderLayer, CausalLmModel, LinearWeight},
};

/// One borrowed BF16 LoRA projection pair `(A [r, in], B [out, r])`.
pub(crate) struct LoraProjRef<'a, B: Backend> {
    pub a_bf16: &'a B::Buffer,
    pub b_bf16: &'a B::Buffer,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

/// Optional borrowed LoRA weights + scratch buffers for one decoder layer forward pass.
pub(crate) struct LayerLoraAdd<'a, B: Backend> {
    pub q: Option<LoraProjRef<'a, B>>,
    pub k: Option<LoraProjRef<'a, B>>,
    pub v: Option<LoraProjRef<'a, B>>,
    pub o: Option<LoraProjRef<'a, B>>,
    pub gate: Option<LoraProjRef<'a, B>>,
    pub up: Option<LoraProjRef<'a, B>>,
    pub down: Option<LoraProjRef<'a, B>>,
    pub scale: f32,
    pub lora_u: &'a B::Buffer,
    pub lora_delta: &'a B::Buffer,
}

/// Borrowed GPU scratch buffers for one dense decoder layer forward pass.
pub(crate) struct DecoderLayerBuffers<'a, B: Backend> {
    pub x_norm: &'a B::Buffer,
    pub q_raw: &'a B::Buffer,
    pub q_normed: &'a B::Buffer,
    pub q_rot: &'a B::Buffer,
    pub k_raw: &'a B::Buffer,
    pub k_normed: &'a B::Buffer,
    pub k_rot: &'a B::Buffer,
    pub v: &'a B::Buffer,
    pub attn_out: &'a B::Buffer,
    pub lse: &'a B::Buffer,
    pub o_out: &'a B::Buffer,
    pub h_mid: &'a B::Buffer,
    pub mlp_norm: &'a B::Buffer,
    pub gate: &'a B::Buffer,
    pub up: &'a B::Buffer,
    pub mlp_act: &'a B::Buffer,
    pub down_out: &'a B::Buffer,
    /// Temporary `[S, D]` scratch for optional Gemma 2/3 `post_feedforward_layernorm` output.
    pub post_ffn_tmp: &'a B::Buffer,
    /// Optional reusable BF16 weight scratch (`<= 192 MiB`) for SM80+ CUDA Q4/Q8 streaming
    /// dequant -> `cuBLASLt` Tensor Core GEMM (`clade:DES-574`).
    pub dequant_w_scratch: Option<&'a B::Buffer>,
}

/// Attention execution mode for one decoder layer forward pass.
pub(crate) enum LayerAttnMode<'a, B: Backend> {
    /// Block-diagonal packed causal SDPA over `segs` (router, cartridge, multimodal).
    Packed { segs: &'a [PackedSeq] },
    /// Single-launch varlen `cu_seqlens` causal SDPA (training forward & backward with fixed-bucket
    /// whole-step CUDA Graph support).
    PackedVarlen {
        cu_seqlens: B::View<'a>,
        num_seqs: usize,
        max_seqlen: usize,
    },
    /// Incremental KV-cache causal SDPA (inference engine & GRPO rollouts).
    KvCache {
        k_cache: &'a B::Buffer,
        v_cache: &'a B::Buffer,
        pos_offset: usize,
        kv_len: usize,
    },
}

/// Encodes `dst[m, out] += scale * (x[m, in] @ A^T @ B^T)`.
///
/// On SM80+ CUDA, fuses the second projection directly into `dst` via `cuBLASLt`
/// `alpha = scale, beta = 1.0` (`clade:DES-574`), eliminating the intermediate `lora_delta` write
/// and separate `add_scaled_bf16` pass. Falls back to `lora_delta + add_scaled_bf16` on Metal/CPU
/// or unaligned/single-token shapes.
pub(crate) fn encode_lora_proj_add<B: Backend>(
    model: &CausalLmModel<B>,
    batch: &mut B::Batch,
    x: B::View<'_>,
    proj: &LoraProjRef<'_, B>,
    dst: B::View<'_>,
    la: &LayerLoraAdd<'_, B>,
    m: usize,
) -> Result<()> {
    let ops = &model.ops;
    let is_cuda = model.is_cuda;
    let dummy = model.dummy_bias.view();
    ops.bf16_gemm_nt(
        batch,
        x,
        proj.a_bf16.view(),
        None,
        B::reborrow(dummy),
        la.lora_u.view(),
        m,
        proj.rank,
        proj.in_dim,
        is_cuda,
    )?;
    batch.barrier()?;
    if ops.bf16_gemm_nt_accum(
        batch,
        la.lora_u.view(),
        proj.b_bf16.view(),
        B::reborrow(dst),
        m,
        proj.out_dim,
        proj.rank,
        la.scale,
        1.0,
        is_cuda,
    )? {
        batch.barrier()?;
        return Ok(());
    }
    let need_delta_bytes = m.saturating_mul(proj.out_dim).saturating_mul(2);
    if la.lora_delta.len_bytes() < need_delta_bytes {
        return Err(LmTrainError::Config(format!(
            "LoRA fallback scratch `lora_delta` too small: have {} bytes, need {} bytes (m={m}, \
             out_dim={}, rank={})",
            la.lora_delta.len_bytes(),
            need_delta_bytes,
            proj.out_dim,
            proj.rank
        )));
    }
    ops.bf16_gemm_nt(
        batch,
        la.lora_u.view(),
        proj.b_bf16.view(),
        None,
        dummy,
        la.lora_delta.view(),
        m,
        proj.out_dim,
        proj.rank,
        is_cuda,
    )?;
    batch.barrier()?;
    ops.add_scaled_bf16(
        batch,
        B::reborrow(dst),
        la.lora_delta.view(),
        dst,
        la.scale,
        m * proj.out_dim,
    )?;
    batch.barrier()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_proj_forward<'a, B: Backend>(
    model: &CausalLmModel<B>,
    batch: &mut B::Batch,
    fp8: Option<&LayerFp8Forward<'_, B>>,
    kind: Fp8ProjKind,
    weight: &LinearWeight<B>,
    x: B::View<'_>,
    bias: Option<B::View<'a>>,
    dummy_bias: B::View<'a>,
    out: B::View<'_>,
    dequant_w_scratch: Option<B::View<'_>>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if let Some(fp8_ctx) = fp8 {
        fp8_ctx.encode_forward_proj(
            &model.ops,
            batch,
            kind,
            weight,
            x,
            bias,
            dummy_bias,
            out,
            dequant_w_scratch,
            m,
            n,
            k,
            model.is_cuda,
        )
    } else {
        weight.forward_with_scratch(
            &model.ops,
            batch,
            x,
            bias,
            dummy_bias,
            out,
            dequant_w_scratch,
            m,
            n,
            k,
            model.is_cuda,
        )
    }
}

/// Encodes one complete dense Causal LM decoder layer forward pass (`qwen2`, `qwen3`, `llama`,
/// `mistral`, `gemma`, `gemma2`, `gemma3`).
///
/// When `h_out` is `None` (during activation recomputation in backward), `down_proj` and the final
/// residual add are automatically elided unless `layer.post_feedforward_layernorm` is present and
/// requires pre-norm `down_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_decoder_layer_forward<B: Backend>(
    model: &CausalLmModel<B>,
    layer: &CausalDecoderLayer<B>,
    rope: &RopeCache<B>,
    bufs: &DecoderLayerBuffers<'_, B>,
    lora: Option<&LayerLoraAdd<'_, B>>,
    attn_mode: LayerAttnMode<'_, B>,
    batch: &mut B::Batch,
    h_in: B::View<'_>,
    h_out: Option<B::View<'_>>,
    pos_ids: B::View<'_>,
    s: usize,
) -> Result<()> {
    encode_decoder_layer_forward_with_fp8(
        model, layer, rope, bufs, lora, None, attn_mode, batch, h_in, h_out, pos_ids, s,
    )
}

/// Encodes one dense Causal LM decoder layer forward pass with optional Delayed-Scaling FP8
/// dispatch on the 7 linear projections (`q/k/v/o/gate/up/down`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]
pub(crate) fn encode_decoder_layer_forward_with_fp8<B: Backend>(
    model: &CausalLmModel<B>,
    layer: &CausalDecoderLayer<B>,
    rope: &RopeCache<B>,
    bufs: &DecoderLayerBuffers<'_, B>,
    lora: Option<&LayerLoraAdd<'_, B>>,
    fp8: Option<&LayerFp8Forward<'_, B>>,
    attn_mode: LayerAttnMode<'_, B>,
    batch: &mut B::Batch,
    h_in: B::View<'_>,
    h_out: Option<B::View<'_>>,
    pos_ids: B::View<'_>,
    s: usize,
) -> Result<()> {
    let cfg = &model.config;
    let ops = &model.ops;
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let dummy = model.dummy_bias.view();
    let dq_scratch = bufs.dequant_w_scratch.map(DeviceBuffer::view);

    // 1. Pre-attention RMSNorm
    ops.rmsnorm_bf16(
        batch,
        B::reborrow(h_in),
        layer.input_layernorm.view(),
        bufs.x_norm.view(),
        s,
        d,
        cfg.rms_norm_eps,
    )?;
    batch.barrier()?;

    // 2. Q / K / V projections + optional LoRA
    encode_proj_forward(
        model,
        batch,
        fp8,
        Fp8ProjKind::Q,
        &layer.q_proj,
        bufs.x_norm.view(),
        layer.q_bias.as_ref().map(DeviceBuffer::view),
        B::reborrow(dummy),
        bufs.q_raw.view(),
        dq_scratch.map(B::reborrow),
        s,
        q_dim,
        d,
    )?;
    encode_proj_forward(
        model,
        batch,
        fp8,
        Fp8ProjKind::K,
        &layer.k_proj,
        bufs.x_norm.view(),
        layer.k_bias.as_ref().map(DeviceBuffer::view),
        B::reborrow(dummy),
        bufs.k_raw.view(),
        dq_scratch.map(B::reborrow),
        s,
        kv_dim,
        d,
    )?;
    encode_proj_forward(
        model,
        batch,
        fp8,
        Fp8ProjKind::V,
        &layer.v_proj,
        bufs.x_norm.view(),
        layer.v_bias.as_ref().map(DeviceBuffer::view),
        B::reborrow(dummy),
        bufs.v.view(),
        dq_scratch.map(B::reborrow),
        s,
        kv_dim,
        d,
    )?;
    batch.barrier()?;

    if let Some(la) = lora {
        if let Some(ref p) = la.q {
            encode_lora_proj_add(
                model,
                batch,
                bufs.x_norm.view(),
                p,
                bufs.q_raw.view(),
                la,
                s,
            )?;
        }
        if let Some(ref p) = la.k {
            encode_lora_proj_add(
                model,
                batch,
                bufs.x_norm.view(),
                p,
                bufs.k_raw.view(),
                la,
                s,
            )?;
        }
        if let Some(ref p) = la.v {
            encode_lora_proj_add(model, batch, bufs.x_norm.view(), p, bufs.v.view(), la, s)?;
        }
    }

    // 3. Optional per-head QK RMSNorm (Qwen3 / Gemma 3)
    let q_for_rope = if let Some(ref qn) = layer.q_norm {
        ops.rmsnorm_bf16(
            batch,
            bufs.q_raw.view(),
            qn.view(),
            bufs.q_normed.view(),
            s * cfg.num_attention_heads,
            cfg.head_dim,
            cfg.rms_norm_eps,
        )?;
        bufs.q_normed.view()
    } else {
        bufs.q_raw.view()
    };
    let k_for_rope = if let Some(ref kn) = layer.k_norm {
        ops.rmsnorm_bf16(
            batch,
            bufs.k_raw.view(),
            kn.view(),
            bufs.k_normed.view(),
            s * cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.rms_norm_eps,
        )?;
        bufs.k_normed.view()
    } else {
        bufs.k_raw.view()
    };
    if layer.q_norm.is_some() || layer.k_norm.is_some() {
        batch.barrier()?;
    }

    // 4. RoPE forward
    ops.rope_fwd_bf16(
        batch,
        q_for_rope,
        B::reborrow(pos_ids),
        rope.cos.view(),
        rope.sin.view(),
        bufs.q_rot.view(),
        s,
        cfg.num_attention_heads,
        cfg.head_dim,
    )?;
    ops.rope_fwd_bf16(
        batch,
        k_for_rope,
        pos_ids,
        rope.cos.view(),
        rope.sin.view(),
        bufs.k_rot.view(),
        s,
        cfg.num_key_value_heads,
        cfg.head_dim,
    )?;
    batch.barrier()?;

    // 5. Causal GQA SDPA (packed block-diagonal or incremental KV-cache)
    let n_heads = cfg.num_attention_heads;
    match attn_mode {
        LayerAttnMode::Packed { segs } => {
            for seg in segs {
                let sdpa_p = SdpaFwdParams {
                    q_len: seg.len as u32,
                    kv_len: seg.len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: cfg.num_key_value_heads as u32,
                    head_dim: cfg.head_dim as u32,
                    q_pos_offset: 0,
                    scale: cfg.attn_scale(),
                    _pad: 0,
                };
                ops.sdpa_fwd_causal_bf16(
                    batch,
                    bufs.q_rot
                        .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                    bufs.k_rot
                        .slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                    bufs.v
                        .slice(seg.offset * kv_dim * 2, seg.len * kv_dim * 2)?,
                    bufs.attn_out
                        .slice(seg.offset * q_dim * 2, seg.len * q_dim * 2)?,
                    bufs.lse
                        .slice(seg.offset * n_heads * 4, seg.len * n_heads * 4)?,
                    &sdpa_p,
                )?;
            }
            batch.barrier()?;
        }
        LayerAttnMode::PackedVarlen {
            cu_seqlens,
            num_seqs,
            max_seqlen,
        } => {
            let vp = SdpaVarlenParams {
                total_tokens: s as u32,
                n_heads: n_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                num_seqs: num_seqs as u32,
                max_seqlen: max_seqlen as u32,
                scale: cfg.attn_scale(),
                accumulate_kv: 0,
            };
            ops.sdpa_fwd_causal_varlen_bf16(
                batch,
                bufs.q_rot.view(),
                bufs.k_rot.view(),
                bufs.v.view(),
                cu_seqlens,
                bufs.attn_out.view(),
                bufs.lse.view(),
                &vp,
            )?;
            batch.barrier()?;
        }
        LayerAttnMode::KvCache {
            k_cache,
            v_cache,
            pos_offset,
            kv_len,
        } => {
            ops.copy_rows_bf16(
                batch,
                bufs.k_rot.view(),
                k_cache.view(),
                s,
                kv_dim,
                0,
                pos_offset,
            )?;
            ops.copy_rows_bf16(
                batch,
                bufs.v.view(),
                v_cache.view(),
                s,
                kv_dim,
                0,
                pos_offset,
            )?;
            batch.barrier()?;

            let sdpa_p = SdpaFwdParams {
                q_len: s as u32,
                kv_len: kv_len as u32,
                n_heads: n_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                q_pos_offset: pos_offset as u32,
                scale: cfg.attn_scale(),
                _pad: 0,
            };
            ops.sdpa_fwd_causal_bf16(
                batch,
                bufs.q_rot.view(),
                k_cache.view(),
                v_cache.view(),
                bufs.attn_out.view(),
                bufs.lse.view(),
                &sdpa_p,
            )?;
            batch.barrier()?;
        }
    }

    // 6. O-proj + optional LoRA + optional post-attention RMSNorm (Gemma 2/3) + residual add
    encode_proj_forward(
        model,
        batch,
        fp8,
        Fp8ProjKind::O,
        &layer.o_proj,
        bufs.attn_out.view(),
        None,
        B::reborrow(dummy),
        bufs.o_out.view(),
        dq_scratch.map(B::reborrow),
        s,
        d,
        q_dim,
    )?;
    batch.barrier()?;
    if let Some(la) = lora
        && let Some(ref p) = la.o
    {
        encode_lora_proj_add(
            model,
            batch,
            bufs.attn_out.view(),
            p,
            bufs.o_out.view(),
            la,
            s,
        )?;
    }
    let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
        ops.rmsnorm_bf16(
            batch,
            bufs.o_out.view(),
            post_attn.view(),
            bufs.mlp_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        bufs.mlp_norm.view()
    } else {
        bufs.o_out.view()
    };
    ops.add_scaled_bf16(batch, h_in, o_post, bufs.h_mid.view(), 1.0, s * d)?;
    batch.barrier()?;

    encode_decoder_mlp_forward_with_fp8(model, layer, bufs, lora, fp8, batch, h_out, s)
}

/// Encodes ONLY the MLP half of one dense decoder layer forward pass (`post_attention_layernorm`
/// -> `gate/up` + optional LoRA -> SwiGLU/GeGLU -> optional `down_proj` + residual add) starting
/// from `bufs.h_mid`. Used by `CheckpointingMode::Selective` backward to skip attention recompute.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_decoder_mlp_forward<B: Backend>(
    model: &CausalLmModel<B>,
    layer: &CausalDecoderLayer<B>,
    bufs: &DecoderLayerBuffers<'_, B>,
    lora: Option<&LayerLoraAdd<'_, B>>,
    batch: &mut B::Batch,
    h_out: Option<B::View<'_>>,
    s: usize,
) -> Result<()> {
    encode_decoder_mlp_forward_with_fp8(model, layer, bufs, lora, None, batch, h_out, s)
}

/// Encodes ONLY the MLP half of one dense decoder layer forward pass with optional Delayed-Scaling
/// FP8 dispatch on `gate_proj`, `up_proj`, and `down_proj`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_decoder_mlp_forward_with_fp8<B: Backend>(
    model: &CausalLmModel<B>,
    layer: &CausalDecoderLayer<B>,
    bufs: &DecoderLayerBuffers<'_, B>,
    lora: Option<&LayerLoraAdd<'_, B>>,
    fp8: Option<&LayerFp8Forward<'_, B>>,
    batch: &mut B::Batch,
    h_out: Option<B::View<'_>>,
    s: usize,
) -> Result<()> {
    let cfg = &model.config;
    let ops = &model.ops;
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let dummy = model.dummy_bias.view();
    let dq_scratch = bufs.dequant_w_scratch.map(DeviceBuffer::view);

    // 7. Pre-MLP RMSNorm
    ops.rmsnorm_bf16(
        batch,
        bufs.h_mid.view(),
        layer.post_attention_layernorm.view(),
        bufs.mlp_norm.view(),
        s,
        d,
        cfg.rms_norm_eps,
    )?;
    batch.barrier()?;

    // 8. Gate + Up projections + optional LoRA + SwiGLU / GeGLU
    encode_proj_forward(
        model,
        batch,
        fp8,
        Fp8ProjKind::Gate,
        &layer.gate_proj,
        bufs.mlp_norm.view(),
        None,
        B::reborrow(dummy),
        bufs.gate.view(),
        dq_scratch.map(B::reborrow),
        s,
        inter,
        d,
    )?;
    encode_proj_forward(
        model,
        batch,
        fp8,
        Fp8ProjKind::Up,
        &layer.up_proj,
        bufs.mlp_norm.view(),
        None,
        B::reborrow(dummy),
        bufs.up.view(),
        dq_scratch.map(B::reborrow),
        s,
        inter,
        d,
    )?;
    batch.barrier()?;
    if let Some(la) = lora {
        if let Some(ref p) = la.gate {
            encode_lora_proj_add(
                model,
                batch,
                bufs.mlp_norm.view(),
                p,
                bufs.gate.view(),
                la,
                s,
            )?;
        }
        if let Some(ref p) = la.up {
            encode_lora_proj_add(model, batch, bufs.mlp_norm.view(), p, bufs.up.view(), la, s)?;
        }
    }
    if cfg.use_geglu() {
        ops.geglu_bf16(
            batch,
            bufs.gate.view(),
            bufs.up.view(),
            bufs.mlp_act.view(),
            s * inter,
        )?;
    } else {
        ops.swiglu_bf16(
            batch,
            bufs.gate.view(),
            bufs.up.view(),
            bufs.mlp_act.view(),
            s * inter,
        )?;
    }
    batch.barrier()?;

    // 9. Down projection + optional LoRA + optional post-FFN RMSNorm (Gemma 2/3) + residual add
    if h_out.is_some() || layer.post_feedforward_layernorm.is_some() {
        encode_proj_forward(
            model,
            batch,
            fp8,
            Fp8ProjKind::Down,
            &layer.down_proj,
            bufs.mlp_act.view(),
            None,
            dummy,
            bufs.down_out.view(),
            dq_scratch,
            s,
            d,
            inter,
        )?;
        batch.barrier()?;
        if let Some(la) = lora
            && let Some(ref p) = la.down
        {
            encode_lora_proj_add(
                model,
                batch,
                bufs.mlp_act.view(),
                p,
                bufs.down_out.view(),
                la,
                s,
            )?;
        }
        if let Some(h_out) = h_out {
            let down_post = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                ops.rmsnorm_bf16(
                    batch,
                    bufs.down_out.view(),
                    post_ffn.view(),
                    bufs.post_ffn_tmp.view(),
                    s,
                    d,
                    cfg.rms_norm_eps,
                )?;
                batch.barrier()?;
                bufs.post_ffn_tmp.view()
            } else {
                bufs.down_out.view()
            };
            ops.add_scaled_bf16(batch, bufs.h_mid.view(), down_post, h_out, 1.0, s * d)?;
            batch.barrier()?;
        }
    }
    Ok(())
}

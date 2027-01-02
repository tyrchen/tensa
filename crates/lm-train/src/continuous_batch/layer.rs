//! Paged decoder layer forward encoder supporting fused Q/K RMSNorm + RoPE + KV scatter,
//! fused residual + RMSNorm, Cold FA2 / Varlen FA2 prefill, Warm SM80+ Tensor Core Paged FA2
//! prefill, Split-KV FlashDecoding, and FP8 KV cache (`clade:RFC-172`, `clade:RES-312`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{
    PAGED_KV_BLOCK_SIZE, PagedGqaDecodeParams, PagedGqaPrefillParams, PagedKvScatterParams,
    PagedQkvNormRopeScatterParams, SdpaFwdParams, SdpaVarlenParams, SharedPagedInferOps,
    SharedTrainOps, recommended_splitkv_splits,
};

use super::{
    fused_weights::FusedLayerWeights, staging::LayerAttentionMode, workspace::BatchWorkspace,
};
use crate::{
    config::CausalLmConfig,
    decoder::{LayerLoraAdd, encode_lora_proj_add},
    error::{LmTrainError, Result},
    lora::RopeCache,
    model::{CausalDecoderLayer, CausalLmModel},
    paged_kv::{KvCacheDType, PagedKvCache},
};

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]
pub(super) fn encode_paged_decoder_layer<B: Backend>(
    model: &CausalLmModel<B>,
    paged_ops: &SharedPagedInferOps<B>,
    layer: &CausalDecoderLayer<B>,
    fused_layer: Option<&FusedLayerWeights<B>>,
    rope: &RopeCache<B>,
    kv_cache: &PagedKvCache<B>,
    ws: &BatchWorkspace<B>,
    lora: Option<&LayerLoraAdd<'_, B>>,
    layer_idx: usize,
    batch: &mut B::Batch,
    h_in: B::View<'_>,
    h_out: B::View<'_>,
    pos_ids: B::View<'_>,
    slot_mapping: B::View<'_>,
    block_tables: B::View<'_>,
    query_seq_idx: B::View<'_>,
    query_kv_len: B::View<'_>,
    s: usize,
    x_norm_ready: bool,
    next_norm: Option<(B::View<'_>, B::View<'_>)>,
    attn_mode: LayerAttentionMode<'_>,
) -> Result<()> {
    let cfg = &model.config;
    let ops = &model.ops;
    let d = cfg.hidden_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let inter = cfg.intermediate_size;
    let is_cuda = model.is_cuda;
    let dummy = model.dummy_bias.view();
    let dq = ws.dequant_w_scratch.as_ref().map(DeviceBuffer::view);

    // 1. Pre-attention RMSNorm (skipped when fused into the previous layer's residual add)
    if !x_norm_ready {
        ops.rmsnorm_bf16(
            batch,
            B::reborrow(h_in),
            layer.input_layernorm.view(),
            ws.x_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
    }

    // 2–5. QKV Projections + Optional QK-norm + RoPE + KV Scatter + Attention
    let scatter_p = PagedKvScatterParams {
        num_tokens: s as u32,
        n_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        block_size: PAGED_KV_BLOCK_SIZE as u32,
    };
    let attn_p = PagedGqaDecodeParams {
        num_queries: s as u32,
        n_heads: cfg.num_attention_heads as u32,
        n_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        max_blocks_per_seq: ws.max_blocks_per_seq as u32,
        block_size: PAGED_KV_BLOCK_SIZE as u32,
        scale: cfg.attn_scale(),
        _pad: 0,
    };

    let use_fused_qkv = lora.is_none()
        && fused_layer.and_then(|f| f.qkv_w.as_ref()).is_some()
        && ws.qkv_raw.is_some()
        && match kv_cache.kv_dtype() {
            KvCacheDType::Bf16 => paged_ops.has_fused_qkv_packed_norm_rope_scatter_bf16(),
            KvCacheDType::Fp8E4M3 => paged_ops.has_fused_qkv_packed_norm_rope_scatter_fp8(),
        };

    if use_fused_qkv
        && let (Some(qkv_w), Some(qkv_raw)) = (
            fused_layer.and_then(|f| f.qkv_w.as_ref()),
            ws.qkv_raw.as_ref(),
        )
    {
        let qkv_dim = q_dim + kv_dim * 2;
        let qkv_bias = fused_layer
            .and_then(|f| f.qkv_bias.as_ref())
            .map(DeviceBuffer::view);
        ops.bf16_gemm_nt(
            batch,
            ws.x_norm.view(),
            qkv_w.view(),
            qkv_bias,
            B::reborrow(dummy),
            qkv_raw.view(),
            s,
            qkv_dim,
            d,
            is_cuda,
        )?;
        batch.barrier()?;
        let qn_w = layer
            .q_norm
            .as_ref()
            .map_or_else(|| B::reborrow(dummy), DeviceBuffer::view);
        let kn_w = layer
            .k_norm
            .as_ref()
            .map_or_else(|| B::reborrow(dummy), DeviceBuffer::view);
        let fused_qkv_params = PagedQkvNormRopeScatterParams {
            num_tokens: s as u32,
            n_heads: cfg.num_attention_heads as u32,
            n_kv_heads: cfg.num_key_value_heads as u32,
            head_dim: cfg.head_dim as u32,
            block_size: PAGED_KV_BLOCK_SIZE as u32,
            has_q_norm: u32::from(layer.q_norm.is_some()),
            has_k_norm: u32::from(layer.k_norm.is_some()),
            write_k_rot: u32::from(attn_mode.needs_contiguous_k_rot()),
            eps: cfg.rms_norm_eps,
            _pad: 0,
        };
        match kv_cache.kv_dtype() {
            KvCacheDType::Bf16 => {
                paged_ops.paged_qkv_packed_norm_rope_scatter_bf16(
                    batch,
                    qkv_raw.view(),
                    qn_w,
                    kn_w,
                    pos_ids,
                    rope.cos.view(),
                    rope.sin.view(),
                    slot_mapping,
                    ws.q_rot.view(),
                    ws.k_rot.view(),
                    ws.v_tmp.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    fused_qkv_params,
                )?;
                batch.barrier()?;
                encode_bf16_attention(
                    ops,
                    paged_ops,
                    kv_cache,
                    ws,
                    cfg,
                    layer_idx,
                    batch,
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    s,
                    attn_p,
                    attn_mode,
                )?;
            }
            KvCacheDType::Fp8E4M3 => {
                let ks = kv_cache
                    .k_scales(layer_idx)
                    .ok_or_else(|| LmTrainError::Config("missing FP8 k_scales".to_owned()))?;
                let vs = kv_cache
                    .v_scales(layer_idx)
                    .ok_or_else(|| LmTrainError::Config("missing FP8 v_scales".to_owned()))?;
                paged_ops.paged_qkv_packed_norm_rope_scatter_fp8(
                    batch,
                    qkv_raw.view(),
                    qn_w,
                    kn_w,
                    pos_ids,
                    rope.cos.view(),
                    rope.sin.view(),
                    slot_mapping,
                    ws.q_rot.view(),
                    ws.k_rot.view(),
                    ws.v_tmp.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    ks.view(),
                    vs.view(),
                    fused_qkv_params,
                )?;
                batch.barrier()?;
                encode_fp8_attention(
                    ops,
                    paged_ops,
                    kv_cache,
                    ws,
                    cfg,
                    layer_idx,
                    ks,
                    vs,
                    batch,
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    s,
                    attn_p,
                    attn_mode,
                )?;
            }
        }
        batch.barrier()?;
    } else {
        layer.q_proj.forward_with_scratch(
            ops,
            batch,
            ws.x_norm.view(),
            layer.q_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            ws.q_raw.view(),
            dq.map(B::reborrow),
            s,
            q_dim,
            d,
            is_cuda,
        )?;
        layer.k_proj.forward_with_scratch(
            ops,
            batch,
            ws.x_norm.view(),
            layer.k_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            ws.k_raw.view(),
            dq.map(B::reborrow),
            s,
            kv_dim,
            d,
            is_cuda,
        )?;
        layer.v_proj.forward_with_scratch(
            ops,
            batch,
            ws.x_norm.view(),
            layer.v_bias.as_ref().map(DeviceBuffer::view),
            B::reborrow(dummy),
            ws.v_tmp.view(),
            dq.map(B::reborrow),
            s,
            kv_dim,
            d,
            is_cuda,
        )?;
        batch.barrier()?;
        if let Some(la) = lora {
            if let Some(ref p) = la.q {
                encode_lora_proj_add(model, batch, ws.x_norm.view(), p, ws.q_raw.view(), la, s)?;
            }
            if let Some(ref p) = la.k {
                encode_lora_proj_add(model, batch, ws.x_norm.view(), p, ws.k_raw.view(), la, s)?;
            }
            if let Some(ref p) = la.v {
                encode_lora_proj_add(model, batch, ws.x_norm.view(), p, ws.v_tmp.view(), la, s)?;
            }
        }

        match kv_cache.kv_dtype() {
            KvCacheDType::Bf16 => {
                if paged_ops.has_fused_qkv_norm_rope_scatter_bf16() {
                    let qn_w = layer
                        .q_norm
                        .as_ref()
                        .map_or_else(|| B::reborrow(dummy), DeviceBuffer::view);
                    let kn_w = layer
                        .k_norm
                        .as_ref()
                        .map_or_else(|| B::reborrow(dummy), DeviceBuffer::view);
                    paged_ops.paged_qkv_norm_rope_scatter_bf16(
                        batch,
                        ws.q_raw.view(),
                        ws.k_raw.view(),
                        ws.v_tmp.view(),
                        qn_w,
                        kn_w,
                        pos_ids,
                        rope.cos.view(),
                        rope.sin.view(),
                        slot_mapping,
                        ws.q_rot.view(),
                        ws.k_rot.view(),
                        kv_cache.k_pool(layer_idx).view(),
                        kv_cache.v_pool(layer_idx).view(),
                        PagedQkvNormRopeScatterParams {
                            num_tokens: s as u32,
                            n_heads: cfg.num_attention_heads as u32,
                            n_kv_heads: cfg.num_key_value_heads as u32,
                            head_dim: cfg.head_dim as u32,
                            block_size: PAGED_KV_BLOCK_SIZE as u32,
                            has_q_norm: u32::from(layer.q_norm.is_some()),
                            has_k_norm: u32::from(layer.k_norm.is_some()),
                            write_k_rot: u32::from(attn_mode.needs_contiguous_k_rot()),
                            eps: cfg.rms_norm_eps,
                            _pad: 0,
                        },
                    )?;
                    batch.barrier()?;
                } else {
                    encode_unfused_qk_norm_rope(ops, layer, rope, ws, cfg, batch, pos_ids, s)?;
                    paged_ops.paged_kv_scatter_bf16(
                        batch,
                        ws.k_rot.view(),
                        ws.v_tmp.view(),
                        slot_mapping,
                        kv_cache.k_pool(layer_idx).view(),
                        kv_cache.v_pool(layer_idx).view(),
                        scatter_p,
                    )?;
                    batch.barrier()?;
                }

                encode_bf16_attention(
                    ops,
                    paged_ops,
                    kv_cache,
                    ws,
                    cfg,
                    layer_idx,
                    batch,
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    s,
                    attn_p,
                    attn_mode,
                )?;
                batch.barrier()?;
            }
            KvCacheDType::Fp8E4M3 => {
                encode_unfused_qk_norm_rope(ops, layer, rope, ws, cfg, batch, pos_ids, s)?;
                let ks = kv_cache
                    .k_scales(layer_idx)
                    .ok_or_else(|| LmTrainError::Config("missing FP8 k_scales".to_owned()))?;
                let vs = kv_cache
                    .v_scales(layer_idx)
                    .ok_or_else(|| LmTrainError::Config("missing FP8 v_scales".to_owned()))?;
                paged_ops.paged_kv_scatter_fp8(
                    batch,
                    ws.k_rot.view(),
                    ws.v_tmp.view(),
                    slot_mapping,
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    ks.view(),
                    vs.view(),
                    scatter_p,
                )?;
                batch.barrier()?;
                encode_fp8_attention(
                    ops,
                    paged_ops,
                    kv_cache,
                    ws,
                    cfg,
                    layer_idx,
                    ks,
                    vs,
                    batch,
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    s,
                    attn_p,
                    attn_mode,
                )?;
                batch.barrier()?;
            }
        }
    }

    // 6–7. O-proj + optional Gemma 2/3 post-attention RMSNorm + fused residual add & pre-MLP norm
    layer.o_proj.forward_with_scratch(
        ops,
        batch,
        ws.attn_out.view(),
        None,
        B::reborrow(dummy),
        ws.o_out.view(),
        dq.map(B::reborrow),
        s,
        d,
        q_dim,
        is_cuda,
    )?;
    batch.barrier()?;
    if let Some(la) = lora
        && let Some(ref p) = la.o
    {
        encode_lora_proj_add(model, batch, ws.attn_out.view(), p, ws.o_out.view(), la, s)?;
    }
    let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
        ops.rmsnorm_bf16(
            batch,
            ws.o_out.view(),
            post_attn.view(),
            ws.x_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ws.x_norm.view()
    } else {
        ws.o_out.view()
    };
    ops.add_rmsnorm_bf16(
        batch,
        h_in,
        o_post,
        layer.post_attention_layernorm.view(),
        ws.h_mid.view(),
        ws.mlp_norm.view(),
        1.0,
        s,
        d,
        cfg.rms_norm_eps,
    )?;
    batch.barrier()?;

    // 8. Gate + Up projections + SwiGLU / GeGLU
    if lora.is_none()
        && !cfg.use_geglu()
        && let (Some(gu_w), Some(gu_buf)) = (
            fused_layer.and_then(|f| f.gate_up_w.as_ref()),
            ws.gate_up.as_ref(),
        )
    {
        ops.bf16_gemm_nt(
            batch,
            ws.mlp_norm.view(),
            gu_w.view(),
            None,
            B::reborrow(dummy),
            gu_buf.view(),
            s,
            inter * 2,
            d,
            is_cuda,
        )?;
        batch.barrier()?;
        ops.swiglu_split_bf16(batch, gu_buf.view(), ws.mlp_act.view(), s, inter)?;
        batch.barrier()?;
    } else {
        layer.gate_proj.forward_with_scratch(
            ops,
            batch,
            ws.mlp_norm.view(),
            None,
            B::reborrow(dummy),
            ws.gate.view(),
            dq.map(B::reborrow),
            s,
            inter,
            d,
            is_cuda,
        )?;
        layer.up_proj.forward_with_scratch(
            ops,
            batch,
            ws.mlp_norm.view(),
            None,
            B::reborrow(dummy),
            ws.up.view(),
            dq.map(B::reborrow),
            s,
            inter,
            d,
            is_cuda,
        )?;
        batch.barrier()?;
        if let Some(la) = lora {
            if let Some(ref p) = la.gate {
                encode_lora_proj_add(model, batch, ws.mlp_norm.view(), p, ws.gate.view(), la, s)?;
            }
            if let Some(ref p) = la.up {
                encode_lora_proj_add(model, batch, ws.mlp_norm.view(), p, ws.up.view(), la, s)?;
            }
        }
        if cfg.use_geglu() {
            ops.geglu_bf16(
                batch,
                ws.gate.view(),
                ws.up.view(),
                ws.mlp_act.view(),
                s * inter,
            )?;
        } else {
            ops.swiglu_bf16(
                batch,
                ws.gate.view(),
                ws.up.view(),
                ws.mlp_act.view(),
                s * inter,
            )?;
        }
        batch.barrier()?;
    }

    // 9. Down projection + optional Gemma 2/3 post-FFN RMSNorm + residual add (+ fused next norm)
    layer.down_proj.forward_with_scratch(
        ops,
        batch,
        ws.mlp_act.view(),
        None,
        dummy,
        ws.down_out.view(),
        dq,
        s,
        d,
        inter,
        is_cuda,
    )?;
    batch.barrier()?;
    if let Some(la) = lora
        && let Some(ref p) = la.down
    {
        encode_lora_proj_add(
            model,
            batch,
            ws.mlp_act.view(),
            p,
            ws.down_out.view(),
            la,
            s,
        )?;
    }
    let down_post = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
        ops.rmsnorm_bf16(
            batch,
            ws.down_out.view(),
            post_ffn.view(),
            ws.mlp_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ws.mlp_norm.view()
    } else {
        ws.down_out.view()
    };
    if let Some((next_norm_w, next_norm_out)) = next_norm {
        ops.add_rmsnorm_bf16(
            batch,
            ws.h_mid.view(),
            down_post,
            next_norm_w,
            h_out,
            next_norm_out,
            1.0,
            s,
            d,
            cfg.rms_norm_eps,
        )?;
    } else {
        ops.add_scaled_bf16(batch, ws.h_mid.view(), down_post, h_out, 1.0, s * d)?;
    }
    batch.barrier()?;
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn encode_cold_fa2_attention<B: Backend>(
    ops: &SharedTrainOps<B>,
    ws: &BatchWorkspace<B>,
    cfg: &CausalLmConfig,
    batch: &mut B::Batch,
    attn_mode: LayerAttentionMode<'_>,
) -> Option<tensa_core::Result<()>> {
    match attn_mode {
        LayerAttentionMode::ColdFa2Single { q_len } => Some(ops.sdpa_fwd_causal_bf16(
            batch,
            ws.q_rot.view(),
            ws.k_rot.view(),
            ws.v_tmp.view(),
            ws.attn_out.view(),
            ws.prefill_lse.view(),
            &SdpaFwdParams {
                q_len: q_len as u32,
                kv_len: q_len as u32,
                n_heads: cfg.num_attention_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                q_pos_offset: 0,
                scale: cfg.attn_scale(),
                _pad: 0,
            },
        )),
        LayerAttentionMode::ColdFa2Varlen {
            total_tokens,
            num_seqs,
            max_seqlen,
        } => Some(ops.sdpa_fwd_causal_varlen_bf16(
            batch,
            ws.q_rot.view(),
            ws.k_rot.view(),
            ws.v_tmp.view(),
            ws.prefill_cu_seqlens.view(),
            ws.attn_out.view(),
            ws.prefill_lse.view(),
            &SdpaVarlenParams {
                total_tokens: total_tokens as u32,
                n_heads: cfg.num_attention_heads as u32,
                kv_heads: cfg.num_key_value_heads as u32,
                head_dim: cfg.head_dim as u32,
                num_seqs: num_seqs as u32,
                max_seqlen: max_seqlen as u32,
                scale: cfg.attn_scale(),
                accumulate_kv: 0,
            },
        )),
        LayerAttentionMode::WarmPagedFa2 { .. } | LayerAttentionMode::PagedDecode => None,
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn encode_bf16_attention<B: Backend>(
    ops: &SharedTrainOps<B>,
    paged_ops: &SharedPagedInferOps<B>,
    kv_cache: &PagedKvCache<B>,
    ws: &BatchWorkspace<B>,
    cfg: &CausalLmConfig,
    layer_idx: usize,
    batch: &mut B::Batch,
    block_tables: B::View<'_>,
    query_seq_idx: B::View<'_>,
    query_kv_len: B::View<'_>,
    s: usize,
    attn_p: PagedGqaDecodeParams,
    attn_mode: LayerAttentionMode<'_>,
) -> tensa_core::Result<()> {
    if let Some(res) = encode_cold_fa2_attention(ops, ws, cfg, batch, attn_mode) {
        return res;
    }
    match attn_mode {
        LayerAttentionMode::ColdFa2Single { .. } | LayerAttentionMode::ColdFa2Varlen { .. } => {
            Ok(())
        }
        LayerAttentionMode::WarmPagedFa2 { spans } => {
            for sp in spans {
                paged_ops.paged_gqa_prefill_fa2_bf16(
                    batch,
                    ws.q_rot.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    B::reborrow(block_tables),
                    ws.attn_out.view(),
                    PagedGqaPrefillParams {
                        q_offset: sp.q_offset,
                        q_len: sp.q_len,
                        kv_len: sp.kv_len,
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv_heads: cfg.num_key_value_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        seq_idx: sp.seq_idx,
                        max_blocks_per_seq: ws.max_blocks_per_seq as u32,
                        block_size: PAGED_KV_BLOCK_SIZE as u32,
                        scale: cfg.attn_scale(),
                    },
                )?;
            }
            Ok(())
        }
        LayerAttentionMode::PagedDecode => {
            let num_splits = if s <= ws.splitkv_max_queries && paged_ops.has_splitkv_bf16() {
                recommended_splitkv_splits(s, cfg.num_attention_heads)
            } else {
                1
            };
            if num_splits > 1 {
                paged_ops.paged_gqa_decode_splitkv_bf16(
                    batch,
                    ws.q_rot.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    ws.splitkv_m.view(),
                    ws.splitkv_l.view(),
                    ws.splitkv_o.view(),
                    ws.attn_out.view(),
                    attn_p,
                    num_splits,
                )
            } else {
                paged_ops.paged_gqa_decode_bf16(
                    batch,
                    ws.q_rot.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    ws.attn_out.view(),
                    attn_p,
                )
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn encode_fp8_attention<B: Backend>(
    ops: &SharedTrainOps<B>,
    paged_ops: &SharedPagedInferOps<B>,
    kv_cache: &PagedKvCache<B>,
    ws: &BatchWorkspace<B>,
    cfg: &CausalLmConfig,
    layer_idx: usize,
    k_scales: &B::Buffer,
    v_scales: &B::Buffer,
    batch: &mut B::Batch,
    block_tables: B::View<'_>,
    query_seq_idx: B::View<'_>,
    query_kv_len: B::View<'_>,
    s: usize,
    attn_p: PagedGqaDecodeParams,
    attn_mode: LayerAttentionMode<'_>,
) -> tensa_core::Result<()> {
    if let Some(res) = encode_cold_fa2_attention(ops, ws, cfg, batch, attn_mode) {
        return res;
    }
    match attn_mode {
        LayerAttentionMode::ColdFa2Single { .. } | LayerAttentionMode::ColdFa2Varlen { .. } => {
            Ok(())
        }
        LayerAttentionMode::WarmPagedFa2 { spans } => {
            for sp in spans {
                paged_ops.paged_gqa_prefill_fa2_fp8(
                    batch,
                    ws.q_rot.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    k_scales.view(),
                    v_scales.view(),
                    B::reborrow(block_tables),
                    ws.attn_out.view(),
                    PagedGqaPrefillParams {
                        q_offset: sp.q_offset,
                        q_len: sp.q_len,
                        kv_len: sp.kv_len,
                        n_heads: cfg.num_attention_heads as u32,
                        n_kv_heads: cfg.num_key_value_heads as u32,
                        head_dim: cfg.head_dim as u32,
                        seq_idx: sp.seq_idx,
                        max_blocks_per_seq: ws.max_blocks_per_seq as u32,
                        block_size: PAGED_KV_BLOCK_SIZE as u32,
                        scale: cfg.attn_scale(),
                    },
                )?;
            }
            Ok(())
        }
        LayerAttentionMode::PagedDecode => {
            let num_splits = if s <= ws.splitkv_max_queries && paged_ops.has_splitkv_fp8() {
                recommended_splitkv_splits(s, cfg.num_attention_heads)
            } else {
                1
            };
            if num_splits > 1 {
                paged_ops.paged_gqa_decode_splitkv_fp8(
                    batch,
                    ws.q_rot.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    k_scales.view(),
                    v_scales.view(),
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    ws.splitkv_m.view(),
                    ws.splitkv_l.view(),
                    ws.splitkv_o.view(),
                    ws.attn_out.view(),
                    attn_p,
                    num_splits,
                )
            } else {
                paged_ops.paged_gqa_decode_fp8(
                    batch,
                    ws.q_rot.view(),
                    kv_cache.k_pool(layer_idx).view(),
                    kv_cache.v_pool(layer_idx).view(),
                    k_scales.view(),
                    v_scales.view(),
                    block_tables,
                    query_seq_idx,
                    query_kv_len,
                    ws.attn_out.view(),
                    attn_p,
                )
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_unfused_qk_norm_rope<B: Backend>(
    ops: &SharedTrainOps<B>,
    layer: &CausalDecoderLayer<B>,
    rope: &RopeCache<B>,
    ws: &BatchWorkspace<B>,
    cfg: &CausalLmConfig,
    batch: &mut B::Batch,
    pos_ids: B::View<'_>,
    s: usize,
) -> Result<()> {
    let q_for_rope = if let Some(ref qn) = layer.q_norm {
        ops.rmsnorm_bf16(
            batch,
            ws.q_raw.view(),
            qn.view(),
            ws.q_normed.view(),
            s * cfg.num_attention_heads,
            cfg.head_dim,
            cfg.rms_norm_eps,
        )?;
        ws.q_normed.view()
    } else {
        ws.q_raw.view()
    };
    let k_for_rope = if let Some(ref kn) = layer.k_norm {
        ops.rmsnorm_bf16(
            batch,
            ws.k_raw.view(),
            kn.view(),
            ws.k_normed.view(),
            s * cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.rms_norm_eps,
        )?;
        ws.k_normed.view()
    } else {
        ws.k_raw.view()
    };
    if layer.q_norm.is_some() || layer.k_norm.is_some() {
        batch.barrier()?;
    }
    ops.rope_fwd_bf16(
        batch,
        q_for_rope,
        B::reborrow(pos_ids),
        rope.cos.view(),
        rope.sin.view(),
        ws.q_rot.view(),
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
        ws.k_rot.view(),
        s,
        cfg.num_key_value_heads,
        cfg.head_dim,
    )?;
    batch.barrier()?;
    Ok(())
}

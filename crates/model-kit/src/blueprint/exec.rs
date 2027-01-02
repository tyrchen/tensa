//! Zero-allocation GPU execution engine for [`super::BlueprintDecoderModel`] built purely on
//! `tensa-ops` (`SharedDenseBf16Ops`, `SharedQuantOps`, `SharedInferOps`, `SharedDiffusionOps`,
//! `SharedSwiGluMoeOps`, `SharedMoeRouterOps`, `geglu_bf16`, `softcap_bf16`, and optional
//! `moe_router_topk_softmax_fwd_f32`) + [`UnifiedKvCache<B>`] + [`DecodeStepGraph<B>`].
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, BatchOptions, CommandList, DeviceBuffer, KernelEncoder};
use tensa_ops::{
    DecodeStepGraph, InferPagedAttnParams, InferQkRopeParams, MRoPeSectionSpec,
    MoeRouterTrainParams, MoeSigmoidRouterParams, SwiGluMoeParams, decode_graph_key,
};

use super::{
    BlueprintInput, BlueprintOutput, BlueprintReadout, VisualSplice,
    cpu_exec::host_softmax_topk,
    gpu_ops::{BlueprintGpuOps, read_blueprint_output},
    kv_exec::{
        encode_qkv_and_rope_gpu, encode_quant_kv_and_attn_gpu, finish_attn_o_proj_and_pre_ffn_gpu,
        host_assisted_quant_kv_and_attn_gpu, layer_supports_single_batch_kv,
        supports_single_batch_quant_kv,
    },
    lora::{BlueprintLoraOverlay, LayerLoraOverlay},
    scratch::BlueprintScratch,
    spec::{ChannelMixerSpec, DecoderBlueprint, LayerBlueprint, MoeRouterSpec, PosEncodingSpec},
    weights::{BlueprintLayerWeights, BlueprintWeights, ChannelWeights, SparseMoeWeights},
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::{KvDType, UnifiedKvCache},
    transformer::NormPlacement,
};

fn supports_fused_qk_rope_scatter(layer: &LayerBlueprint) -> bool {
    let hd = layer.token_mixer.head_dim();
    let PosEncodingSpec::Rope {
        partial_rotary_factor,
        interleaved,
        ..
    } = layer.pos_encoding;
    (64..=256).contains(&hd)
        && hd.is_multiple_of(64)
        && (partial_rotary_factor - 1.0).abs() < 1e-6
        && !interleaved
}

fn can_use_constant_decode_graph<B: Backend>(
    bp: &DecoderBlueprint,
    ops: &BlueprintGpuOps<B>,
) -> bool {
    let all_fused_kv = bp.layers.iter().all(supports_fused_qk_rope_scatter);
    let softmax_moe_on_gpu = !bp.layers.iter().any(|l| {
        matches!(
            l.channel_mixer,
            ChannelMixerSpec::SparseMoe {
                router: MoeRouterSpec::Softmax { .. },
                ..
            }
        )
    }) || ops.moe_router_softmax.is_some();
    all_fused_kv && softmax_moe_on_gpu
}

/// Runs a single-token (`input.len() == 1`) or multi-token prefill forward pass on GPU via
/// `tensa-ops`, writing new KV rows into `kv_cache` at `start_pos..start_pos + m` and returning
/// the requested [`BlueprintOutput`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_gpu<B: Backend>(
    dev: &B,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    weights: &BlueprintWeights<B>,
    lora: Option<&BlueprintLoraOverlay<B>>,
    kv_cache: &mut UnifiedKvCache<B>,
    step_graph: &mut DecodeStepGraph<B>,
    scratch: &mut BlueprintScratch<B>,
    input: BlueprintInput<'_>,
    visual_splice: Option<VisualSplice<'_, B>>,
    start_pos: usize,
    rope_pos_offset: i32,
    mrope: Option<(&[i32], MRoPeSectionSpec)>,
    readout: BlueprintReadout,
    bidirectional: bool,
) -> Result<BlueprintOutput> {
    let m = input.len();
    let is_tokens = matches!(input, BlueprintInput::Tokens(_));
    let has_fp8 = kv_cache.has_dtype(KvDType::Fp8E4m3);
    let has_rotq4 = kv_cache.has_dtype(KvDType::RotQ4);
    let single_batch_kv = supports_single_batch_quant_kv(ops, kv_cache, bidirectional);
    let mut reallocated = scratch.ensure_batch_cap(dev, bp, m)?;
    let needs_deq_buf = !single_batch_kv
        || bp.layers.iter().enumerate().any(|(l_idx, l)| {
            l.token_mixer.window_size().is_some()
                && kv_cache.layer_dtype(l_idx).ok() == Some(KvDType::RotQ4)
        });
    reallocated |= scratch.ensure_quant_kv_scratch(
        dev,
        bp,
        has_fp8,
        has_rotq4,
        m,
        start_pos + m,
        kv_cache.max_seq_len(),
        needs_deq_buf,
    )?;
    if let Some(lo) = lora
        && !lo.is_empty()
    {
        let need = tensa_ops::RuntimeLoraOverlay::<B>::scratch_bytes_fused(m, lo.max_rank());
        reallocated |= scratch.ensure_lora_scratch(dev, need)?;
    }
    if readout == BlueprintReadout::AllArgmax {
        scratch.ensure_argmax_scratch(dev, bp.vocab_size, m)?;
    }
    if reallocated {
        step_graph.invalidate();
    }

    match input {
        BlueprintInput::Tokens(tokens) => dev.write_device_slice(&mut scratch.token_ids, tokens)?,
        BlueprintInput::EmbedsBf16(embeds, _) => dev.write_device_slice(&mut scratch.h, embeds)?,
    }
    let mut pos_u32 = Vec::with_capacity(m);
    if let Some((pos_ids, _)) = mrope {
        if pos_ids.len() < m * 3 {
            return Err(ModelKitError::InvalidInput(format!(
                "mrope pos_ids too short: got {}, expected {}",
                pos_ids.len(),
                m * 3
            )));
        }
        for t in 0..m {
            pos_u32.push(u32::try_from(pos_ids[t * 3].max(0)).unwrap_or(0));
        }
        dev.write_device_slice(&mut scratch.pos_u32, &pos_u32)?;
        dev.write_device_slice(&mut scratch.rope_pos3, &pos_ids[..m * 3])?;
    } else {
        let mut pos3 = Vec::with_capacity(m * 3);
        for t in 0..m {
            let p = ((start_pos + t) as i64 + i64::from(rope_pos_offset)).max(0);
            pos_u32.push(u32::try_from(p).unwrap_or(u32::MAX));
            pos3.push(i32::try_from(p).unwrap_or(i32::MAX));
            pos3.push(0);
            pos3.push(0);
        }
        dev.write_device_slice(&mut scratch.pos_u32, &pos_u32)?;
        dev.write_device_slice(&mut scratch.rope_pos3, &pos3)?;
    }

    for (l_idx, _) in bp.layers.iter().enumerate() {
        let cap = kv_cache.layer_capacity(l_idx)?;
        let mut wslots = Vec::with_capacity(m);
        let mut klens = Vec::with_capacity(m);
        for t in 0..m {
            let p = start_pos + t;
            let slot = kv_cache.slot_for_pos(l_idx, p)?;
            wslots.push(u32::try_from(slot).unwrap_or(0));
            klens.push(u32::try_from((p + 1).min(cap)).unwrap_or(0));
        }
        dev.write_device_slice(&mut scratch.layer_write_slots[l_idx], &wslots)?;
        dev.write_device_slice(&mut scratch.layer_kv_lens[l_idx], &klens)?;
    }

    if m > 1 {
        if bidirectional {
            let lens = vec![u32::try_from(m).unwrap_or(0); m];
            dev.write_device_slice(&mut scratch.prefill_lens, &lens)?;
        } else {
            let stride = start_pos + m;
            let mut table = vec![0_u32; m * stride];
            let mut lens = Vec::with_capacity(m);
            for t in 0..m {
                let cnt = start_pos + t + 1;
                lens.push(u32::try_from(cnt).unwrap_or(0));
                for s in 0..cnt {
                    table[t * stride + s] = u32::try_from(s).unwrap_or(0);
                }
            }
            dev.write_device_slice(&mut scratch.prefill_slot_table, &table)?;
            dev.write_device_slice(&mut scratch.prefill_lens, &lens)?;
        }
    }

    let needs_host_moe_router = bp.layers.iter().any(|l| {
        matches!(
            l.channel_mixer,
            ChannelMixerSpec::SparseMoe {
                router: MoeRouterSpec::Softmax { .. },
                ..
            }
        )
    }) && ops.moe_router_softmax.is_none();

    let mrope_spec = mrope.map(|(_, s)| s);
    let all_graph_safe_kv = kv_cache
        .layer_dtypes()
        .iter()
        .all(|&dt| matches!(dt, KvDType::Bf16 | KvDType::Fp8E4m3));
    let can_graph_capture = m == 1
        && is_tokens
        && visual_splice.is_none()
        && mrope_spec.is_none()
        && !needs_host_moe_router
        && single_batch_kv
        && !bidirectional
        && readout == BlueprintReadout::LastLogits
        && all_graph_safe_kv;

    if can_graph_capture {
        let all_bf16_layers_constant = bp.layers.iter().enumerate().all(|(i, l)| {
            kv_cache.layer_dtype(i).ok() != Some(KvDType::Bf16) || supports_fused_qk_rope_scatter(l)
        });
        let kv_sig = if has_fp8 { 0xF8E4_u64 } else { 0_u64 };
        let gkey = if all_bf16_layers_constant && can_use_constant_decode_graph(bp, ops) {
            decode_graph_key(&[kv_sig, 1])
        } else if all_bf16_layers_constant && has_fp8 {
            decode_graph_key(&[kv_sig, 2])
        } else {
            let slot0 = kv_cache.slot_for_pos(0, start_pos)?;
            decode_graph_key(&[kv_sig ^ (slot0 as u64), 3])
        };
        step_graph.run_or_capture_sync(gkey, || {
            encode_and_submit_single_batch(
                dev, ops, bp, weights, lora, kv_cache, scratch, m, start_pos, mrope_spec, readout,
                false, true, None,
            )
        })?;
    } else if !needs_host_moe_router && single_batch_kv {
        encode_and_submit_single_batch(
            dev,
            ops,
            bp,
            weights,
            lora,
            kv_cache,
            scratch,
            m,
            start_pos,
            mrope_spec,
            readout,
            bidirectional,
            is_tokens,
            visual_splice,
        )?;
    } else {
        run_with_host_step_fallback(
            dev,
            ops,
            bp,
            weights,
            lora,
            kv_cache,
            scratch,
            m,
            start_pos,
            mrope_spec,
            readout,
            bidirectional,
            is_tokens,
            single_batch_kv,
            visual_splice,
        )?;
    }

    read_blueprint_output(dev, bp, scratch, m, readout)
}

#[allow(clippy::too_many_arguments)]
fn encode_and_submit_single_batch<B: Backend>(
    dev: &B,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    weights: &BlueprintWeights<B>,
    lora: Option<&BlueprintLoraOverlay<B>>,
    kv_cache: &UnifiedKvCache<B>,
    scratch: &BlueprintScratch<B>,
    m: usize,
    start_pos: usize,
    mrope_spec: Option<MRoPeSectionSpec>,
    readout: BlueprintReadout,
    bidirectional: bool,
    run_embed: bool,
    visual_splice: Option<VisualSplice<'_, B>>,
) -> Result<()> {
    let mut batch = dev.begin(BatchOptions::default())?;
    if run_embed {
        ops.encode_embed(&mut batch, bp, weights, scratch, m)?;
    }
    if let Some((vis_buf, spans)) = visual_splice {
        ops.encode_visual_splices(&mut batch, bp, scratch, vis_buf, spans)?;
    }

    for (l_idx, (layer_bp, lw)) in bp.layers.iter().zip(&weights.layers).enumerate() {
        let layer_lora = lora.and_then(|lo| lo.layer(l_idx));
        encode_attn_and_pre_ffn_gpu(
            &mut batch,
            ops,
            bp,
            layer_bp,
            lw,
            layer_lora,
            kv_cache,
            scratch,
            l_idx,
            m,
            start_pos,
            mrope_spec,
            bidirectional,
        )?;
        encode_channel_and_residual_gpu(&mut batch, ops, bp, layer_bp, lw, layer_lora, scratch, m)?;
    }

    ops.encode_readout(&mut batch, bp, weights, scratch, m, readout)?;
    batch.commit_and_wait()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_attn_and_pre_ffn_gpu<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    layer_bp: &LayerBlueprint,
    lw: &BlueprintLayerWeights<B>,
    layer_lora: Option<&LayerLoraOverlay<B>>,
    kv_cache: &UnifiedKvCache<B>,
    scratch: &BlueprintScratch<B>,
    l_idx: usize,
    m: usize,
    start_pos: usize,
    mrope_spec: Option<MRoPeSectionSpec>,
    bidirectional: bool,
) -> Result<()> {
    let lora_sv = scratch.lora_scratch.as_ref().map(DeviceBuffer::view);
    let q_lora = layer_lora.and_then(|l| l.q_proj.as_ref());
    let k_lora = layer_lora.and_then(|l| l.k_proj.as_ref());
    let v_lora = layer_lora.and_then(|l| l.v_proj.as_ref());
    let d = bp.hidden_size;
    let h_bytes = m.saturating_mul(d).saturating_mul(2);
    let eps = layer_bp.norm.eps();

    let n_heads = layer_bp.token_mixer.num_heads();
    let n_kv = layer_bp.token_mixer.num_kv_heads();
    let hd = layer_bp.token_mixer.head_dim();
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let q_bytes = m.saturating_mul(q_dim).saturating_mul(2);
    let kv_bytes = m.saturating_mul(kv_dim).saturating_mul(2);
    let k_pool = kv_cache.layer_k(l_idx)?;
    let v_pool = kv_cache.layer_v(l_idx)?;

    ops.dense.rmsnorm_bf16(
        batch,
        scratch.h.slice(0, h_bytes)?,
        lw.input_norm.view(),
        scratch.norm_buf.slice(0, h_bytes)?,
        m,
        d,
        eps,
    )?;

    let kv_dtype = kv_cache.layer_dtype(l_idx)?;
    let fused_decode_kv = m == 1
        && mrope_spec.is_none()
        && kv_dtype == KvDType::Bf16
        && supports_fused_qk_rope_scatter(layer_bp);
    if fused_decode_kv {
        let qkv_stride = q_dim + 2 * kv_dim;
        ops.linear_proj(
            batch,
            &lw.attn.q_proj,
            scratch.norm_buf.slice(0, h_bytes)?,
            scratch.qkv.slice(0, q_bytes)?,
            scratch.ones.view(),
            1,
            q_lora,
            lora_sv.map(B::reborrow),
        )?;
        ops.linear_proj(
            batch,
            &lw.attn.k_proj,
            scratch.norm_buf.slice(0, h_bytes)?,
            scratch.qkv.slice(q_bytes, kv_bytes)?,
            scratch.ones.view(),
            1,
            k_lora,
            lora_sv.map(B::reborrow),
        )?;
        ops.linear_proj(
            batch,
            &lw.attn.v_proj,
            scratch.norm_buf.slice(0, h_bytes)?,
            scratch.qkv.slice(q_bytes + kv_bytes, kv_bytes)?,
            scratch.ones.view(),
            1,
            v_lora,
            lora_sv,
        )?;
        let PosEncodingSpec::Rope { theta, .. } = layer_bp.pos_encoding;
        let q_norm_v = lw
            .attn
            .q_norm
            .as_ref()
            .map_or_else(|| ops.dummy_buf.view(), DeviceBuffer::view);
        let k_norm_v = lw
            .attn
            .k_norm
            .as_ref()
            .map_or_else(|| ops.dummy_buf.view(), DeviceBuffer::view);
        ops.infer.qk_norm_rope_scatter_kv(
            batch,
            scratch.qkv.slice(0, qkv_stride * 2)?,
            q_norm_v,
            k_norm_v,
            scratch.pos_u32.slice(0, 4)?,
            scratch.layer_write_slots[l_idx].slice(0, 4)?,
            scratch.q.slice(0, q_bytes)?,
            k_pool.view(),
            v_pool.view(),
            InferQkRopeParams {
                m: 1,
                n_heads: u32::try_from(n_heads).unwrap_or(1),
                n_kv: u32::try_from(n_kv).unwrap_or(1),
                head_dim: u32::try_from(hd).unwrap_or(64),
                eps,
                rope_theta: theta,
                has_qk_norm: u32::from(layer_bp.token_mixer.qk_norm()),
            },
        )?;
    } else {
        encode_qkv_and_rope_gpu(
            batch, ops, bp, layer_bp, lw, layer_lora, scratch, m, mrope_spec,
        )?;
        if kv_dtype != KvDType::Bf16 {
            batch.barrier()?;
            encode_quant_kv_and_attn_gpu(
                batch, ops, layer_bp, kv_cache, scratch, l_idx, m, start_pos,
            )?;
            return finish_attn_o_proj_and_pre_ffn_gpu(
                batch, ops, bp, layer_bp, lw, layer_lora, scratch, m,
            );
        }
        let kv_row_bytes = kv_dim * 2;
        for t in 0..m {
            let slot = kv_cache.slot_for_pos(l_idx, start_pos + t)?;
            let count = u32::try_from(kv_dim).unwrap_or(0);
            ops.infer.copy(
                batch,
                scratch.k.slice(t * kv_row_bytes, kv_row_bytes)?,
                k_pool.slice(slot * kv_row_bytes, kv_row_bytes)?,
                count,
            )?;
            ops.infer.copy(
                batch,
                scratch.v.slice(t * kv_row_bytes, kv_row_bytes)?,
                v_pool.slice(slot * kv_row_bytes, kv_row_bytes)?,
                count,
            )?;
        }
    }

    let (slot_view, len_view, stride_u32) = if m == 1 {
        let slots = match &scratch.static_sliding_slots[l_idx] {
            Some(buf) => buf.view(),
            None => scratch.static_full_slots.view(),
        };
        (slots, scratch.layer_kv_lens[l_idx].slice(0, 4)?, 0_u32)
    } else if bidirectional {
        (
            scratch.static_full_slots.view(),
            scratch.prefill_lens.slice(0, m * 4)?,
            0_u32,
        )
    } else {
        let stride = start_pos + m;
        (
            scratch.prefill_slot_table.slice(0, m * stride * 4)?,
            scratch.prefill_lens.slice(0, m * 4)?,
            u32::try_from(stride).unwrap_or(0),
        )
    };
    ops.infer.paged_gqa_attn(
        batch,
        scratch.q.slice(0, q_bytes)?,
        k_pool.view(),
        v_pool.view(),
        slot_view,
        len_view,
        scratch.attn_out.slice(0, q_bytes)?,
        InferPagedAttnParams {
            m: u32::try_from(m).unwrap_or(1),
            n_heads: u32::try_from(n_heads).unwrap_or(1),
            n_kv: u32::try_from(n_kv).unwrap_or(1),
            head_dim: u32::try_from(hd).unwrap_or(64),
            max_seq_stride: stride_u32,
            scale: layer_bp.token_mixer.attn_scale(),
        },
    )?;

    finish_attn_o_proj_and_pre_ffn_gpu(batch, ops, bp, layer_bp, lw, layer_lora, scratch, m)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_experts_and_residual<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    layer_bp: &LayerBlueprint,
    lw: &BlueprintLayerWeights<B>,
    moe_w: &SparseMoeWeights<B>,
    scratch: &BlueprintScratch<B>,
    m: usize,
    e: usize,
    k: usize,
    ie: usize,
    shared_inter: Option<usize>,
) -> Result<()> {
    let d = bp.hidden_size;
    let h_bytes = m.saturating_mul(d).saturating_mul(2);
    let moe_ops = ops
        .moe_swiglu
        .as_ref()
        .ok_or_else(|| ModelKitError::InvalidConfig("SparseMoe ops not loaded".to_owned()))?;
    let topk_idx = scratch
        .moe_topk_idx
        .as_ref()
        .ok_or_else(|| ModelKitError::InvalidConfig("MoE topk_idx missing".into()))?;
    let topk_w = scratch
        .moe_topk_w
        .as_ref()
        .ok_or_else(|| ModelKitError::InvalidConfig("MoE topk_w missing".into()))?;
    let act_buf = scratch
        .moe_act_bf16
        .as_ref()
        .ok_or_else(|| ModelKitError::InvalidConfig("MoE act scratch missing".into()))?;

    let shared_out_view =
        if let (Some(sh_ffn), Some(sh_inter), Some(sh_g), Some(sh_u), Some(sh_o)) = (
            &moe_w.shared_expert,
            shared_inter,
            &scratch.moe_shared_gate,
            &scratch.moe_shared_up,
            &scratch.moe_shared_out,
        ) {
            let sib = m * sh_inter * 2;
            ops.dispatch_dense_ffn(
                batch,
                sh_ffn,
                scratch.norm_buf.slice(0, h_bytes)?,
                sh_g.slice(0, sib)?,
                sh_u.slice(0, sib)?,
                sh_o.slice(0, h_bytes)?,
                scratch.ones.view(),
                m,
                sh_inter,
                false,
                None,
                None,
            )?;
            Some(sh_o.slice(0, h_bytes)?)
        } else {
            None
        };

    moe_ops.forward_bf16(
        batch,
        scratch.norm_buf.slice(0, h_bytes)?,
        topk_idx.slice(0, m * k * 4)?,
        topk_w.slice(0, m * k * 4)?,
        moe_w.w_gate_bank.view(),
        moe_w.w_up_bank.view(),
        moe_w.w_down_bank.view(),
        act_buf.slice(0, m * k * ie * 2)?,
        shared_out_view,
        scratch.proj_out.slice(0, h_bytes)?,
        SwiGluMoeParams {
            num_tokens: u32::try_from(m).unwrap_or(1),
            hidden_dim: u32::try_from(d).unwrap_or(1),
            inter_dim: u32::try_from(ie).unwrap_or(1),
            num_experts: u32::try_from(e).unwrap_or(1),
            top_k: u32::try_from(k).unwrap_or(1),
            group_size: 64,
            add_shared: u32::from(shared_out_view.is_some()),
            pad0: 0,
        },
    )?;

    finish_ffn_residual_gpu(batch, ops, bp, layer_bp, lw, scratch, m)
}

fn finish_ffn_residual_gpu<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    layer_bp: &LayerBlueprint,
    lw: &BlueprintLayerWeights<B>,
    scratch: &BlueprintScratch<B>,
    m: usize,
) -> Result<()> {
    let d = bp.hidden_size;
    let h_bytes = m.saturating_mul(d).saturating_mul(2);
    let h_elems = m.saturating_mul(d);
    if layer_bp.norm_placement == NormPlacement::PreAndPostNorm
        && let Some(ref pfn) = lw.post_ffn_norm
    {
        ops.dense.rmsnorm_bf16(
            batch,
            scratch.proj_out.slice(0, h_bytes)?,
            pfn.view(),
            scratch.proj_out.slice(0, h_bytes)?,
            m,
            d,
            layer_bp.norm.eps(),
        )?;
    }
    ops.dense.add_scaled_bf16(
        batch,
        scratch.h.slice(0, h_bytes)?,
        scratch.proj_out.slice(0, h_bytes)?,
        scratch.h.slice(0, h_bytes)?,
        1.0,
        h_elems,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_channel_and_residual_gpu<B: Backend>(
    batch: &mut B::Batch,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    layer_bp: &LayerBlueprint,
    lw: &BlueprintLayerWeights<B>,
    layer_lora: Option<&LayerLoraOverlay<B>>,
    scratch: &BlueprintScratch<B>,
    m: usize,
) -> Result<()> {
    let d = bp.hidden_size;
    let h_bytes = m.saturating_mul(d).saturating_mul(2);
    let lora_sv = scratch.lora_scratch.as_ref().map(DeviceBuffer::view);
    match (&layer_bp.channel_mixer, &lw.channel) {
        (ChannelMixerSpec::DenseSwiGlu { intermediate_size }, ChannelWeights::Dense(ffn)) => {
            let ib = m * intermediate_size * 2;
            ops.dispatch_dense_ffn(
                batch,
                ffn,
                scratch.norm_buf.slice(0, h_bytes)?,
                scratch.gate.slice(0, ib)?,
                scratch.up.slice(0, ib)?,
                scratch.proj_out.slice(0, h_bytes)?,
                scratch.ones.view(),
                m,
                *intermediate_size,
                false,
                layer_lora,
                lora_sv,
            )?;
            finish_ffn_residual_gpu(batch, ops, bp, layer_bp, lw, scratch, m)
        }
        (ChannelMixerSpec::DenseGeGlu { intermediate_size }, ChannelWeights::Dense(ffn)) => {
            let ib = m * intermediate_size * 2;
            ops.dispatch_dense_ffn(
                batch,
                ffn,
                scratch.norm_buf.slice(0, h_bytes)?,
                scratch.gate.slice(0, ib)?,
                scratch.up.slice(0, ib)?,
                scratch.proj_out.slice(0, h_bytes)?,
                scratch.ones.view(),
                m,
                *intermediate_size,
                true,
                layer_lora,
                lora_sv,
            )?;
            finish_ffn_residual_gpu(batch, ops, bp, layer_bp, lw, scratch, m)
        }
        (
            ChannelMixerSpec::SparseMoe {
                num_experts,
                top_k,
                expert_intermediate_size,
                shared_expert_intermediate_size,
                router,
            },
            ChannelWeights::SparseMoe(moe_w),
        ) => {
            let e = *num_experts;
            let k = *top_k;
            let r_bf16 = scratch
                .moe_router_bf16
                .as_ref()
                .ok_or_else(|| ModelKitError::InvalidConfig("MoE router scratch missing".into()))?;
            let topk_idx = scratch
                .moe_topk_idx
                .as_ref()
                .ok_or_else(|| ModelKitError::InvalidConfig("MoE topk_idx missing".into()))?;
            let topk_w = scratch
                .moe_topk_w
                .as_ref()
                .ok_or_else(|| ModelKitError::InvalidConfig("MoE topk_w missing".into()))?;

            ops.dense.linear_bf16(
                batch,
                scratch.norm_buf.slice(0, h_bytes)?,
                moe_w.router_gate.view(),
                None,
                r_bf16.slice(0, m * e * 2)?,
                m,
                d,
                e,
                true,
            )?;

            match *router {
                MoeRouterSpec::Softmax { norm_topk_prob } => {
                    let r_kern = ops.moe_router_softmax.as_ref().ok_or_else(|| {
                        ModelKitError::InvalidConfig(
                            "moe_router_topk_softmax_fwd_f32 unavailable".to_owned(),
                        )
                    })?;
                    let r_f32 = scratch
                        .moe_router_f32
                        .as_ref()
                        .ok_or_else(|| ModelKitError::InvalidConfig("MoE r_f32 missing".into()))?;
                    let sm_f32 = scratch
                        .moe_softmax_f32
                        .as_ref()
                        .ok_or_else(|| ModelKitError::InvalidConfig("MoE sm_f32 missing".into()))?;
                    let lse_f32 = scratch
                        .moe_lse_f32
                        .as_ref()
                        .ok_or_else(|| ModelKitError::InvalidConfig("MoE lse missing".into()))?;
                    let cnts = scratch
                        .moe_counts
                        .as_ref()
                        .ok_or_else(|| ModelKitError::InvalidConfig("MoE counts missing".into()))?;
                    let psum = scratch
                        .moe_prob_sum
                        .as_ref()
                        .ok_or_else(|| ModelKitError::InvalidConfig("MoE psum missing".into()))?;
                    let zloss = scratch
                        .moe_z_loss
                        .as_ref()
                        .ok_or_else(|| ModelKitError::InvalidConfig("MoE zloss missing".into()))?;

                    ops.dense.bf16_to_f32(
                        batch,
                        r_bf16.slice(0, m * e * 2)?,
                        r_f32.slice(0, m * e * 4)?,
                        m * e,
                    )?;
                    let rp = MoeRouterTrainParams {
                        num_tokens: u32::try_from(m).unwrap_or(1),
                        num_experts: u32::try_from(e).unwrap_or(1),
                        top_k: u32::try_from(k).unwrap_or(1),
                        norm_topk_prob: u32::from(norm_topk_prob),
                        aux_loss_coef: 0.0,
                        z_loss_coef: 0.0,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    batch.set_kernel(r_kern)?;
                    batch.set_buffer(0, r_f32.slice(0, m * e * 4)?)?;
                    batch.set_buffer(1, sm_f32.slice(0, m * e * 4)?)?;
                    batch.set_buffer(2, lse_f32.slice(0, m * 4)?)?;
                    batch.set_buffer(3, topk_idx.slice(0, m * k * 4)?)?;
                    batch.set_buffer(4, topk_w.slice(0, m * k * 4)?)?;
                    batch.set_buffer(5, cnts.slice(0, e * 4)?)?;
                    batch.set_buffer(6, psum.slice(0, e * 4)?)?;
                    batch.set_buffer(7, zloss.slice(0, 4)?)?;
                    batch.set_bytes(8, &rp)?;
                    if ops.is_cuda {
                        batch.dispatch_threadgroups((m.div_ceil(256), 1, 1), (256, 1, 1))?;
                    } else {
                        batch.dispatch_threads((m, 1, 1), (m.min(256), 1, 1))?;
                    }
                }
                MoeRouterSpec::Sigmoid {
                    has_bias,
                    norm_topk_prob,
                    route_scale,
                } => {
                    let sig_ops = ops.moe_router_sigmoid.as_ref().ok_or_else(|| {
                        ModelKitError::InvalidConfig("Sigmoid MoE router ops not loaded".into())
                    })?;
                    sig_ops.sigmoid_bias_topk_bf16(
                        batch,
                        r_bf16.slice(0, m * e * 2)?,
                        moe_w.router_bias.as_ref().map(DeviceBuffer::view),
                        topk_idx.slice(0, m * k * 4)?,
                        topk_w.slice(0, m * k * 4)?,
                        MoeSigmoidRouterParams {
                            num_tokens: u32::try_from(m).unwrap_or(1),
                            num_experts: u32::try_from(e).unwrap_or(1),
                            top_k: u32::try_from(k).unwrap_or(1),
                            n_group: 1,
                            topk_group: 1,
                            has_bias: u32::from(has_bias && moe_w.router_bias.is_some()),
                            norm_topk_prob: u32::from(norm_topk_prob),
                            route_scale,
                            norm_eps: 1e-20,
                            pad0: 0,
                            pad1: 0,
                            pad2: 0,
                        },
                    )?;
                }
            }

            encode_moe_experts_and_residual(
                batch,
                ops,
                bp,
                layer_bp,
                lw,
                moe_w,
                scratch,
                m,
                e,
                k,
                *expert_intermediate_size,
                *shared_expert_intermediate_size,
            )
        }
        _ => Err(ModelKitError::InvalidConfig(
            "layer channel_mixer spec mismatches loaded weights".to_owned(),
        )),
    }
}

/// Layer-stepping GPU fallback used for host-assisted quantized KV (`Int8`, or `Fp8E4m3` without
/// `SharedPagedInferOps`) or standalone Metal builds where `moe_router_topk_softmax_fwd_f32` is
/// unavailable. On CUDA and full workspace builds with `Bf16` / `Fp8E4m3` / `RotQ4`, the
/// single-batch zero-sync GPU path above is used exclusively.
#[allow(clippy::too_many_arguments)]
fn run_with_host_step_fallback<B: Backend>(
    dev: &B,
    ops: &BlueprintGpuOps<B>,
    bp: &DecoderBlueprint,
    weights: &BlueprintWeights<B>,
    lora: Option<&BlueprintLoraOverlay<B>>,
    kv_cache: &mut UnifiedKvCache<B>,
    scratch: &mut BlueprintScratch<B>,
    m: usize,
    start_pos: usize,
    mrope_spec: Option<MRoPeSectionSpec>,
    readout: BlueprintReadout,
    bidirectional: bool,
    run_embed: bool,
    single_batch_kv: bool,
    visual_splice: Option<VisualSplice<'_, B>>,
) -> Result<()> {
    let d = bp.hidden_size;
    let h_bytes = m.saturating_mul(d).saturating_mul(2);

    let mut batch = dev.begin(BatchOptions::default())?;
    if run_embed {
        ops.encode_embed(&mut batch, bp, weights, scratch, m)?;
    }
    if let Some((vis_buf, spans)) = visual_splice {
        ops.encode_visual_splices(&mut batch, bp, scratch, vis_buf, spans)?;
    }

    for (l_idx, (layer_bp, lw)) in bp.layers.iter().zip(&weights.layers).enumerate() {
        let layer_lora = lora.and_then(|lo| lo.layer(l_idx));
        let layer_single_batch = single_batch_kv
            || layer_supports_single_batch_kv(ops, kv_cache.layer_dtype(l_idx)?, bidirectional);
        if layer_single_batch {
            encode_attn_and_pre_ffn_gpu(
                &mut batch,
                ops,
                bp,
                layer_bp,
                lw,
                layer_lora,
                kv_cache,
                scratch,
                l_idx,
                m,
                start_pos,
                mrope_spec,
                bidirectional,
            )?;
        } else {
            ops.dense.rmsnorm_bf16(
                &mut batch,
                scratch.h.slice(0, h_bytes)?,
                lw.input_norm.view(),
                scratch.norm_buf.slice(0, h_bytes)?,
                m,
                d,
                layer_bp.norm.eps(),
            )?;
            encode_qkv_and_rope_gpu(
                &mut batch, ops, bp, layer_bp, lw, layer_lora, scratch, m, mrope_spec,
            )?;
            host_assisted_quant_kv_and_attn_gpu(
                dev,
                &mut batch,
                ops,
                layer_bp,
                kv_cache,
                scratch,
                l_idx,
                m,
                start_pos,
                bidirectional,
            )?;
            finish_attn_o_proj_and_pre_ffn_gpu(
                &mut batch, ops, bp, layer_bp, lw, layer_lora, scratch, m,
            )?;
        }

        if let (
            ChannelMixerSpec::SparseMoe {
                num_experts,
                top_k,
                expert_intermediate_size,
                shared_expert_intermediate_size,
                router: MoeRouterSpec::Softmax { norm_topk_prob },
            },
            ChannelWeights::SparseMoe(moe_w),
        ) = (&layer_bp.channel_mixer, &lw.channel)
            && ops.moe_router_softmax.is_none()
        {
            let e = *num_experts;
            let k = *top_k;
            let r_bf16 = scratch
                .moe_router_bf16
                .as_ref()
                .ok_or_else(|| ModelKitError::InvalidConfig("MoE router missing".into()))?;
            ops.dense.linear_bf16(
                &mut batch,
                scratch.norm_buf.slice(0, h_bytes)?,
                moe_w.router_gate.view(),
                None,
                r_bf16.slice(0, m * e * 2)?,
                m,
                d,
                e,
                true,
            )?;
            batch.commit_and_wait()?;

            let mut raw = vec![0_u8; m * e * 2];
            dev.read_device_bytes_at(r_bf16, 0, &mut raw)?;
            let logits: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect();
            let (idxs, ws) = host_softmax_topk(&logits, m, e, k, *norm_topk_prob);
            if let (Some(idx_buf), Some(w_buf)) =
                (scratch.moe_topk_idx.as_mut(), scratch.moe_topk_w.as_mut())
            {
                dev.write_device_slice(idx_buf, &idxs)?;
                dev.write_device_slice(w_buf, &ws)?;
            }

            batch = dev.begin(BatchOptions::default())?;
            encode_moe_experts_and_residual(
                &mut batch,
                ops,
                bp,
                layer_bp,
                lw,
                moe_w,
                scratch,
                m,
                e,
                k,
                *expert_intermediate_size,
                *shared_expert_intermediate_size,
            )?;
        } else {
            encode_channel_and_residual_gpu(
                &mut batch, ops, bp, layer_bp, lw, layer_lora, scratch, m,
            )?;
        }
    }

    ops.encode_readout(&mut batch, bp, weights, scratch, m, readout)?;
    batch.commit_and_wait()?;
    Ok(())
}

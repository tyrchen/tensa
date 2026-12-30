//! Fixed-address GPU scratch workspace, paged decoder layer forward encoder, and GPU sampling
//! dispatchers for [`super::ContinuousBatchEngine`] (`clade:RFC-172`, `clade:DES-581`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_ops::{
    ArgmaxRowsParams, GumbelMaxRowsParams, PAGED_KV_BLOCK_SIZE, PagedGqaDecodeParams,
    PagedKvScatterParams, SharedPagedInferOps, recommended_argmax_blocks,
};

use super::types::MAX_DEQUANT_SCRATCH_BYTES;
use crate::{
    error::{LmTrainError, Result},
    lora::RopeCache,
    model::{CausalDecoderLayer, CausalLmModel},
    paged_kv::{KvCacheDType, PagedKvCache},
};

/// Reusable GPU scratch and fixed-address slot tables owned by [`ContinuousBatchEngine`].
pub(super) struct BatchWorkspace<B: Backend> {
    pub(super) scratch_cap: usize,
    pub(super) max_blocks_per_seq: usize,
    pub(super) argmax_blocks: u32,
    // Activation scratch sized to `scratch_cap` rows (fixed GPU addresses)
    pub(super) h_a: B::Buffer,
    pub(super) h_b: B::Buffer,
    pub(super) x_norm: B::Buffer,
    pub(super) q_raw: B::Buffer,
    pub(super) q_normed: B::Buffer,
    pub(super) q_rot: B::Buffer,
    pub(super) k_raw: B::Buffer,
    pub(super) k_normed: B::Buffer,
    pub(super) k_rot: B::Buffer,
    pub(super) v_tmp: B::Buffer,
    pub(super) attn_out: B::Buffer,
    pub(super) o_out: B::Buffer,
    pub(super) h_mid: B::Buffer,
    pub(super) mlp_norm: B::Buffer,
    pub(super) gate: B::Buffer,
    pub(super) up: B::Buffer,
    pub(super) mlp_act: B::Buffer,
    pub(super) down_out: B::Buffer,
    pub(super) dequant_w_scratch: Option<B::Buffer>,
    // Readout + sampling buffers (sized to `max_seqs` rows)
    pub(super) gathered_hidden: B::Buffer,
    pub(super) final_hidden: B::Buffer,
    pub(super) logits_dev: B::Buffer,
    pub(super) partial_vals: B::Buffer,
    pub(super) partial_idxs: B::Buffer,
    // Fixed-address host-mirrored slot tables for bucketed CUDA Graph decode
    pub(super) decode_token_ids: B::Buffer,
    pub(super) decode_pos_ids: B::Buffer,
    pub(super) decode_slot_mapping: B::Buffer,
    pub(super) decode_block_tables: B::Buffer,
    pub(super) decode_seq_lens: B::Buffer,
    pub(super) decode_query_seq_idx: B::Buffer,
    pub(super) decode_out_ids: B::Buffer,
    // Host-mirrored metadata buffers for chunked prefill (sized to `scratch_cap` / `max_seqs`)
    pub(super) prefill_token_ids: B::Buffer,
    pub(super) prefill_pos_ids: B::Buffer,
    pub(super) prefill_slot_mapping: B::Buffer,
    pub(super) prefill_block_tables: B::Buffer,
    pub(super) prefill_query_seq_idx: B::Buffer,
    pub(super) prefill_query_kv_len: B::Buffer,
    pub(super) prefill_gather_indices: B::Buffer,
    pub(super) prefill_out_ids: B::Buffer,
}

impl<B: Backend> BatchWorkspace<B> {
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn allocate(
        dev: &B,
        model: &CausalLmModel<B>,
        max_seqs: usize,
        scratch_cap: usize,
        max_blocks_per_seq: usize,
    ) -> Result<Self> {
        let cfg = &model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let argmax_blocks = recommended_argmax_blocks(vocab);

        let dequant_w_scratch =
            if model.is_cuda && model.layers.iter().any(|l| l.has_quant_weights()) {
                let max_w_elems = (q_dim * d).max(kv_dim * d).max(inter * d);
                let bytes = max_w_elems.saturating_mul(2);
                if bytes <= MAX_DEQUANT_SCRATCH_BYTES {
                    Some(dev.alloc_buffer(bytes, Placement::Device)?)
                } else {
                    None
                }
            } else {
                None
            };

        let mut decode_query_seq_idx = dev.alloc_buffer(max_seqs * 4, Placement::Host)?;
        {
            let idxs: Vec<u32> = (0..max_seqs).map(|i| i as u32).collect();
            decode_query_seq_idx.write_slice(&idxs)?;
        }

        Ok(Self {
            scratch_cap,
            max_blocks_per_seq,
            argmax_blocks,
            h_a: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            h_b: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            q_raw: dev.alloc_buffer(scratch_cap * q_dim * 2, Placement::Device)?,
            q_normed: dev.alloc_buffer(scratch_cap * q_dim * 2, Placement::Device)?,
            q_rot: dev.alloc_buffer(scratch_cap * q_dim * 2, Placement::Device)?,
            k_raw: dev.alloc_buffer(scratch_cap * kv_dim * 2, Placement::Device)?,
            k_normed: dev.alloc_buffer(scratch_cap * kv_dim * 2, Placement::Device)?,
            k_rot: dev.alloc_buffer(scratch_cap * kv_dim * 2, Placement::Device)?,
            v_tmp: dev.alloc_buffer(scratch_cap * kv_dim * 2, Placement::Device)?,
            attn_out: dev.alloc_buffer(scratch_cap * q_dim * 2, Placement::Device)?,
            o_out: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            h_mid: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            mlp_norm: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            gate: dev.alloc_buffer(scratch_cap * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(scratch_cap * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(scratch_cap * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            dequant_w_scratch,
            gathered_hidden: dev.alloc_buffer(max_seqs * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(max_seqs * d * 2, Placement::Device)?,
            logits_dev: dev.alloc_buffer(max_seqs * vocab * 2, Placement::Device)?,
            partial_vals: dev
                .alloc_buffer(max_seqs * (argmax_blocks as usize) * 4, Placement::Device)?,
            partial_idxs: dev
                .alloc_buffer(max_seqs * (argmax_blocks as usize) * 4, Placement::Device)?,
            decode_token_ids: dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            decode_pos_ids: dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            decode_slot_mapping: dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            decode_block_tables: dev
                .alloc_buffer(max_seqs * max_blocks_per_seq * 4, Placement::Host)?,
            decode_seq_lens: dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            decode_query_seq_idx,
            decode_out_ids: dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            prefill_token_ids: dev.alloc_buffer(scratch_cap * 4, Placement::Host)?,
            prefill_pos_ids: dev.alloc_buffer(scratch_cap * 4, Placement::Host)?,
            prefill_slot_mapping: dev.alloc_buffer(scratch_cap * 4, Placement::Host)?,
            prefill_block_tables: dev
                .alloc_buffer(max_seqs * max_blocks_per_seq * 4, Placement::Host)?,
            prefill_query_seq_idx: dev.alloc_buffer(scratch_cap * 4, Placement::Host)?,
            prefill_query_kv_len: dev.alloc_buffer(scratch_cap * 4, Placement::Host)?,
            prefill_gather_indices: dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            prefill_out_ids: dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
        })
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.h_a.len_bytes()
            + self.h_b.len_bytes()
            + self.x_norm.len_bytes()
            + self.q_raw.len_bytes()
            + self.q_normed.len_bytes()
            + self.q_rot.len_bytes()
            + self.k_raw.len_bytes()
            + self.k_normed.len_bytes()
            + self.k_rot.len_bytes()
            + self.v_tmp.len_bytes()
            + self.attn_out.len_bytes()
            + self.o_out.len_bytes()
            + self.h_mid.len_bytes()
            + self.mlp_norm.len_bytes()
            + self.gate.len_bytes()
            + self.up.len_bytes()
            + self.mlp_act.len_bytes()
            + self.down_out.len_bytes()
            + self
                .dequant_w_scratch
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
            + self.gathered_hidden.len_bytes()
            + self.final_hidden.len_bytes()
            + self.logits_dev.len_bytes()
            + self.partial_vals.len_bytes()
            + self.partial_idxs.len_bytes()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum SamplingFastPath {
    Greedy,
    GumbelMax { inv_temp: f32, seed: u64 },
    HostGeneral,
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub(super) fn encode_gpu_sampling<B: Backend>(
    paged_ops: &SharedPagedInferOps<B>,
    ws: &BatchWorkspace<B>,
    batch: &mut B::Batch,
    out_ids: B::View<'_>,
    rows: usize,
    vocab: usize,
    softcap: f32,
    fast_path: SamplingFastPath,
    step: u32,
) -> Result<()> {
    let am_p = ArgmaxRowsParams {
        rows: rows as u32,
        vocab_size: vocab as u32,
        num_blocks: ws.argmax_blocks,
        softcap,
    };
    match fast_path {
        SamplingFastPath::Greedy => {
            paged_ops.argmax_rows_stage1_bf16(
                batch,
                ws.logits_dev.view(),
                ws.partial_vals.view(),
                ws.partial_idxs.view(),
                am_p,
            )?;
            batch.barrier()?;
            paged_ops.argmax_rows_stage2_f32(
                batch,
                ws.partial_vals.view(),
                ws.partial_idxs.view(),
                out_ids,
                am_p,
            )?;
        }
        SamplingFastPath::GumbelMax { inv_temp, seed } => {
            let gm_p = GumbelMaxRowsParams {
                rows: rows as u32,
                vocab_size: vocab as u32,
                num_blocks: ws.argmax_blocks,
                inv_temp,
                softcap,
                seed_lo: seed as u32,
                seed_hi: (seed >> 32) as u32,
                step,
            };
            paged_ops.gumbel_max_rows_stage1_bf16(
                batch,
                ws.logits_dev.view(),
                ws.partial_vals.view(),
                ws.partial_idxs.view(),
                gm_p,
            )?;
            batch.barrier()?;
            paged_ops.argmax_rows_stage2_f32(
                batch,
                ws.partial_vals.view(),
                ws.partial_idxs.view(),
                out_ids,
                am_p,
            )?;
        }
        SamplingFastPath::HostGeneral => {}
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]
pub(super) fn encode_paged_decoder_layer<B: Backend>(
    model: &CausalLmModel<B>,
    paged_ops: &SharedPagedInferOps<B>,
    layer: &CausalDecoderLayer<B>,
    rope: &RopeCache<B>,
    kv_cache: &PagedKvCache<B>,
    ws: &BatchWorkspace<B>,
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

    // 1. Pre-attention RMSNorm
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

    // 2. Q / K / V projections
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

    // 3. Optional per-head QK RMSNorm (Qwen3 / Gemma 3 / Hunyuan)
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

    // 4. RoPE forward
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

    // 5. Scatter K/V into paged block pools + Fused Paged GQA Attention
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

    match kv_cache.kv_dtype() {
        KvCacheDType::Bf16 => {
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
            )?;
            batch.barrier()?;
        }
        KvCacheDType::Fp8E4M3 => {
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
            paged_ops.paged_gqa_decode_fp8(
                batch,
                ws.q_rot.view(),
                kv_cache.k_pool(layer_idx).view(),
                kv_cache.v_pool(layer_idx).view(),
                ks.view(),
                vs.view(),
                block_tables,
                query_seq_idx,
                query_kv_len,
                ws.attn_out.view(),
                attn_p,
            )?;
            batch.barrier()?;
        }
    }

    // 6. O-proj + optional Gemma 2/3 post-attention RMSNorm + residual add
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
    let o_post = if let Some(ref post_attn) = layer.post_attention_subnorm {
        ops.rmsnorm_bf16(
            batch,
            ws.o_out.view(),
            post_attn.view(),
            ws.mlp_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ws.mlp_norm.view()
    } else {
        ws.o_out.view()
    };
    ops.add_scaled_bf16(batch, h_in, o_post, ws.h_mid.view(), 1.0, s * d)?;
    batch.barrier()?;

    // 7. Pre-MLP RMSNorm
    ops.rmsnorm_bf16(
        batch,
        ws.h_mid.view(),
        layer.post_attention_layernorm.view(),
        ws.mlp_norm.view(),
        s,
        d,
        cfg.rms_norm_eps,
    )?;
    batch.barrier()?;

    // 8. Gate + Up projections + SwiGLU / GeGLU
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

    // 9. Down projection + optional Gemma 2/3 post-FFN RMSNorm + residual add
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
    let down_post = if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
        ops.rmsnorm_bf16(
            batch,
            ws.down_out.view(),
            post_ffn.view(),
            ws.x_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
        ws.x_norm.view()
    } else {
        ws.down_out.view()
    };
    ops.add_scaled_bf16(batch, ws.h_mid.view(), down_post, h_out, 1.0, s * d)?;
    batch.barrier()?;
    Ok(())
}

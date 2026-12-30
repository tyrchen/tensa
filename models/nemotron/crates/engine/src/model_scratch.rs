//! Pre-allocated bounded GPU scratch buffers (`NemotronScratch<B>`) reused across all prefill
//! chunks and decode steps (zero per-step allocations) (`clade:RFC-160`).
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer, DeviceKind, Placement};
use tensa_ops::{
    LM_HEAD_ARGMAX_MAX_TGS, LOGITS_TOPK_CHUNK_SIZE, LOGITS_TOPK_MAX_K, MAMBA2_MAX_CHUNK_SIZE,
    NVFP_MOE_TILE_BYTES, nvfp4_dense_preq_scratch_bytes, nvfp4_moe_preq_scratch_bytes,
};

use crate::{
    config::{NemotronConfig, NemotronSchedule},
    error::Result,
};

/// Default Chunked SSD chunks materialized per window on Metal (`4 * 128 = 512` tokens).
pub(crate) const MAX_CHUNKS_PER_WINDOW: usize = 4;

/// CUDA Chunked SSD chunks materialized per window (`20 * 128 = 2560` tokens): executes full
/// 2304-token prefills in ONE single SSD wave instead of 5 separate windows (5x fewer launches and
/// full 188-SM occupancy on Blackwell).
pub(crate) const CUDA_MAX_CHUNKS_PER_WINDOW: usize = 20;

/// Maximum Split-KV FlashDecoding partitions for `T == 1` long-context decode.
pub(crate) const MAX_KV_SPLITS: usize = 64;

/// Maximum tokens verified simultaneously during zero-replay speculative decoding (`1 + 3` drafts,
/// hitting register-tiled `qmv_affine_4b_smallm` for `2 <= M <= 4`).
pub(crate) const MAX_SPEC_VERIFY_TOKENS: usize = 4;

/// Maximum concurrent sequences decoded together in one continuous-batching step
/// (`decode_batch_topk`).
pub const MAX_BATCH_DECODE_TOKENS: usize = 32;

/// Pre-allocated bounded GPU scratch buffers reused across all prefill chunks and decode steps.
#[derive(Debug)]
pub(crate) struct NemotronScratch<B: Backend> {
    pub max_chunk: usize,
    pub max_ssd_chunks: usize,
    pub token_ids_host: B::Buffer,
    pub hidden_bf16: B::Buffer,
    pub norm_bf16: B::Buffer,
    pub delta_bf16: B::Buffer,
    // Mamba-2 scratch
    pub mamba_in_proj_bf16: B::Buffer,
    pub mamba_x_bc_bf16: B::Buffer,
    pub mamba_y_f32: B::Buffer,
    pub mamba_normed_bf16: B::Buffer,
    pub mamba_dt_f32: B::Buffer,
    pub mamba_acs_f32: B::Buffer,
    pub mamba_chunk_states_f32: B::Buffer,
    pub mamba_ssm_f32_tmp: B::Buffer,
    // MoE scratch
    pub moe_router_logits_bf16: B::Buffer,
    pub moe_topk_idx_u32: B::Buffer,
    pub moe_topk_w_f32: B::Buffer,
    pub moe_inter_bf16: B::Buffer,
    pub moe_out_f32: B::Buffer,
    pub moe_tiles_buf: B::Buffer,
    pub moe_tile_count_buf: B::Buffer,
    pub moe_partial_out_f32: B::Buffer,
    pub moe_w4a4_preq_buf: B::Buffer,
    pub dense_w4a4_preq_buf: B::Buffer,
    pub norm_fp4_buf: B::Buffer,
    pub moe_shared_inter_bf16: B::Buffer,
    pub moe_shared_out_bf16: B::Buffer,
    // Attention scratch
    pub attn_q_bf16: B::Buffer,
    pub attn_k_bf16: B::Buffer,
    pub attn_v_bf16: B::Buffer,
    pub attn_out_bf16: B::Buffer,
    pub attn_split_o_f32: B::Buffer,
    pub attn_split_lse_f32: B::Buffer,
    pub attn_start_pos_host: B::Buffer,
    pub attn_kv_lens_host: B::Buffer,
    // Dense MLP scratch (optional `-` blocks)
    pub mlp_inter_bf16: B::Buffer,
    // LM-head, argmax & GPU Top-K readout scratch (sized for up to MAX_SPEC_VERIFY_TOKENS rows)
    pub logits_bf16: B::Buffer,
    pub logits_f32_host: B::Buffer,
    pub argmax_partial_vals: B::Buffer,
    pub argmax_partial_idxs: B::Buffer,
    pub argmax_out_host: B::Buffer,
    pub topk_partial_vals: B::Buffer,
    pub topk_partial_idxs: B::Buffer,
    pub topk_out_vals_host: B::Buffer,
    pub topk_out_idxs_host: B::Buffer,
}

impl<B: Backend> NemotronScratch<B> {
    pub(crate) fn new(
        dev: &B,
        cfg: &NemotronConfig,
        schedule: &NemotronSchedule,
        max_chunk: usize,
    ) -> Result<Self> {
        let t = max_chunk.max(1);
        let d = cfg.hidden_size;
        let alloc_dev = |bytes: usize| dev.alloc_zeroed_buffer(bytes.max(64), Placement::Device);
        let alloc_host = |bytes: usize| dev.alloc_zeroed_buffer(bytes.max(64), Placement::Host);

        let max_ssd_chunks = if dev.caps().kind == DeviceKind::Cuda && t >= 512 {
            CUDA_MAX_CHUNKS_PER_WINDOW
        } else {
            MAX_CHUNKS_PER_WINDOW
        };
        let (
            mamba_in_proj_bf16,
            mamba_x_bc_bf16,
            mamba_y_f32,
            mamba_normed_bf16,
            mamba_dt_f32,
            mamba_acs_f32,
            mamba_chunk_states_f32,
            mamba_ssm_f32_tmp,
        ) = if schedule.num_mamba > 0 {
            let chunk_q = cfg.chunk_size.clamp(1, MAMBA2_MAX_CHUNK_SIZE);
            let win_chunks = t.div_ceil(chunk_q).clamp(1, max_ssd_chunks);
            let win_tokens = (win_chunks * chunk_q).min(t).max(1);
            let one_state_f32 = cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size * 4;
            (
                alloc_dev(t * cfg.mamba_in_proj_dim() * 2)?,
                alloc_dev(t * cfg.mamba_conv_dim() * 2)?,
                alloc_dev(t * cfg.mamba_d_inner() * 4)?,
                alloc_dev(t * cfg.mamba_d_inner() * 2)?,
                alloc_dev(win_tokens * cfg.mamba_num_heads * 4)?,
                alloc_dev(win_tokens * cfg.mamba_num_heads * 4)?,
                alloc_dev(win_chunks * one_state_f32)?,
                alloc_dev(one_state_f32)?,
            )
        } else {
            (
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
            )
        };

        let (
            moe_router_logits_bf16,
            moe_topk_idx_u32,
            moe_topk_w_f32,
            moe_inter_bf16,
            moe_out_f32,
            moe_tiles_buf,
            moe_tile_count_buf,
            moe_partial_out_f32,
            moe_w4a4_preq_buf,
            moe_shared_inter_bf16,
            moe_shared_out_bf16,
        ) = if schedule.num_moe > 0 {
            let e = cfg.n_routed_experts;
            let k = cfg.num_experts_per_tok;
            let pairs = t * k;
            let i_sh = if cfg.n_shared_experts == 1 {
                cfg.moe_shared_expert_intermediate_size
            } else {
                1
            };
            let preq_bytes = if dev.caps().kind == DeviceKind::Cuda {
                nvfp4_moe_preq_scratch_bytes(t, pairs, d, cfg.moe_intermediate_size)
            } else {
                64
            };
            (
                alloc_dev(t * e * 2)?,
                alloc_dev(pairs * 4)?,
                alloc_dev(pairs * 4)?,
                alloc_dev(pairs * cfg.moe_intermediate_size * 2)?,
                alloc_dev(t * d * 4)?,
                alloc_dev(pairs * NVFP_MOE_TILE_BYTES)?,
                alloc_dev(64)?,
                alloc_dev(pairs * d * 4)?,
                alloc_dev(preq_bytes)?,
                alloc_dev(t * i_sh * 2)?,
                alloc_dev(t * d * 2)?,
            )
        } else {
            (
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
            )
        };

        let (
            attn_q_bf16,
            attn_k_bf16,
            attn_v_bf16,
            attn_out_bf16,
            attn_split_o_f32,
            attn_split_lse_f32,
        ) = if schedule.num_attention > 0 {
            let hq = cfg.num_attention_heads;
            let hkv = cfg.num_key_value_heads;
            let hd = cfg.head_dim;
            (
                alloc_dev(t * hq * hd * 2)?,
                alloc_dev(t * hkv * hd * 2)?,
                alloc_dev(t * hkv * hd * 2)?,
                alloc_dev(t * hq * hd * 2)?,
                alloc_dev(MAX_BATCH_DECODE_TOKENS * hq * MAX_KV_SPLITS * hd * 4)?,
                alloc_dev(MAX_BATCH_DECODE_TOKENS * hq * MAX_KV_SPLITS * 2 * 4)?,
            )
        } else {
            (
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
                alloc_dev(64)?,
            )
        };

        let mlp_inter_bf16 = if schedule.num_mlp > 0 {
            alloc_dev(t * cfg.intermediate_size * 2)?
        } else {
            alloc_dev(64)?
        };

        let max_dense_k = d
            .max(cfg.mamba_d_inner())
            .max(cfg.num_attention_heads * cfg.head_dim)
            .max(cfg.moe_shared_expert_intermediate_size)
            .max(cfg.intermediate_size);
        let dense_w4a4_preq_buf = if dev.caps().kind == DeviceKind::Cuda {
            alloc_dev(nvfp4_dense_preq_scratch_bytes(t, max_dense_k))?
        } else {
            alloc_dev(64)?
        };
        let norm_fp4_buf = if dev.caps().kind == DeviceKind::Cuda {
            alloc_dev(nvfp4_dense_preq_scratch_bytes(t, d))?
        } else {
            alloc_dev(64)?
        };

        let max_rows = MAX_BATCH_DECODE_TOKENS.max(MAX_SPEC_VERIFY_TOKENS);
        let topk_chunks = cfg.vocab_size.div_ceil(LOGITS_TOPK_CHUNK_SIZE).max(1);
        let topk_part_bytes = max_rows * topk_chunks * LOGITS_TOPK_MAX_K * 4;
        let topk_out_bytes = max_rows * LOGITS_TOPK_MAX_K * 4;

        Ok(Self {
            max_chunk: t,
            max_ssd_chunks,
            token_ids_host: alloc_host(t * 4)?,
            hidden_bf16: alloc_dev(t * d * 2)?,
            norm_bf16: alloc_dev(t * d * 2)?,
            delta_bf16: alloc_dev(t * d * 2)?,
            mamba_in_proj_bf16,
            mamba_x_bc_bf16,
            mamba_y_f32,
            mamba_normed_bf16,
            mamba_dt_f32,
            mamba_acs_f32,
            mamba_chunk_states_f32,
            mamba_ssm_f32_tmp,
            moe_router_logits_bf16,
            moe_topk_idx_u32,
            moe_topk_w_f32,
            moe_inter_bf16,
            moe_out_f32,
            moe_tiles_buf,
            moe_tile_count_buf,
            moe_partial_out_f32,
            moe_w4a4_preq_buf,
            dense_w4a4_preq_buf,
            norm_fp4_buf,
            moe_shared_inter_bf16,
            moe_shared_out_bf16,
            attn_q_bf16,
            attn_k_bf16,
            attn_v_bf16,
            attn_out_bf16,
            attn_split_o_f32,
            attn_split_lse_f32,
            attn_start_pos_host: alloc_host(MAX_BATCH_DECODE_TOKENS * 4)?,
            attn_kv_lens_host: alloc_host(MAX_BATCH_DECODE_TOKENS * 4)?,
            mlp_inter_bf16,
            logits_bf16: alloc_dev(max_rows * cfg.vocab_size * 2)?,
            logits_f32_host: alloc_host(cfg.vocab_size * 4)?,
            argmax_partial_vals: alloc_dev(LM_HEAD_ARGMAX_MAX_TGS * 4)?,
            argmax_partial_idxs: alloc_dev(LM_HEAD_ARGMAX_MAX_TGS * 4)?,
            argmax_out_host: alloc_host(64)?,
            topk_partial_vals: alloc_dev(topk_part_bytes)?,
            topk_partial_idxs: alloc_dev(topk_part_bytes)?,
            topk_out_vals_host: alloc_host(topk_out_bytes)?,
            topk_out_idxs_host: alloc_host(topk_out_bytes)?,
        })
    }

    pub(crate) fn memory_bytes(&self) -> u64 {
        let bufs: [&B::Buffer; 43] = [
            &self.token_ids_host,
            &self.hidden_bf16,
            &self.norm_bf16,
            &self.delta_bf16,
            &self.mamba_in_proj_bf16,
            &self.mamba_x_bc_bf16,
            &self.mamba_y_f32,
            &self.mamba_normed_bf16,
            &self.mamba_dt_f32,
            &self.mamba_acs_f32,
            &self.mamba_chunk_states_f32,
            &self.mamba_ssm_f32_tmp,
            &self.moe_router_logits_bf16,
            &self.moe_topk_idx_u32,
            &self.moe_topk_w_f32,
            &self.moe_inter_bf16,
            &self.moe_out_f32,
            &self.moe_tiles_buf,
            &self.moe_tile_count_buf,
            &self.moe_partial_out_f32,
            &self.moe_w4a4_preq_buf,
            &self.dense_w4a4_preq_buf,
            &self.norm_fp4_buf,
            &self.moe_shared_inter_bf16,
            &self.moe_shared_out_bf16,
            &self.attn_q_bf16,
            &self.attn_k_bf16,
            &self.attn_v_bf16,
            &self.attn_out_bf16,
            &self.attn_split_o_f32,
            &self.attn_split_lse_f32,
            &self.attn_start_pos_host,
            &self.attn_kv_lens_host,
            &self.mlp_inter_bf16,
            &self.logits_bf16,
            &self.logits_f32_host,
            &self.argmax_partial_vals,
            &self.argmax_partial_idxs,
            &self.argmax_out_host,
            &self.topk_partial_vals,
            &self.topk_partial_idxs,
            &self.topk_out_vals_host,
            &self.topk_out_idxs_host,
        ];
        bufs.iter().map(|b| b.len_bytes() as u64).sum()
    }
}

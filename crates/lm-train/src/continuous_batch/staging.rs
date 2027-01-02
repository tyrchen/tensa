//! Reusable zero-allocation host staging buffers, dirty-tracked decode block-table state, and
//! typed prefill/decode attention dispatch metadata for [`super::ContinuousBatchEngine`]
//! (`clade:RES-312` Wave 3A).
#![forbid(unsafe_code)]

use tensa_core::{Backend, DeviceBuffer};
use tensa_ops::{PAGED_KV_BLOCK_SIZE, PAGED_SCATTER_SKIP_SLOT, SharedPagedInferOps};

use super::{
    types::BatchRequest,
    workspace::{BatchWorkspace, SamplingFastPath},
};
use crate::{
    error::{LmTrainError, Result},
    lora::SplitMix64,
    model::CausalLmModel,
    paged_kv::{BlockLease, KvCacheDType, PagedKvCache},
    prefix_cache::BlockHash,
    sampler::SamplingParams,
};

pub(super) struct PendingEntry {
    pub(super) request_id: u64,
    pub(super) req: BatchRequest,
}

pub(super) struct SequenceState {
    pub(super) request_id: u64,
    pub(super) prompt_ids: Vec<u32>,
    pub(super) completion_ids: Vec<u32>,
    pub(super) params: SamplingParams,
    pub(super) seed: u64,
    pub(super) rng: SplitMix64,
    pub(super) leases: Vec<BlockLease>,
    pub(super) block_hashes: Vec<Option<BlockHash>>,
    pub(super) cached_prompt_tokens: usize,
    pub(super) prefill_cursor: usize,
    pub(super) kv_len: usize,
    pub(super) pending_decode_token: Option<u32>,
}

impl SequenceState {
    pub(super) fn to_batch_request(&self) -> BatchRequest {
        BatchRequest {
            prompt_ids: self.prompt_ids.clone(),
            params: self.params.clone(),
            seed: self.seed,
        }
    }

    pub(super) const fn is_prefilling(&self) -> bool {
        self.prefill_cursor < self.prompt_ids.len()
    }

    pub(super) fn max_allowed_completion(&self, max_model_len: usize) -> usize {
        let room = max_model_len.saturating_sub(self.prompt_ids.len());
        self.params.max_new_tokens.min(room).max(1)
    }
}

pub(super) fn classify_sampling_fast_path(seqs: &[&SequenceState]) -> SamplingFastPath {
    if seqs.is_empty() {
        return SamplingFastPath::Greedy;
    }
    if seqs.iter().all(|s| s.params.temperature == 0.0) {
        return SamplingFastPath::Greedy;
    }
    let first = &seqs[0];
    let uniform_gumbel = first.params.temperature > 0.0
        && first.params.top_k == 0
        && first.params.top_p >= 1.0
        && seqs.iter().all(|s| {
            (s.params.temperature - first.params.temperature).abs() <= f32::EPSILON
                && s.params.top_k == 0
                && s.params.top_p >= 1.0
                && s.seed == first.seed
        });
    if uniform_gumbel {
        SamplingFastPath::GumbelMax {
            inv_temp: 1.0 / first.params.temperature,
            seed: first.seed,
        }
    } else {
        SamplingFastPath::HostGeneral
    }
}

pub(super) fn publish_completed_prompt_blocks<B: Backend>(
    kv_cache: &PagedKvCache<B>,
    seq: &mut SequenceState,
) {
    let full_blocks = seq.prefill_cursor / PAGED_KV_BLOCK_SIZE;
    for blk in 0..full_blocks {
        if blk >= seq.leases.len() || blk >= seq.block_hashes.len() {
            break;
        }
        if seq.block_hashes[blk].is_some() {
            continue;
        }
        let prev = if blk == 0 {
            None
        } else {
            let Some(h) = seq.block_hashes[blk - 1] else {
                break;
            };
            Some(h)
        };
        let chunk = &seq.prompt_ids[blk * PAGED_KV_BLOCK_SIZE..(blk + 1) * PAGED_KV_BLOCK_SIZE];
        if let Some(hash) = kv_cache.compute_block_hash(prev, chunk) {
            let _ = kv_cache.publish_block(&seq.leases[blk], hash);
            seq.block_hashes[blk] = Some(hash);
        }
    }
}

/// Per-sequence slice packed into a chunked-prefill batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PrefillSeqSpan {
    /// Index into `ContinuousBatchEngine::active`.
    pub(super) active_idx: usize,
    /// Local row index inside `prefill_block_tables`.
    pub(super) seq_idx: u32,
    /// Starting token row inside packed `q_rot` / `attn_out`.
    pub(super) q_offset: u32,
    /// Number of query rows packed for this sequence in the current chunk.
    pub(super) q_len: u32,
    /// Total KV length (`prefix + q_len`) after scattering this chunk.
    pub(super) kv_len: u32,
    /// Updated `prefill_cursor` after this chunk finishes.
    pub(super) new_cursor: usize,
    /// Final token row in the packed batch if this chunk finishes the sequence's prompt.
    pub(super) done_row: Option<u32>,
}

/// Typed attention dispatch mode selected per prefill or decode step.
#[derive(Debug, Clone, Copy)]
pub(super) enum LayerAttentionMode<'a> {
    /// Standard paged decode / fallback attention (`paged_gqa_decode_bf16` or Split-KV).
    PagedDecode,
    /// Single-sequence cold prefill (`cached_prefix == 0`) routed directly to SM80+/Metal FA2.
    ColdFa2Single { q_len: usize },
    /// Multi-sequence cold prefill (`cached_prefix == 0`) routed to single-launch Varlen FA2.
    ColdFa2Varlen {
        total_tokens: usize,
        num_seqs: usize,
        max_seqlen: usize,
    },
    /// Prefix-cached / chunked prefill routed to SM80+ Tensor Core paged FA2 per sequence span.
    WarmPagedFa2 { spans: &'a [PrefillSeqSpan] },
}

impl LayerAttentionMode<'_> {
    /// Returns `true` when contiguous rotated keys (`ws.k_rot`) must be materialized for direct
    /// non-paged FA2 attention in addition to scattering into the paged KV pool.
    #[must_use]
    pub(super) const fn needs_contiguous_k_rot(self) -> bool {
        matches!(
            self,
            Self::ColdFa2Single { .. } | Self::ColdFa2Varlen { .. }
        )
    }
}

/// Pre-allocated host staging vectors eliminating per-step heap allocations and redundant
/// `decode_block_tables` H2D copies (`clade:RES-312` Wave 3A).
#[derive(Debug)]
pub(super) struct HostStaging {
    max_seqs: usize,
    // Prefill staging
    pub(super) prefill_token_ids: Vec<i32>,
    pub(super) prefill_pos_ids: Vec<u32>,
    pub(super) prefill_slot_mapping: Vec<u32>,
    pub(super) prefill_query_seq_idx: Vec<u32>,
    pub(super) prefill_query_kv_len: Vec<u32>,
    pub(super) prefill_block_tables: Vec<u32>,
    pub(super) prefill_cu_seqlens: Vec<u32>,
    pub(super) prefill_spans: Vec<PrefillSeqSpan>,
    pub(super) prefill_done_active_indices: Vec<usize>,
    pub(super) prefill_gather_indices: Vec<u32>,
    // Decode staging + per-slot dirty tracking (full-buffer overwrites avoid partial Tier-2 D2H
    // coherence stalls on CUDA!)
    pub(super) decode_token_ids: Vec<i32>,
    pub(super) decode_pos_ids: Vec<u32>,
    pub(super) decode_slot_mapping: Vec<u32>,
    pub(super) decode_seq_lens: Vec<u32>,
    pub(super) decode_block_tables: Vec<u32>,
    pub(super) decode_active_indices: Vec<usize>,
    pub(super) decode_block_tables_dirty: [bool; 2],
    pub(super) last_decode_bucket: [usize; 2],
}

impl HostStaging {
    pub(super) fn new(max_seqs: usize, scratch_cap: usize, max_blocks_per_seq: usize) -> Self {
        let prefill_init = scratch_cap.min(512);
        Self {
            max_seqs,
            prefill_token_ids: Vec::with_capacity(prefill_init),
            prefill_pos_ids: Vec::with_capacity(prefill_init),
            prefill_slot_mapping: Vec::with_capacity(prefill_init),
            prefill_query_seq_idx: Vec::with_capacity(prefill_init),
            prefill_query_kv_len: Vec::with_capacity(prefill_init),
            prefill_block_tables: Vec::with_capacity(max_seqs.min(16) * max_blocks_per_seq),
            prefill_cu_seqlens: Vec::with_capacity(max_seqs + 1),
            prefill_spans: Vec::with_capacity(max_seqs.min(32)),
            prefill_done_active_indices: Vec::with_capacity(max_seqs.min(32)),
            prefill_gather_indices: Vec::with_capacity(max_seqs.min(32)),
            decode_token_ids: Vec::with_capacity(max_seqs),
            decode_pos_ids: Vec::with_capacity(max_seqs),
            decode_slot_mapping: Vec::with_capacity(max_seqs),
            decode_seq_lens: Vec::with_capacity(max_seqs),
            decode_block_tables: Vec::with_capacity(max_seqs * max_blocks_per_seq),
            decode_active_indices: Vec::with_capacity(max_seqs),
            decode_block_tables_dirty: [true; 2],
            last_decode_bucket: [0; 2],
        }
    }

    /// Marks `decode_block_tables` dirty for both double-buffer slots so each slot refreshes and
    /// uploads its fixed-address device block table on next use.
    pub(super) const fn mark_decode_block_tables_dirty(&mut self) {
        self.decode_block_tables_dirty = [true; 2];
    }

    /// Clears all prefill staging vectors while retaining their heap capacity.
    pub(super) fn clear_prefill(&mut self) {
        self.prefill_token_ids.clear();
        self.prefill_pos_ids.clear();
        self.prefill_slot_mapping.clear();
        self.prefill_query_seq_idx.clear();
        self.prefill_query_kv_len.clear();
        self.prefill_block_tables.clear();
        self.prefill_cu_seqlens.clear();
        self.prefill_spans.clear();
        self.prefill_done_active_indices.clear();
        self.prefill_gather_indices.clear();
    }

    /// Resets per-step decode staging vectors to full `max_seqs` capacity with CUDA-Graph-safe
    /// padding defaults (guaranteeing `full_overwrite == true` on CUDA Tier-2 `Placement::Host`
    /// mirrors so `write_slice` never triggers a hidden synchronous D2H copy) and returns `true`
    /// if `decode_block_tables[slot]` must be rebuilt and uploaded.
    pub(super) fn prepare_decode_step(
        &mut self,
        slot: usize,
        b_bucket: usize,
        max_blocks_per_seq: usize,
    ) -> bool {
        let cap = self.max_seqs;
        self.decode_token_ids.clear();
        self.decode_token_ids.resize(cap, 0);
        self.decode_pos_ids.clear();
        self.decode_pos_ids.resize(cap, 0);
        self.decode_slot_mapping.clear();
        self.decode_slot_mapping
            .resize(cap, PAGED_SCATTER_SKIP_SLOT);
        self.decode_seq_lens.clear();
        self.decode_seq_lens.resize(cap, 0);

        let needs_btab_upload =
            self.decode_block_tables_dirty[slot] || self.last_decode_bucket[slot] != b_bucket;
        if needs_btab_upload {
            self.decode_block_tables.clear();
            self.decode_block_tables.resize(cap * max_blocks_per_seq, 0);
        }
        needs_btab_upload
    }

    /// Selects the optimal BF16/FP8 prefill attention path (Cold single-seq FA2, Cold multi-seq
    /// Varlen FA2, Warm SM80+ BF16/FP8 Paged FA2, or fallback PagedDecode).
    #[must_use]
    pub(super) fn select_prefill_attention_mode<B: Backend>(
        &self,
        paged_ops: &SharedPagedInferOps<B>,
        kv_dtype: KvCacheDType,
        head_dim: usize,
        all_cold: bool,
        s_total: usize,
        max_seqlen: usize,
    ) -> LayerAttentionMode<'_> {
        let has_warm_fa2 = match kv_dtype {
            KvCacheDType::Bf16 => paged_ops.has_prefill_fa2_bf16(),
            KvCacheDType::Fp8E4M3 => paged_ops.has_prefill_fa2_fp8(),
        };
        if all_cold && s_total >= 8 {
            if self.prefill_spans.len() == 1 {
                LayerAttentionMode::ColdFa2Single { q_len: s_total }
            } else {
                LayerAttentionMode::ColdFa2Varlen {
                    total_tokens: s_total,
                    num_seqs: self.prefill_spans.len(),
                    max_seqlen,
                }
            }
        } else if !all_cold
            && has_warm_fa2
            && head_dim <= 128
            && self.prefill_spans.iter().all(|sp| sp.q_len >= 8)
            && (self.prefill_spans.len() <= 2
                || self.prefill_spans.iter().any(|sp| sp.kv_len > 128))
        {
            LayerAttentionMode::WarmPagedFa2 {
                spans: &self.prefill_spans,
            }
        } else {
            LayerAttentionMode::PagedDecode
        }
    }

    /// Uploads only the host staging slices required by `attn_mode` into `ws` using
    /// `dev.write_device_slice` so CUDA prefill metadata buffers (`Placement::Device`) stream
    /// exact slice lengths asynchronously with zero Tier-2 partial-write `copy_dtoh_sync` stalls.
    pub(super) fn upload_prefill<B: Backend>(
        &self,
        dev: &B,
        ws: &mut BatchWorkspace<B>,
        attn_mode: LayerAttentionMode<'_>,
        num_done: usize,
    ) -> Result<()> {
        dev.write_device_slice(&mut ws.prefill_token_ids, &self.prefill_token_ids)?;
        dev.write_device_slice(&mut ws.prefill_pos_ids, &self.prefill_pos_ids)?;
        dev.write_device_slice(&mut ws.prefill_slot_mapping, &self.prefill_slot_mapping)?;
        match attn_mode {
            LayerAttentionMode::ColdFa2Single { .. } => {}
            LayerAttentionMode::ColdFa2Varlen { .. } => {
                dev.write_device_slice(&mut ws.prefill_cu_seqlens, &self.prefill_cu_seqlens)?;
            }
            LayerAttentionMode::WarmPagedFa2 { .. } => {
                dev.write_device_slice(&mut ws.prefill_block_tables, &self.prefill_block_tables)?;
            }
            LayerAttentionMode::PagedDecode => {
                dev.write_device_slice(&mut ws.prefill_query_seq_idx, &self.prefill_query_seq_idx)?;
                dev.write_device_slice(&mut ws.prefill_query_kv_len, &self.prefill_query_kv_len)?;
                dev.write_device_slice(&mut ws.prefill_block_tables, &self.prefill_block_tables)?;
            }
        }
        if num_done > 0 {
            dev.write_device_slice(&mut ws.prefill_gather_indices, &self.prefill_gather_indices)?;
        }
        Ok(())
    }

    /// Uploads per-step decode metadata into double-buffer `slot` (`0` or `1`) and (only when
    /// dirty or bucket changed) `decode_block_tables[slot]`. Skips uploading `decode_token_ids`
    /// when tokens are chained directly on GPU from the previous step's `decode_out_ids`.
    pub(super) fn upload_decode<B: Backend>(
        &mut self,
        ws: &mut BatchWorkspace<B>,
        slot: usize,
        upload_token_ids: bool,
        needs_btab_upload: bool,
        b_bucket: usize,
    ) -> Result<()> {
        if upload_token_ids {
            write_i32_slice::<B>(&mut ws.decode_token_ids[slot], &self.decode_token_ids)?;
        }
        write_u32_slice::<B>(&mut ws.decode_pos_ids[slot], &self.decode_pos_ids)?;
        write_u32_slice::<B>(&mut ws.decode_slot_mapping[slot], &self.decode_slot_mapping)?;
        write_u32_slice::<B>(&mut ws.decode_seq_lens[slot], &self.decode_seq_lens)?;
        if needs_btab_upload {
            write_u32_slice::<B>(&mut ws.decode_block_tables[slot], &self.decode_block_tables)?;
            self.decode_block_tables_dirty[slot] = false;
            self.last_decode_bucket[slot] = b_bucket;
        }
        Ok(())
    }
}

pub(super) fn model_radix_fingerprint<B: Backend>(model: &CausalLmModel<B>) -> Vec<u8> {
    let cfg = &model.config;
    let src = model
        .source_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    format!(
        "{}:{}:{}:{}:{}:{}:{}:{}:{}:{src}",
        cfg.model_type,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_hidden_layers,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.vocab_size,
        model.memory_bytes(),
    )
    .into_bytes()
}

pub(super) fn write_u32_slice<B: Backend>(buf: &mut B::Buffer, data: &[u32]) -> Result<()> {
    buf.write_slice(data)?;
    Ok(())
}

pub(super) fn write_i32_slice<B: Backend>(buf: &mut B::Buffer, data: &[i32]) -> Result<()> {
    buf.write_slice(data)?;
    Ok(())
}

pub(super) fn read_u32_slice<B: Backend>(buf: &B::Buffer, len: usize) -> Result<Vec<u32>> {
    let src = buf.as_bytes()?;
    let need = len * 4;
    if src.len() < need {
        return Err(LmTrainError::Config(format!(
            "host mirror buffer too small for read: have {} B, need {need} B",
            src.len()
        )));
    }
    Ok(src[..need]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect())
}

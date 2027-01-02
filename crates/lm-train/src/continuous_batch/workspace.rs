//! Fixed-address GPU scratch workspace, paged decoder layer forward encoder, and GPU sampling
//! dispatchers for [`super::ContinuousBatchEngine`] (`clade:RFC-172`, `clade:DES-581`).
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, DeviceKind, PinnedHostBuffer, Placement};
use tensa_ops::{
    ArgmaxRowsParams, GumbelMaxRowsParams, PAGED_KV_BLOCK_SIZE, PAGED_SPLITKV_MAX_SPLITS,
    SharedPagedInferOps, recommended_argmax_blocks,
};

use super::{
    fused_weights::FusedModelWeights, layer::encode_paged_decoder_layer,
    staging::LayerAttentionMode, types::MAX_DEQUANT_SCRATCH_BYTES,
};
use crate::{
    config::CausalLmConfig,
    error::{LmTrainError, Result},
    lora::RopeCache,
    model::CausalLmModel,
    paged_kv::PagedKvCache,
    shared_bridge::SharedLoraOverlay,
};

/// Reusable GPU scratch and fixed-address slot tables owned by [`ContinuousBatchEngine`].
pub(super) struct BatchWorkspace<B: Backend> {
    pub(super) scratch_cap: usize,
    pub(super) max_blocks_per_seq: usize,
    pub(super) argmax_blocks: u32,
    pub(super) splitkv_max_queries: usize,
    // Fixed-address Split-KV FlashDecoding scratch buffers (`clade:RES-312`)
    pub(super) splitkv_m: B::Buffer,
    pub(super) splitkv_l: B::Buffer,
    pub(super) splitkv_o: B::Buffer,
    // Cold prefill FA2 / Varlen FA2 scratch (`[scratch_cap, n_heads]` LSE + `cu_seqlens`)
    pub(super) prefill_lse: B::Buffer,
    pub(super) prefill_cu_seqlens: B::Buffer,
    // Activation scratch sized to `scratch_cap` rows (fixed GPU addresses)
    pub(super) h_a: B::Buffer,
    pub(super) h_b: B::Buffer,
    pub(super) x_norm: B::Buffer,
    pub(super) qkv_raw: Option<B::Buffer>,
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
    pub(super) gate_up: Option<B::Buffer>,
    pub(super) gate: B::Buffer,
    pub(super) up: B::Buffer,
    pub(super) mlp_act: B::Buffer,
    pub(super) down_out: B::Buffer,
    pub(super) dequant_w_scratch: Option<B::Buffer>,
    pub(super) lora_u: Option<B::Buffer>,
    pub(super) lora_delta: Option<B::Buffer>,
    pub(super) lora_rank_cap: usize,
    // Readout + sampling buffers (sized to `max_seqs` rows)
    pub(super) gathered_hidden: B::Buffer,
    pub(super) final_hidden: B::Buffer,
    pub(super) logits_dev: B::Buffer,
    pub(super) partial_vals: B::Buffer,
    pub(super) partial_idxs: B::Buffer,
    // Double-buffered fixed-address slot tables for 1-step async CUDA Graph decode overlap.
    pub(super) decode_token_ids: [B::Buffer; 2],
    pub(super) decode_pos_ids: [B::Buffer; 2],
    pub(super) decode_slot_mapping: [B::Buffer; 2],
    pub(super) decode_block_tables: [B::Buffer; 2],
    pub(super) decode_seq_lens: [B::Buffer; 2],
    pub(super) decode_query_seq_idx: B::Buffer,
    /// Double-buffered sampled decode token IDs (`Placement::Device` on CUDA for non-blocking
    /// `transfer_stream` pinned D2H readback; `Placement::Host` on CPU/Metal).
    pub(super) decode_out_ids: [B::Buffer; 2],
    /// Page-locked host staging buffer for zero-compute-stall CUDA `transfer_stream` D2H readback.
    pub(super) decode_out_pinned: Option<PinnedHostBuffer>,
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
        alloc_qkv_raw: bool,
        alloc_gate_up: bool,
    ) -> Result<Self> {
        let cfg = &model.config;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let qkv_dim = q_dim.saturating_add(kv_dim.saturating_mul(2));
        let inter = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        let argmax_blocks = recommended_argmax_blocks(vocab);
        let n_heads = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        // Split-KV is dispatched only when `s * n_heads < 256`, bounding scratch to <= ~4 MiB.
        let splitkv_max_queries = max_seqs.min((255 / n_heads.max(1)).max(1));
        let splitkv_slots = splitkv_max_queries * n_heads * PAGED_SPLITKV_MAX_SPLITS;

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

        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        // On CUDA, allocate prefill metadata & sampled output buffers directly in
        // `Placement::Device` so `upload_prefill` streams exact slice lengths via
        // `write_device_slice` (pinned ring `cuMemcpyHtoDAsync_v2`) with ZERO Tier-2 partial-write
        // `copy_dtoh_sync` stalls, while CPU/Metal keep `Placement::Host` for zero-copy unified
        // memory access.
        let prefill_meta_placement = if is_cuda {
            Placement::Device
        } else {
            Placement::Host
        };
        let decode_out_placement = prefill_meta_placement;
        let decode_out_pinned = is_cuda
            .then(|| dev.alloc_pinned_host(max_seqs * 4))
            .transpose()?;

        let mut decode_query_seq_idx = dev.alloc_buffer(max_seqs * 4, Placement::Host)?;
        {
            let idxs: Vec<u32> = (0..max_seqs).map(|i| i as u32).collect();
            decode_query_seq_idx.write_slice(&idxs)?;
        }

        Ok(Self {
            scratch_cap,
            max_blocks_per_seq,
            argmax_blocks,
            splitkv_max_queries,
            splitkv_m: dev.alloc_buffer((splitkv_slots * 4).max(16), Placement::Device)?,
            splitkv_l: dev.alloc_buffer((splitkv_slots * 4).max(16), Placement::Device)?,
            splitkv_o: dev.alloc_buffer((splitkv_slots * hd * 4).max(16), Placement::Device)?,
            prefill_lse: dev
                .alloc_buffer((scratch_cap * n_heads * 4).max(16), Placement::Device)?,
            prefill_cu_seqlens: dev.alloc_buffer((max_seqs + 1) * 4, prefill_meta_placement)?,
            h_a: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            h_b: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            x_norm: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            qkv_raw: if alloc_qkv_raw {
                Some(dev.alloc_buffer(scratch_cap * qkv_dim * 2, Placement::Device)?)
            } else {
                None
            },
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
            gate_up: if alloc_gate_up {
                Some(dev.alloc_buffer(scratch_cap * inter * 2 * 2, Placement::Device)?)
            } else {
                None
            },
            gate: dev.alloc_buffer(scratch_cap * inter * 2, Placement::Device)?,
            up: dev.alloc_buffer(scratch_cap * inter * 2, Placement::Device)?,
            mlp_act: dev.alloc_buffer(scratch_cap * inter * 2, Placement::Device)?,
            down_out: dev.alloc_buffer(scratch_cap * d * 2, Placement::Device)?,
            dequant_w_scratch,
            lora_u: None,
            lora_delta: None,
            lora_rank_cap: 0,
            gathered_hidden: dev.alloc_buffer(max_seqs * d * 2, Placement::Device)?,
            final_hidden: dev.alloc_buffer(max_seqs * d * 2, Placement::Device)?,
            logits_dev: dev.alloc_buffer(max_seqs * vocab * 2, Placement::Device)?,
            partial_vals: dev
                .alloc_buffer(max_seqs * (argmax_blocks as usize) * 4, Placement::Device)?,
            partial_idxs: dev
                .alloc_buffer(max_seqs * (argmax_blocks as usize) * 4, Placement::Device)?,
            decode_token_ids: [
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            ],
            decode_pos_ids: [
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            ],
            decode_slot_mapping: [
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            ],
            decode_block_tables: [
                dev.alloc_buffer(max_seqs * max_blocks_per_seq * 4, Placement::Host)?,
                dev.alloc_buffer(max_seqs * max_blocks_per_seq * 4, Placement::Host)?,
            ],
            decode_seq_lens: [
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
                dev.alloc_buffer(max_seqs * 4, Placement::Host)?,
            ],
            decode_query_seq_idx,
            decode_out_ids: [
                dev.alloc_buffer(max_seqs * 4, decode_out_placement)?,
                dev.alloc_buffer(max_seqs * 4, decode_out_placement)?,
            ],
            decode_out_pinned,
            prefill_token_ids: dev.alloc_buffer(scratch_cap * 4, prefill_meta_placement)?,
            prefill_pos_ids: dev.alloc_buffer(scratch_cap * 4, prefill_meta_placement)?,
            prefill_slot_mapping: dev.alloc_buffer(scratch_cap * 4, prefill_meta_placement)?,
            prefill_block_tables: dev
                .alloc_buffer(max_seqs * max_blocks_per_seq * 4, prefill_meta_placement)?,
            prefill_query_seq_idx: dev.alloc_buffer(scratch_cap * 4, prefill_meta_placement)?,
            prefill_query_kv_len: dev.alloc_buffer(scratch_cap * 4, prefill_meta_placement)?,
            prefill_gather_indices: dev.alloc_buffer(max_seqs * 4, prefill_meta_placement)?,
            prefill_out_ids: dev.alloc_buffer(max_seqs * 4, prefill_meta_placement)?,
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
            + self.qkv_raw.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.gate_up.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.gate.len_bytes()
            + self.up.len_bytes()
            + self.mlp_act.len_bytes()
            + self.down_out.len_bytes()
            + self
                .dequant_w_scratch
                .as_ref()
                .map_or(0, DeviceBuffer::len_bytes)
            + self.lora_u.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.lora_delta.as_ref().map_or(0, DeviceBuffer::len_bytes)
            + self.gathered_hidden.len_bytes()
            + self.final_hidden.len_bytes()
            + self.logits_dev.len_bytes()
            + self.partial_vals.len_bytes()
            + self.partial_idxs.len_bytes()
            + self.splitkv_m.len_bytes()
            + self.splitkv_l.len_bytes()
            + self.splitkv_o.len_bytes()
            + self.prefill_lse.len_bytes()
            + self.prefill_cu_seqlens.len_bytes()
            + self.decode_token_ids[0].len_bytes() * 2
            + self.decode_pos_ids[0].len_bytes() * 2
            + self.decode_slot_mapping[0].len_bytes() * 2
            + self.decode_block_tables[0].len_bytes() * 2
            + self.decode_seq_lens[0].len_bytes() * 2
            + self.decode_query_seq_idx.len_bytes()
            + self.decode_out_ids[0].len_bytes() * 2
            + self.prefill_token_ids.len_bytes()
            + self.prefill_pos_ids.len_bytes()
            + self.prefill_slot_mapping.len_bytes()
            + self.prefill_block_tables.len_bytes()
            + self.prefill_query_seq_idx.len_bytes()
            + self.prefill_query_kv_len.len_bytes()
            + self.prefill_gather_indices.len_bytes()
            + self.prefill_out_ids.len_bytes()
    }

    /// Lazily allocates tiny LoRA activation scratch (`lora_u`, `lora_delta`) sized to
    /// `(scratch_cap, max_rank)` when a zero-copy [`SharedLoraOverlay`] is attached.
    pub(super) fn ensure_lora_scratch(
        &mut self,
        dev: &B,
        cfg: &CausalLmConfig,
        rank: usize,
    ) -> Result<()> {
        if rank == 0 || (self.lora_u.is_some() && self.lora_rank_cap >= rank) {
            return Ok(());
        }
        let max_out = cfg
            .hidden_size
            .max(cfg.q_dim())
            .max(cfg.kv_dim())
            .max(cfg.intermediate_size);
        let u_bytes = self.scratch_cap.saturating_mul(rank).saturating_mul(2);
        let delta_bytes = self.scratch_cap.saturating_mul(max_out).saturating_mul(2);
        self.lora_u = Some(dev.alloc_buffer(u_bytes, Placement::Device)?);
        self.lora_delta = Some(dev.alloc_buffer(delta_bytes, Placement::Device)?);
        self.lora_rank_cap = rank;
        Ok(())
    }
}

/// Evaluates exact next-token FP32 logits for `prompt_ids` through the paged engine's model +
/// optional zero-copy [`SharedLoraOverlay`] without mutating the persistent KV prefix pool.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
pub(super) fn eval_prompt_last_logits<B: Backend>(
    model: &CausalLmModel<B>,
    paged_ops: &SharedPagedInferOps<B>,
    rope: &RopeCache<B>,
    kv_cache: &PagedKvCache<B>,
    ws: &mut BatchWorkspace<B>,
    fused_weights: &FusedModelWeights<B>,
    overlay: Option<&SharedLoraOverlay<B>>,
    prompt_ids: &[u32],
) -> Result<Vec<f32>> {
    if prompt_ids.is_empty() {
        return Err(LmTrainError::InvalidInput(
            "prompt_ids must not be empty".to_owned(),
        ));
    }
    let s = prompt_ids.len();
    if s > ws.scratch_cap {
        return Err(LmTrainError::InvalidInput(format!(
            "prompt_ids length {s} exceeds workspace scratch_cap {}",
            ws.scratch_cap
        )));
    }
    let blocks_needed = s.div_ceil(PAGED_KV_BLOCK_SIZE);
    let mut leases = Vec::with_capacity(blocks_needed);
    for _ in 0..blocks_needed {
        let lease = kv_cache.allocate_block().ok_or_else(|| {
            LmTrainError::Config("insufficient free KV blocks for logit evaluation".to_owned())
        })?;
        leases.push(lease);
    }
    let max_blk = ws.max_blocks_per_seq;
    let ids_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
    let pos_u32: Vec<u32> = (0..s).map(|i| i as u32).collect();
    let slot_mapping: Vec<u32> = (0..s)
        .map(|pos| {
            let blk = leases[pos / PAGED_KV_BLOCK_SIZE].id().as_u32();
            blk * (PAGED_KV_BLOCK_SIZE as u32) + ((pos % PAGED_KV_BLOCK_SIZE) as u32)
        })
        .collect();
    let q_seq_idx = vec![0_u32; s];
    let q_kv_len: Vec<u32> = (0..s).map(|pos| (pos + 1) as u32).collect();
    let mut block_table = vec![0_u32; max_blk];
    for (bi, lease) in leases.iter().enumerate().take(max_blk) {
        block_table[bi] = lease.id().as_u32();
    }
    let gather_idx = [(s - 1) as u32];

    let dev = model.dev.as_ref();
    dev.write_device_slice(&mut ws.prefill_token_ids, &ids_i32)?;
    dev.write_device_slice(&mut ws.prefill_pos_ids, &pos_u32)?;
    dev.write_device_slice(&mut ws.prefill_slot_mapping, &slot_mapping)?;
    dev.write_device_slice(&mut ws.prefill_query_seq_idx, &q_seq_idx)?;
    dev.write_device_slice(&mut ws.prefill_query_kv_len, &q_kv_len)?;
    dev.write_device_slice(&mut ws.prefill_block_tables, &block_table)?;
    dev.write_device_slice(&mut ws.prefill_gather_indices, &gather_idx)?;

    let cfg = &model.config;
    let d = cfg.hidden_size;
    let vocab = cfg.vocab_size;

    let mut batch = dev.begin_batch()?;
    model.ops.embed_lookup_bf16(
        &mut batch,
        ws.prefill_token_ids.view(),
        model.embed_tokens.view(),
        ws.h_a.view(),
        s,
        d,
        vocab,
        1.0,
    )?;
    batch.barrier()?;

    let attn_mode = if s >= 8 {
        LayerAttentionMode::ColdFa2Single { q_len: s }
    } else {
        LayerAttentionMode::PagedDecode
    };
    if let Some(first_layer) = model.layers.first() {
        model.ops.rmsnorm_bf16(
            &mut batch,
            ws.h_a.view(),
            first_layer.input_layernorm.view(),
            ws.x_norm.view(),
            s,
            d,
            cfg.rms_norm_eps,
        )?;
        batch.barrier()?;
    }

    let mut use_a = true;
    for (l, layer) in model.layers.iter().enumerate() {
        let (h_in, h_out) = if use_a {
            (ws.h_a.view(), ws.h_b.view())
        } else {
            (ws.h_b.view(), ws.h_a.view())
        };
        let layer_lora = overlay.and_then(|ov| {
            ws.lora_u
                .as_ref()
                .zip(ws.lora_delta.as_ref())
                .and_then(|(u, dl)| ov.layer_lora_add(l, u, dl))
        });
        let next_norm = model
            .layers
            .get(l + 1)
            .map(|next| (next.input_layernorm.view(), ws.x_norm.view()));
        encode_paged_decoder_layer(
            model,
            paged_ops,
            layer,
            fused_weights.layer(l),
            rope,
            kv_cache,
            ws,
            layer_lora.as_ref(),
            l,
            &mut batch,
            h_in,
            h_out,
            ws.prefill_pos_ids.view(),
            ws.prefill_slot_mapping.view(),
            ws.prefill_block_tables.view(),
            ws.prefill_query_seq_idx.view(),
            ws.prefill_query_kv_len.view(),
            s,
            true,
            next_norm,
            attn_mode,
        )?;
        use_a = !use_a;
    }

    let final_h = if use_a { &ws.h_a } else { &ws.h_b };
    paged_ops.gather_rows_bf16(
        &mut batch,
        final_h.view(),
        ws.prefill_gather_indices.view(),
        ws.gathered_hidden.view(),
        tensa_ops::GatherRowsParams {
            out_rows: 1,
            cols: d as u32,
            total_rows: s as u32,
            _pad: 0,
        },
    )?;
    batch.barrier()?;
    model.ops.rmsnorm_bf16(
        &mut batch,
        ws.gathered_hidden.view(),
        model.final_norm.view(),
        ws.final_hidden.view(),
        1,
        d,
        cfg.rms_norm_eps,
    )?;
    batch.barrier()?;
    model.ops.bf16_gemm_nt(
        &mut batch,
        ws.final_hidden.view(),
        model.lm_head_weight().view(),
        None,
        model.dummy_bias.view(),
        ws.logits_dev.view(),
        1,
        vocab,
        d,
        model.is_cuda,
    )?;
    batch.commit_and_wait()?;
    drop(leases);

    let mut raw = vec![0_u8; vocab * 2];
    dev.read_device_bytes_at(&ws.logits_dev, 0, &mut raw)?;
    let softcap = cfg.final_logit_softcapping.unwrap_or(0.0);
    let mut logits = Vec::with_capacity(vocab);
    for pair in raw.as_chunks::<2>().0 {
        let mut v = bf16::from_le_bytes(*pair).to_f32();
        if softcap > 0.0 {
            v = softcap * (v / softcap).tanh();
        }
        logits.push(v);
    }
    Ok(logits)
}

impl<B: Backend> super::ContinuousBatchEngine<B> {
    /// Estimated GPU memory owned exclusively by this rollout engine (workspace + KV pool,
    /// excluding the shared [`CausalLmModel`] weights).
    #[must_use]
    pub fn engine_memory_bytes(&self) -> usize {
        self.ws.estimated_bytes()
            + self.fused_weights.memory_bytes()
            + self.kv_cache.stats().pool_bytes
    }

    /// Attached zero-copy [`SharedLoraOverlay`], if any.
    #[must_use]
    pub const fn lora_overlay(&self) -> Option<&SharedLoraOverlay<B>> {
        self.lora_overlay.as_ref()
    }

    /// Cumulative KV-cache revision invalidations performed on adapter updates.
    #[must_use]
    pub const fn kv_invalidations(&self) -> u64 {
        self.kv_invalidations
    }

    /// Attaches or updates a zero-copy [`SharedLoraOverlay`], automatically invalidating and
    /// re-seeding the paged KV prefix cache whenever the adapter revision changes.
    ///
    /// # Errors
    ///
    /// Returns [`LmTrainError::Config`] if pending requests exist or KV invalidation fails.
    pub fn sync_lora_overlay(&mut self, overlay: Option<SharedLoraOverlay<B>>) -> Result<bool> {
        let cur_rev = self.lora_overlay.as_ref().map(|o| o.revision);
        let new_rev = overlay.as_ref().map(|o| o.revision);
        if cur_rev == new_rev && self.lora_overlay.is_some() == overlay.is_some() {
            return Ok(false);
        }
        if self.has_pending() {
            return Err(LmTrainError::Config(
                "cannot sync LoRA overlay while requests are pending or in-flight".to_owned(),
            ));
        }
        if let Some(ref ov) = overlay {
            self.ws.ensure_lora_scratch(
                self.model.dev.as_ref(),
                &self.model.config,
                ov.max_rank,
            )?;
        }
        let fp = super::staging::model_radix_fingerprint(&self.model);
        let tag = new_rev.map_or_else(|| "base".to_owned(), |r| format!("lora-rev-{r}"));
        let _ = self.kv_cache.invalidate_for_revision(&fp, &tag)?;
        self.lora_overlay = overlay;
        self.kv_invalidations = self.kv_invalidations.saturating_add(1);
        Ok(true)
    }

    /// Evaluates exact next-token FP32 logits for `prompt_ids` using the active base model and
    /// attached LoRA overlay without mutating persistent prefix cache state.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU execution errors.
    pub fn eval_next_token_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        if self.in_flight.is_some() {
            return Err(LmTrainError::Config(
                "cannot evaluate next-token logits while a decode step is in flight".to_owned(),
            ));
        }
        eval_prompt_last_logits(
            &self.model,
            &self.paged_ops,
            &self.rope,
            &self.kv_cache,
            &mut self.ws,
            &self.fused_weights,
            self.lora_overlay.as_ref(),
            prompt_ids,
        )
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

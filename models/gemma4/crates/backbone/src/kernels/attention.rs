//! Attention (bidirectional, shared-prefix, causal ring-KV, Split-KV FlashDecoding) and batched
//! decode QKV/SDPA kernel wrappers on [`Gemma4Kernels`].

use tensa_core::{CommandList, DeviceView, KernelEncoder, Result as CoreResult};

use super::{Gemma4Backend, Gemma4Kernels, MAX_SDPA_SPLITS};
use crate::params::{
    BidirWindowSdpaParams, CausalRingSdpaParams, CausalRingSdpaSplitParams, PrefixBidirSdpaParams,
    QNormRopeParams, QkvWriteKvParams, SharedPrefixSdpaParams,
};

impl<B: Gemma4Backend> Gemma4Kernels<B> {
    /// Encodes zero-barrier L1-cached GQA-native `prefix_bidir` SDPA (`StateSplit` or full).
    #[allow(clippy::too_many_arguments)]
    pub fn prefix_bidir_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: PrefixBidirSdpaParams,
    ) -> CoreResult<()> {
        if self.is_cuda && params.n_heads == 8 && params.kv_heads == 1 {
            let tc_kernel = match params.head_dim {
                256 => self.prefix_bidir_sdpa_mqa8_d256_tc_bf16.as_ref(),
                512 => self.prefix_bidir_sdpa_mqa8_d512_tc_bf16.as_ref(),
                _ => None,
            };
            if let Some(k_tc) = tc_kernel {
                batch.set_kernel(k_tc)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k)?;
                batch.set_buffer(2, v)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &params)?;
                return batch.dispatch_threadgroups((1, params.q_len as usize, 1), (128, 1, 1));
            }
        }
        if !self.is_cuda
            && params.q_len >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 512
            && let Some(nax) = &self.prefix_bidir_sdpa_nax_bf16
        {
            batch.set_kernel(nax)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k)?;
            batch.set_buffer(2, v)?;
            batch.set_buffer(3, out)?;
            batch.set_bytes(4, &params)?;
            return batch.dispatch_threadgroups(
                (
                    (params.head_dim as usize).div_ceil(256),
                    (params.q_len as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        batch.set_kernel(&self.prefix_bidir_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.q_len as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes bidirectional full or sliding-window SDPA (`clade:DES-512`, EmbeddingGemma 2).
    ///
    /// When `params.sliding_window == 0`, delegates to [`Self::prefix_bidir_sdpa`] (`split = 0`)
    /// so full-attention layers benefit from Metal 4 NAX and CUDA Tensor Core dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn bidir_window_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        params: BidirWindowSdpaParams,
    ) -> CoreResult<()> {
        if params.sliding_window == 0 {
            return self.prefix_bidir_sdpa(
                batch,
                q,
                k,
                v,
                out,
                PrefixBidirSdpaParams {
                    q_len: params.q_len,
                    kv_len: params.kv_len,
                    n_heads: params.n_heads,
                    kv_heads: params.kv_heads,
                    head_dim: params.head_dim,
                    split: 0,
                    scale: params.scale,
                    _pad: 0,
                },
            );
        }
        batch.set_kernel(&self.bidir_window_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k)?;
        batch.set_buffer(2, v)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.q_len as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes zero-barrier L1-cached multi-question shared-prefix bidirectional SDPA.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_prefix_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_state: B::View<'_>,
        v_state: B::View<'_>,
        k_q: B::View<'_>,
        v_q: B::View<'_>,
        q_owner: B::View<'_>,
        q_starts: B::View<'_>,
        q_lens: B::View<'_>,
        out: B::View<'_>,
        params: SharedPrefixSdpaParams,
    ) -> CoreResult<()> {
        if self.is_cuda && params.n_heads == 8 && params.kv_heads == 1 {
            let tc_kernel = match params.head_dim {
                256 => self.shared_prefix_sdpa_mqa8_d256_tc_bf16.as_ref(),
                512 => self.shared_prefix_sdpa_mqa8_d512_tc_bf16.as_ref(),
                _ => None,
            };
            if let Some(k_tc) = tc_kernel {
                batch.set_kernel(k_tc)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k_state)?;
                batch.set_buffer(2, v_state)?;
                batch.set_buffer(3, k_q)?;
                batch.set_buffer(4, v_q)?;
                batch.set_buffer(5, q_owner)?;
                batch.set_buffer(6, q_starts)?;
                batch.set_buffer(7, q_lens)?;
                batch.set_buffer(8, out)?;
                batch.set_bytes(9, &params)?;
                return batch
                    .dispatch_threadgroups((1, params.total_q_tokens as usize, 1), (128, 1, 1));
            }
        }
        batch.set_kernel(&self.shared_prefix_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k_state)?;
        batch.set_buffer(2, v_state)?;
        batch.set_buffer(3, k_q)?;
        batch.set_buffer(4, v_q)?;
        batch.set_buffer(5, q_owner)?;
        batch.set_buffer(6, q_starts)?;
        batch.set_buffer(7, q_lens)?;
        batch.set_buffer(8, out)?;
        batch.set_bytes(9, &params)?;
        batch.dispatch_threadgroups(
            (
                1,
                (params.total_q_tokens as usize).div_ceil(4),
                params.n_heads as usize,
            ),
            (32, 4, 1),
        )
    }

    /// Encodes zero-copy causal ring-buffered SDPA (automatically using 2-pass Split-KV
    /// FlashDecoding when `q_len == 1`, `kv_span >= 128`, and `partials` is provided).
    /// Encodes Wave 1 of causal ring/full SDPA (single-pass direct attention or Split-KV Pass 1).
    ///
    /// Returns `Some(split_params)` when Split-KV Pass 1 was encoded into `partials` and the
    /// caller must issue a barrier followed by [`Self::causal_ring_sdpa_wave_pass2`]. Multi-slot
    /// continuous batching uses this to overlap all `B` slots' Pass 1 and Pass 2 waves with only
    /// ONE barrier between them instead of serializing `B` barriers per layer.
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on invalid head dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_ring_sdpa_wave_pass1(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        out: B::View<'_>,
        partials: Option<B::View<'_>>,
        params: CausalRingSdpaParams,
    ) -> CoreResult<Option<CausalRingSdpaSplitParams>> {
        if params.head_dim < 128 || !params.head_dim.is_multiple_of(128) || params.head_dim > 512 {
            return Err(tensa_core::BackendError::InvalidArgs {
                kernel: "causal_ring_sdpa",
                reason: format!(
                    "head_dim ({}) must be a multiple of 128 in 128..=512",
                    params.head_dim
                ),
            });
        }
        let k_end = params.query_start_pos.saturating_add(1);
        let kv_span = if params.sliding_window > 0 {
            k_end.min(params.sliding_window)
        } else {
            k_end
        };
        let split_min_kv = if self.is_cuda { 16 } else { 64 };
        if params.q_len == 1
            && kv_span >= split_min_kv
            && let Some(part_buf) = partials
        {
            // Coarse CUDA-Graph-friendly split buckets (`clade:DES-541` #I2): avoid changing
            // `grid.0` every 32 tokens (which previously invalidated the entire 60-layer CUDA
            // Graph every 32 decode steps). `causal_ring_sdpa_split_bf16` early-exits empty splits.
            let num_splits = if self.is_cuda {
                if kv_span <= 128 {
                    8_u32.min(MAX_SDPA_SPLITS)
                } else if kv_span <= 1024 {
                    32_u32.min(MAX_SDPA_SPLITS)
                } else {
                    MAX_SDPA_SPLITS
                }
            } else {
                (kv_span / 32)
                    .clamp(2, MAX_SDPA_SPLITS)
                    .next_power_of_two()
                    .min(MAX_SDPA_SPLITS)
            };
            let gqa_ratio = (params.n_heads / params.kv_heads.max(1)).clamp(1, 8) as usize;
            let sp = CausalRingSdpaSplitParams {
                n_heads: params.n_heads,
                kv_heads: params.kv_heads,
                head_dim: params.head_dim,
                q_pos: params.query_start_pos,
                sliding_window: params.sliding_window,
                ring_capacity: params.ring_capacity,
                num_splits,
                scale: params.scale,
            };
            batch.set_kernel(&self.causal_ring_sdpa_split_bf16)?;
            batch.set_buffer(0, q)?;
            batch.set_buffer(1, k_cache)?;
            batch.set_buffer(2, v_cache)?;
            batch.set_buffer(3, part_buf)?;
            batch.set_bytes(4, &sp)?;
            batch.dispatch_threadgroups(
                (num_splits as usize, params.kv_heads as usize, 1),
                (32, gqa_ratio, 1),
            )?;
            return Ok(Some(sp));
        }

        if params.q_len >= 16 {
            let tc_kernel = match params.head_dim {
                128 => self.causal_ring_sdpa_tc_d128_bf16.as_ref(),
                256 => self.causal_ring_sdpa_tc_d256_bf16.as_ref(),
                512 => self.causal_ring_sdpa_tc_d512_bf16.as_ref(),
                _ => None,
            };
            if let Some(k) = tc_kernel {
                batch.set_kernel(k)?;
                batch.set_buffer(0, q)?;
                batch.set_buffer(1, k_cache)?;
                batch.set_buffer(2, v_cache)?;
                batch.set_buffer(3, out)?;
                batch.set_bytes(4, &params)?;
                let q_tiles = (params.q_len as usize).div_ceil(64);
                batch.dispatch_threadgroups((1, q_tiles, params.n_heads as usize), (128, 1, 1))?;
                return Ok(None);
            }
        }

        batch.set_kernel(&self.causal_ring_sdpa_bf16)?;
        batch.set_buffer(0, q)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        let q_groups = (params.q_len as usize).div_ceil(4);
        batch.dispatch_threadgroups((1, q_groups, params.n_heads as usize), (32, 4, 1))?;
        Ok(None)
    }

    /// Encodes Split-KV Pass 2 reduction after a barrier following
    /// [`Self::causal_ring_sdpa_wave_pass1`].
    pub fn causal_ring_sdpa_wave_pass2(
        &self,
        batch: &mut B::Batch,
        part_buf: B::View<'_>,
        out: B::View<'_>,
        sp: CausalRingSdpaSplitParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.causal_ring_sdpa_split_reduce_bf16)?;
        batch.set_buffer(0, part_buf)?;
        batch.set_buffer(1, out)?;
        batch.set_bytes(2, &sp)?;
        batch.dispatch_threadgroups((1, sp.n_heads as usize, 1), (32, 1, 1))
    }

    /// Encodes batched per-head Q-norm + RoPE across `1..=16` decode slots in 1 launch (CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn try_q_norm_rope_batched(
        &self,
        batch: &mut B::Batch,
        q_in_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out_all: B::View<'_>,
        positions: &[u32],
        n_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> CoreResult<bool> {
        let Some(ref k) = self.q_norm_rope_batched_bf16 else {
            return Ok(false);
        };
        let b = positions.len();
        if b == 0 || b > 16 {
            return Ok(false);
        }
        let mut pos_tbl = [0u32; 16];
        pos_tbl[..b].copy_from_slice(positions);
        let params = QNormRopeParams {
            s: b as u32,
            n_heads,
            head_dim,
            start_pos: 0,
            eps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, q_in_all)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, cos_tbl)?;
        batch.set_buffer(3, sin_tbl)?;
        batch.set_buffer(4, q_out_all)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &pos_tbl)?;
        batch.dispatch_threadgroups((n_heads as usize, b, 1), (256, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched QKV norm + RoPE + KV write for `1..=16` decode slots in 1
    /// launch (CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn try_qkv_norm_rope_write_kv_batched(
        &self,
        batch: &mut B::Batch,
        qkv_all: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        q_out_all: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        positions: &[u32],
        ring_caps: &[u32],
        n_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        k_eq_v: bool,
        eps: f32,
    ) -> CoreResult<bool> {
        let Some(ref k) = self.qkv_norm_rope_write_kv_batched_bf16 else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0 || b > 16 || b != v_caches.len() || b != positions.len() || b != ring_caps.len() {
            return Ok(false);
        }
        let mut k_ptrs = [0u64; 16];
        let mut v_ptrs = [0u64; 16];
        let mut pos_tbl = [0u32; 16];
        let mut ring_tbl = [0u32; 16];
        for i in 0..b {
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            pos_tbl[i] = positions[i];
            ring_tbl[i] = ring_caps[i];
        }
        let total_heads = n_heads + if k_eq_v { kv_heads } else { 2 * kv_heads };
        let params = QkvWriteKvParams {
            s: b as u32,
            n_heads,
            kv_heads,
            head_dim,
            k_eq_v: u32::from(k_eq_v),
            start_pos: 0,
            ring_capacity: 0,
            eps,
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, qkv_all)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, cos_tbl)?;
        batch.set_buffer(4, sin_tbl)?;
        batch.set_buffer(5, q_out_all)?;
        batch.set_bytes(6, &params)?;
        batch.set_bytes(7, &k_ptrs)?;
        batch.set_bytes(8, &v_ptrs)?;
        batch.set_bytes(9, &pos_tbl)?;
        batch.set_bytes(10, &ring_tbl)?;
        batch.dispatch_threadgroups((total_heads as usize, b, 1), (256, 1, 1))?;
        Ok(true)
    }

    /// Encodes pointer-table batched 2-pass Split-KV Causal Ring SDPA for `1..=16` decode slots
    /// in 2 total launches instead of `2 * B` launches (CUDA).
    #[allow(clippy::too_many_arguments)]
    pub fn try_causal_ring_sdpa_batched(
        &self,
        batch: &mut B::Batch,
        q_all: B::View<'_>,
        k_caches: &[B::View<'_>],
        v_caches: &[B::View<'_>],
        positions: &[u32],
        ring_caps: &[u32],
        partials_all: B::View<'_>,
        partial_slot_bytes: usize,
        out_all: B::View<'_>,
        n_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
        scale: f32,
    ) -> CoreResult<bool> {
        let (Some(p1), Some(p2)) = (
            &self.causal_ring_sdpa_split_batched_bf16,
            &self.causal_ring_sdpa_split_reduce_batched_bf16,
        ) else {
            return Ok(false);
        };
        let b = k_caches.len();
        if b == 0
            || b > 16
            || b != v_caches.len()
            || b != positions.len()
            || b != ring_caps.len()
            || head_dim < 128
            || !head_dim.is_multiple_of(128)
            || head_dim > 512
        {
            return Ok(false);
        }
        let mut k_ptrs = [0u64; 16];
        let mut v_ptrs = [0u64; 16];
        let mut pos_tbl = [0u32; 16];
        let mut ring_tbl = [0u32; 16];
        let mut max_span = 1u32;
        for i in 0..b {
            let (Some(kp), Some(vp)) = (k_caches[i].gpu_address(), v_caches[i].gpu_address())
            else {
                return Ok(false);
            };
            k_ptrs[i] = kp;
            v_ptrs[i] = vp;
            pos_tbl[i] = positions[i];
            ring_tbl[i] = ring_caps[i];
            let k_end = positions[i].saturating_add(1);
            let span = if sliding_window > 0 {
                k_end.min(sliding_window)
            } else {
                k_end
            };
            max_span = max_span.max(span);
        }
        let num_splits = if max_span <= 128 {
            8_u32.min(MAX_SDPA_SPLITS)
        } else if max_span <= 1024 {
            32_u32.min(MAX_SDPA_SPLITS)
        } else {
            MAX_SDPA_SPLITS
        };
        let gqa_ratio = (n_heads / kv_heads.max(1)).clamp(1, 8) as usize;
        let sp = CausalRingSdpaSplitParams {
            n_heads,
            kv_heads,
            head_dim,
            q_pos: b as u32,
            sliding_window,
            ring_capacity: 0,
            num_splits,
            scale,
        };
        let partial_slot_floats = (partial_slot_bytes / size_of::<f32>()) as u32;
        batch.set_kernel(p1)?;
        batch.set_buffer(0, q_all)?;
        batch.set_buffer(1, B::reborrow(partials_all))?;
        batch.set_bytes(2, &sp)?;
        batch.set_bytes(3, &partial_slot_floats)?;
        batch.set_bytes(4, &k_ptrs)?;
        batch.set_bytes(5, &v_ptrs)?;
        batch.set_bytes(6, &pos_tbl)?;
        batch.set_bytes(7, &ring_tbl)?;
        batch.dispatch_threadgroups(
            (num_splits as usize, kv_heads as usize, b),
            (32, gqa_ratio, 1),
        )?;
        batch.barrier()?;

        batch.set_kernel(p2)?;
        batch.set_buffer(0, partials_all)?;
        batch.set_buffer(1, out_all)?;
        batch.set_bytes(2, &sp)?;
        batch.set_bytes(3, &partial_slot_floats)?;
        batch.dispatch_threadgroups((b, n_heads as usize, 1), (32, 1, 1))?;
        Ok(true)
    }

    /// Encodes causal ring/full SDPA (single-pass or 2-pass Split-KV with internal barrier).
    ///
    /// # Errors
    ///
    /// Returns [`tensa_core::BackendError::InvalidArgs`] on invalid head dimension.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_ring_sdpa(
        &self,
        batch: &mut B::Batch,
        q: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        out: B::View<'_>,
        partials: Option<B::View<'_>>,
        params: CausalRingSdpaParams,
    ) -> CoreResult<()> {
        let part_reborrow = partials.as_ref().map(|v| B::reborrow(*v));
        if let Some(sp) = self.causal_ring_sdpa_wave_pass1(
            batch,
            q,
            k_cache,
            v_cache,
            B::reborrow(out),
            part_reborrow,
            params,
        )? && let Some(part_buf) = partials
        {
            batch.barrier()?;
            self.causal_ring_sdpa_wave_pass2(batch, part_buf, out, sp)?;
        }
        Ok(())
    }
}

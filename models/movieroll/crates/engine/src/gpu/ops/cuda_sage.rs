//! CUDA SM80+/SM120 Smooth-K SageAttention / SageAttention2 + SpargeAttn block-sparse SDPA.
#![forbid(unsafe_code)]

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{
        BufferSlice, MovieRollGpu, SageSpargeScratch, ScopedBatch,
        ops::{Scalar, u32s},
    },
};

impl MovieRollGpu {
    /// Executes SM80+/SM120 Smooth-K SageAttention (`INT8 m16n8k32 QK^T` + `BF16 P@V`) with
    /// optional SpargeAttn protected block-sparse K-block selection (`clade:DES-592`).
    ///
    /// When `topk_ratio >= 0.999` or `n_kb > 2048`, runs dense SageAttention (`is_sparse = 0`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_sdpa_sage_sparge_d128_cuda(
        &self,
        batch: &ScopedBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        q_len: usize,
        k_len: usize,
        img_k_len: usize,
        past_tokens: usize,
        tpf: usize,
        heads_num: usize,
        head_dim: usize,
        topk_ratio: f32,
    ) -> Result<bool> {
        if self.rt.compute_capability() < (8, 0)
            || head_dim != 128
            || q_len == 0
            || k_len == 0
            || heads_num == 0
            || ![q, k, v, out].iter().all(|s| s.offset().is_multiple_of(16))
        {
            return Ok(false);
        }

        let (n_qb, n_kb) = (q_len.div_ceil(64), k_len.div_ceil(64));
        let use_sparse = topk_ratio < 0.999 && n_kb > 4 && n_kb <= 2048;
        let use_sage2_fp8 = self.supports_cuda_fp8_tensor_cores();
        let max_k = n_kb;

        let mut guard = self
            .sage_sparge_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("sage_sparge_scratch poisoned".to_owned()))?;
        let s = ensure_scratch!(self, guard, SageSpargeScratch, "sage_sparge_scratch", {
            k_mean_part: heads_num * 16 * 128 * 4,
            q_i8: heads_num * q_len * 128,
            q_scales: heads_num * q_len * 4,
            q_mean: heads_num * n_qb * 128 * 4,
            k_i8: heads_num * k_len * 128,
            k_scales: heads_num * n_kb * 4,
            k_mean: heads_num * n_kb * 128 * 4,
            active_k_blocks: if use_sparse { heads_num * n_qb * max_k * 2 } else { 16 },
            active_k_counts: if use_sparse { heads_num * n_qb * 2 } else { 16 },
            v_fp8_t: if use_sage2_fp8 { heads_num * n_kb * 128 * 64 } else { 16 },
            v_scales: if use_sage2_fp8 { heads_num * 128 * 4 } else { 16 },
        })?;

        let [q_u, k_u, h_u, max_k_u] = u32s([q_len, k_len, heads_num, max_k], "sage_sparge")?;

        // 1. Smooth-K partial channel mean
        self.dispatch_u32(
            batch,
            &self.sage_k_mean_part_bf16,
            (heads_num, 16, 1),
            (128, 1, 1),
            &[k, BufferSlice::whole(&s.k_mean_part)],
            &[k_u, h_u],
        );

        // 2. Quantize + pool Q -> head-major Q_i8, Q_scales, Q_mean
        self.dispatch_u32(
            batch,
            &self.sage_quant_pool_q_bf16,
            (heads_num, n_qb, 1),
            (128, 1, 1),
            &[
                q,
                BufferSlice::whole(&s.q_i8),
                BufferSlice::whole(&s.q_scales),
                BufferSlice::whole(&s.q_mean),
            ],
            &[q_u, h_u],
        );

        // 3. Smooth-K + quantize + pool K -> head-major K_i8, K_scales, K_mean
        self.dispatch_u32(
            batch,
            &self.sage_quant_pool_k_bf16,
            (heads_num, n_kb, 1),
            (128, 1, 1),
            &[
                k,
                BufferSlice::whole(&s.k_mean_part),
                BufferSlice::whole(&s.k_i8),
                BufferSlice::whole(&s.k_scales),
                BufferSlice::whole(&s.k_mean),
            ],
            &[k_u, h_u],
        );

        // 4. Optional SpargeAttn protected block selector
        if use_sparse {
            self.encode_sparge_select_kblocks(
                batch,
                &s.q_mean,
                &s.k_mean,
                &s.active_k_blocks,
                &s.active_k_counts,
                n_qb,
                n_kb,
                max_k,
                img_k_len,
                past_tokens,
                tpf,
                heads_num,
                topk_ratio,
            )?;
        }

        // 5. SageAttention2 (SM89+/SM120: INT8 QK^T + FP8 E4M3 P@V) or SageAttention (SM80).
        let scalars = [
            Scalar::U(q_u),
            Scalar::U(k_u),
            Scalar::U(h_u),
            Scalar::U(max_k_u),
            Scalar::F(1.0_f32 / (head_dim as f32).sqrt()),
            Scalar::U(u32::from(use_sparse)),
        ];
        if use_sage2_fp8 {
            // Reuse `s.k_mean_part` (already consumed by `mr_sage_quant_pool_k_bf16`) as V absmax.
            self.dispatch_u32(
                batch,
                &self.sage_v_absmax_part_bf16,
                (heads_num, 16, 1),
                (128, 1, 1),
                &[v, BufferSlice::whole(&s.k_mean_part)],
                &[k_u, h_u],
            );
            self.dispatch_u32(
                batch,
                &self.sage_quant_pack_v_fp8,
                (heads_num, n_kb, 1),
                (128, 1, 1),
                &[
                    v,
                    BufferSlice::whole(&s.k_mean_part),
                    BufferSlice::whole(&s.v_fp8_t),
                    BufferSlice::whole(&s.v_scales),
                ],
                &[k_u, h_u],
            );
            self.dispatch_scalars(
                batch,
                &self.sdpa_sage2_fp8_d128_bf16,
                (heads_num, n_qb, 1),
                (128, 1, 1),
                &[
                    BufferSlice::whole(&s.q_i8),
                    BufferSlice::whole(&s.q_scales),
                    BufferSlice::whole(&s.k_i8),
                    BufferSlice::whole(&s.k_scales),
                    BufferSlice::whole(&s.v_fp8_t),
                    BufferSlice::whole(&s.v_scales),
                    BufferSlice::whole(&s.active_k_blocks),
                    BufferSlice::whole(&s.active_k_counts),
                    out,
                ],
                &scalars,
            );
        } else {
            self.dispatch_scalars(
                batch,
                &self.sdpa_sage_i8_d128_bf16,
                (heads_num, n_qb, 1),
                (128, 1, 1),
                &[
                    BufferSlice::whole(&s.q_i8),
                    BufferSlice::whole(&s.q_scales),
                    BufferSlice::whole(&s.k_i8),
                    BufferSlice::whole(&s.k_scales),
                    v,
                    BufferSlice::whole(&s.active_k_blocks),
                    BufferSlice::whole(&s.active_k_counts),
                    out,
                ],
                &scalars,
            );
        }
        Ok(true)
    }
}

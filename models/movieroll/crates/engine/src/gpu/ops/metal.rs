//! Apple Silicon Metal specialized INT8 GEMM/GEMV and Metal 4 NAX SpargeAttn dispatchers.
#![forbid(unsafe_code)]

use crate::{
    core::error::{MovieRollError, Result},
    gpu::{
        BufferSlice, MetalSpargeScratch, MovieRollGpu, ScopedBatch, SharedBuffer,
        ops::{Scalar, u32s},
    },
};

impl MovieRollGpu {
    /// Executes rowwise INT8 GEMM / GEMV on Apple Silicon Metal:
    /// - `M <= 4`: fused vectorized `mr_qmv_i8_rowwise_bf16` (4 rows/TG, zero scratch)
    /// - Large compute-bound `M >= 256` on Metal 4 NAX: vectorized 4-element `dequant` into
    ///   reusable `dequant_scratch` + zero-barrier direct-device `tensa-ops` NAX BF16 GEMM
    /// - Medium `M` on Metal 4 NAX (`16 <= M < 256`): fused `mr_qmm_i8_rowwise_nax_*`
    /// - Metal 2.4 / 3 `simdgroup_float8x8` (`mr_qmm_i8_rowwise_bf16`, 32x32x32 tiles)
    ///
    /// # Errors
    /// Returns [`MovieRollError`] on dimension overflow.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_int8_rowwise_metal(
        &self,
        batch: &ScopedBatch,
        x_bf16: BufferSlice<'_>,
        w_i8: &SharedBuffer,
        scales_f32: &SharedBuffer,
        bias_bf16: Option<&SharedBuffer>,
        y_bf16: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        if m >= 256 && self.ops.supports_nax() {
            let dequant_bytes = n
                .checked_mul(k)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| MovieRollError::Invariant("dequant_bytes overflow".to_owned()))?;
            return self.with_dequant_scratch(dequant_bytes, |scratch| {
                let dst = BufferSlice::whole(scratch).subslice(0, dequant_bytes)?;
                if k.is_multiple_of(4) {
                    let params = u32s([n, k / 4], "dequant_vec4")?;
                    self.dispatch_1d(
                        batch,
                        &self.dequant_i8_rowwise_vec4_bf16,
                        n * (k / 4),
                        &[
                            BufferSlice::whole(w_i8),
                            BufferSlice::whole(scales_f32),
                            dst,
                        ],
                        &params,
                    );
                } else {
                    self.dequant_i8_rowwise_bf16(
                        batch,
                        BufferSlice::whole(w_i8),
                        BufferSlice::whole(scales_f32),
                        dst,
                        n,
                        k,
                    )?;
                }
                self.ops.linear_bf16_slices(
                    batch,
                    x_bf16,
                    dst,
                    bias_bf16.map(BufferSlice::whole),
                    y_bf16,
                    m,
                    k,
                    n,
                    true,
                )?;
                Ok(())
            });
        }

        let [m_u, k_u, n_u] = u32s([m, k, n], "linear_i8_metal")?;
        let (pipe, grid) = if m <= 4 {
            (&self.qmv_i8_rowwise_bf16, (n.div_ceil(4), m, 1))
        } else if m >= 64
            && n >= 64
            && let Some(nax64) = self.qmm_i8_rowwise_nax_bm64_bf16.as_ref()
        {
            (nax64, (n.div_ceil(64), m.div_ceil(64), 1))
        } else if m >= 16
            && let Some(nax32) = self.qmm_i8_rowwise_nax_bf16.as_ref()
        {
            (nax32, (n.div_ceil(64), m.div_ceil(32), 1))
        } else {
            (
                &self.qmm_i8_rowwise_bf16,
                (n.div_ceil(32), m.div_ceil(32), 1),
            )
        };
        self.dispatch_u32(
            batch,
            pipe,
            grid,
            (128, 1, 1),
            &[
                x_bf16,
                BufferSlice::whole(w_i8),
                BufferSlice::whole(scales_f32),
                self.opt_buf(bias_bf16),
                y_bf16,
            ],
            &[m_u, k_u, n_u, u32::from(bias_bf16.is_some())],
        );
        Ok(())
    }

    /// Executes Metal 4 NAX SpargeAttn Protected Block-Sparse FlashAttention-2 (`BQ=64, BK=64,
    /// D=128`) in exact BF16, preserving mandatory text, sink anchor, and current-frame diagonal
    /// blocks while skipping pruned history K-blocks (`clade:DES-592`).
    #[allow(clippy::too_many_arguments)]
    pub fn try_sdpa_sparge_d128_metal(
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
        let Some(sparge_pipe) = self.sdpa_sparge_nax_bf16.as_ref() else {
            return Ok(false);
        };
        let (n_qb, n_kb) = (q_len.div_ceil(64), k_len.div_ceil(64));
        if head_dim != 128
            || q_len < 16
            || k_len < 16
            || heads_num == 0
            || topk_ratio >= 0.999
            || n_kb <= 4
            || n_kb > 2048
        {
            return Ok(false);
        }

        let max_k = n_kb;
        let mut guard = self
            .metal_sparge_scratch
            .lock()
            .map_err(|_| MovieRollError::Invariant("metal_sparge_scratch poisoned".to_owned()))?;
        let s = ensure_scratch!(self, guard, MetalSpargeScratch, "metal_sparge_scratch", {
            q_mean: heads_num * n_qb * 128 * 4,
            k_mean: heads_num * n_kb * 128 * 4,
            active_k_blocks: heads_num * n_qb * max_k * 2,
            active_k_counts: heads_num * n_qb * 2,
        })?;

        let [q_u, k_u, h_u, d_u, max_k_u] =
            u32s([q_len, k_len, heads_num, head_dim, max_k], "sparge_metal")?;

        // 1 & 2. Mean-pool Q and K -> [H, n_b, 128]
        self.dispatch_u32(
            batch,
            &self.sparge_pool_bf16,
            (heads_num, n_qb, 1),
            (128, 1, 1),
            &[q, BufferSlice::whole(&s.q_mean)],
            &[q_u, h_u],
        );
        self.dispatch_u32(
            batch,
            &self.sparge_pool_bf16,
            (heads_num, n_kb, 1),
            (128, 1, 1),
            &[k, BufferSlice::whole(&s.k_mean)],
            &[k_u, h_u],
        );

        // 3. Protected Top-K K-block selection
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

        // 4. Metal 4 NAX block-sparse FlashAttention-2 (BQ=64, BK=64, BD=64)
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        self.dispatch_scalars(
            batch,
            sparge_pipe,
            (heads_num, n_qb, 1),
            (128, 1, 1),
            &[
                q,
                k,
                v,
                BufferSlice::whole(&s.active_k_blocks),
                BufferSlice::whole(&s.active_k_counts),
                out,
            ],
            &[
                Scalar::U(q_u),
                Scalar::U(k_u),
                Scalar::U(h_u),
                Scalar::U(d_u),
                Scalar::U(max_k_u),
                Scalar::F(scale),
            ],
        );
        Ok(true)
    }
}

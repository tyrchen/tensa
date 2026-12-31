//! Logit masking, batched row argmax, and 65,536-bin GPU BF16 histogram sampling kernel wrappers
//! on [`Gemma4Kernels`].

use tensa_core::{BackendError, CommandList, DeviceView, KernelEncoder, Result as CoreResult};
use tensa_ops::{ArgmaxRowsParams, recommended_argmax_blocks};

use super::{Gemma4Backend, Gemma4Kernels};
use crate::params::GemmaSampleParams;

impl<B: Gemma4Backend> Gemma4Kernels<B> {
    /// Marks denied token IDs as BF16 NaN so the subsequent histogram sampler excludes them,
    /// leaving allowed BF16 logits untouched for exact greedy ordering and f32 softcapping.
    /// The caller must supply a nonempty allow set.
    /// # Errors
    /// Rejects undersized views or dispatch failures.
    pub fn mask_logits(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        mask: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        let n = params.vocab as usize;
        if n == 0 || logits.len_bytes() < n * 2 || mask.len_bytes() < n.div_ceil(32) * 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "gemma_mask_logits",
                reason: "invalid vocabulary or undersized logits/mask".into(),
            });
        }
        batch.set_kernel(&self.gemma_mask_logits)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, mask)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads((n, 1, 1), (256, 1, 1))
    }

    /// Zeroes the 65,536-bin histogram + max-key slot so callers in a concurrent batch can overlap
    /// clearing with LM-head matvec before calling [`Self::sample_histogram_precleared`].
    pub fn clear_histogram(&self, batch: &mut B::Batch, hist: B::View<'_>) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_clear)?;
        batch.set_buffer(0, hist)?;
        batch.dispatch_threads((65_537, 1, 1), (256, 1, 1))
    }

    /// Encodes Wave 1 of GPU histogram sampling (`gemma_hist_max`: find max BF16 logit key).
    pub fn sample_histogram_max_pass(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_max)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threadgroups((64, 1, 1), (256, 1, 1))
    }

    /// Encodes Wave 2 of GPU histogram sampling (`gemma_hist_count`: populate active bins).
    pub fn sample_histogram_count_pass(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_count)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_bytes(2, &params)?;
        batch.dispatch_threads(((params.vocab as usize).div_ceil(4), 1, 1), (256, 1, 1))
    }

    /// Returns `true` when batched 2-stage parallel GPU row argmax is available from `tensa-ops`.
    #[must_use]
    pub const fn has_batched_argmax(&self) -> bool {
        self.paged_ops.is_some()
    }

    /// Encodes 2-stage parallel GPU greedy argmax over `[rows, vocab]` BF16 logits into
    /// `out_tokens[rows]` (`u32`), reusing caller-provided scratch (`partial_vals`, `partial_idxs`)
    /// with zero extra VRAM allocation (`clade:RES-312`).
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_rows_bf16(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_tokens: B::View<'_>,
        rows: u32,
        vocab: u32,
    ) -> CoreResult<bool> {
        let Some(ref paged) = self.paged_ops else {
            return Ok(false);
        };
        let num_blocks = recommended_argmax_blocks(vocab as usize);
        let params = ArgmaxRowsParams {
            rows,
            vocab_size: vocab,
            num_blocks,
            softcap: 0.0,
        };
        paged.argmax_rows_stage1_bf16(
            batch,
            logits,
            B::reborrow(partial_vals),
            B::reborrow(partial_idxs),
            params,
        )?;
        batch.barrier()?;
        paged.argmax_rows_stage2_f32(batch, partial_vals, partial_idxs, out_tokens, params)?;
        Ok(true)
    }

    /// Encodes Wave 3 of GPU histogram sampling (`gemma_hist_sample`: select final token ID).
    pub fn sample_histogram_select_pass(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        out_token: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        batch.set_kernel(&self.gemma_hist_sample)?;
        batch.set_buffer(0, logits)?;
        batch.set_buffer(1, hist)?;
        batch.set_buffer(2, out_token)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Encodes 3-pass GPU 65,536-bin BF16 histogram top-k / top-p sampling with logit softcapping,
    /// assuming `hist` has already been zeroed via [`Self::clear_histogram`].
    pub fn sample_histogram_precleared(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        out_token: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        self.sample_histogram_max_pass(batch, B::reborrow(logits), B::reborrow(hist), params)?;
        batch.barrier()?;
        self.sample_histogram_count_pass(batch, B::reborrow(logits), B::reborrow(hist), params)?;
        batch.barrier()?;
        self.sample_histogram_select_pass(batch, logits, hist, out_token, params)
    }

    /// Encodes 4-pass GPU 65,536-bin BF16 histogram top-k / top-p sampling with logit softcapping,
    /// writing the selected token ID directly into `out_token[0]` (`u32`).
    pub fn sample_histogram(
        &self,
        batch: &mut B::Batch,
        logits: B::View<'_>,
        hist: B::View<'_>,
        out_token: B::View<'_>,
        params: GemmaSampleParams,
    ) -> CoreResult<()> {
        self.clear_histogram(batch, B::reborrow(hist))?;
        batch.barrier()?;
        self.sample_histogram_precleared(batch, logits, hist, out_token, params)
    }
}

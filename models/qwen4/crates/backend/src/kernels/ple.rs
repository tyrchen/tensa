//! Per-Layer Embedding (PLE) hash lookup, gate/conv, rollback, and batched launchers.

use tensa_core::{Backend, BackendError, CommandList, KernelEncoder, Result};

use super::Qwen4Kernels;
use crate::params::{PleGateParams, PleHashParams};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes fused PLE n-gram hash + 16-head quantized embedding lookup + rolling tail update.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_hash_lookup(
        &self,
        batch: &mut B::Batch,
        prev_tail: B::View<'_>,
        token_ids: B::View<'_>,
        mults: B::View<'_>,
        head_sizes: B::View<'_>,
        head_row_offs: B::View<'_>,
        table_w: B::View<'_>,
        table_s: B::View<'_>,
        table_b: B::View<'_>,
        emb_out: B::View<'_>,
        new_tail: B::View<'_>,
        params: PleHashParams,
    ) -> Result<()> {
        batch.set_kernel(&self.ple_hash_lookup)?;
        batch.set_buffer(0, prev_tail)?;
        batch.set_buffer(1, token_ids)?;
        batch.set_buffer(2, mults)?;
        batch.set_buffer(3, head_sizes)?;
        batch.set_buffer(4, head_row_offs)?;
        batch.set_buffer(5, table_w)?;
        batch.set_buffer(6, table_s)?;
        batch.set_buffer(7, table_b)?;
        batch.set_buffer(8, emb_out)?;
        batch.set_buffer(9, new_tail)?;
        batch.set_bytes(10, &params)?;
        let tg_x = (params.head_dim as usize).min(128);
        batch.dispatch_threads(
            (
                params.head_dim as usize,
                params.num_heads as usize,
                params.s as usize,
            ),
            (tg_x, 1, 1),
        )
    }

    /// Encodes Stage 1 of PLE: token-independent gate + RMSNorm producing `gated_buf` and
    /// `conv_in_buf` across all `params.s` rows in one batched dispatch.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_gate_norm(
        &self,
        batch: &mut B::Batch,
        key_raw: B::View<'_>,
        val_raw: B::View<'_>,
        hidden_inout: B::View<'_>,
        w_key: B::View<'_>,
        w_query: B::View<'_>,
        w_conv: B::View<'_>,
        gated_buf: B::View<'_>,
        conv_in_buf: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        params
            .hc
            .checked_mul(params.d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_ple_gate_norm",
                reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
            })?;
        batch.set_kernel(&self.ple_gate_norm)?;
        batch.set_buffer(0, key_raw)?;
        batch.set_buffer(1, val_raw)?;
        batch.set_buffer(2, hidden_inout)?;
        batch.set_buffer(3, w_key)?;
        batch.set_buffer(4, w_query)?;
        batch.set_buffer(5, w_conv)?;
        batch.set_buffer(6, gated_buf)?;
        batch.set_buffer(7, conv_in_buf)?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threads(
            (32, params.hc as usize, params.s as usize),
            (32, params.hc as usize, 1),
        )
    }

    /// Encodes Stage 2 of PLE: dilated causal short-conv1d + residual add straight into
    /// `hidden_inout`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_short_conv_add(
        &self,
        batch: &mut B::Batch,
        conv_in_buf: B::View<'_>,
        gated_buf: B::View<'_>,
        prev_conv_state: B::View<'_>,
        conv_w: B::View<'_>,
        new_conv_state: B::View<'_>,
        hidden_inout: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        let dim = params
            .hc
            .checked_mul(params.d)
            .map(|v| v as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_ple_short_conv_add",
                reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
            })?;
        batch.set_kernel(&self.ple_short_conv_add)?;
        batch.set_buffer(0, conv_in_buf)?;
        batch.set_buffer(1, gated_buf)?;
        batch.set_buffer(2, prev_conv_state)?;
        batch.set_buffer(3, conv_w)?;
        batch.set_buffer(4, new_conv_state)?;
        batch.set_buffer(5, hidden_inout)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threads((dim, params.s as usize, 1), (dim.min(256), 1, 1))
    }

    /// Encodes PLE gate/norm + dilated short-conv1d + residual add straight into `hidden_inout`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_gate_and_conv(
        &self,
        batch: &mut B::Batch,
        key_raw: B::View<'_>,
        val_raw: B::View<'_>,
        hidden_inout: B::View<'_>,
        w_key: B::View<'_>,
        w_query: B::View<'_>,
        w_conv: B::View<'_>,
        conv_w: B::View<'_>,
        prev_conv_state: B::View<'_>,
        new_conv_state: B::View<'_>,
        gated_buf: B::View<'_>,
        conv_in_buf: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        params
            .hc
            .checked_mul(params.d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "encode_ple_gate_and_conv",
                reason: format!("dim overflow: hc={}, d={}", params.hc, params.d),
            })?;
        self.ple_gate_norm(
            batch,
            key_raw,
            val_raw,
            hidden_inout,
            w_key,
            w_query,
            w_conv,
            gated_buf,
            conv_in_buf,
            params,
        )?;
        batch.barrier()?;
        self.ple_short_conv_add(
            batch,
            conv_in_buf,
            gated_buf,
            prev_conv_state,
            conv_w,
            new_conv_state,
            hidden_inout,
            params,
        )
    }

    /// Encodes Layer-2 PLE Conv1d + n-gram tail rollback after partial speculative accept.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub fn ple_rollback(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_conv_in: B::View<'_>,
        out_conv: B::View<'_>,
        prev_tail: B::View<'_>,
        verify_ids: B::View<'_>,
        out_tail: B::View<'_>,
        dim: u32,
        conv_keep: u32,
        tail_len: u32,
        accepted: u32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PleRollbackParams {
            dim: u32,
            conv_keep: u32,
            tail_len: u32,
            accepted: u32,
        }
        batch.set_kernel(&self.ple_rollback)?;
        batch.set_buffer(0, prev_conv)?;
        batch.set_buffer(1, saved_conv_in)?;
        batch.set_buffer(2, out_conv)?;
        batch.set_buffer(3, prev_tail)?;
        batch.set_buffer(4, verify_ids)?;
        batch.set_buffer(5, out_tail)?;
        batch.set_bytes(
            6,
            &PleRollbackParams {
                dim,
                conv_keep,
                tail_len,
                accepted,
            },
        )?;
        batch.dispatch_threads((dim as usize, 1, 1), ((dim as usize).min(256), 1, 1))
    }

    /// Encodes batched pointer-table Layer-1 PLE n-gram hash lookup across `params.s` slots in
    /// ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_hash_lookup_batched(
        &self,
        batch: &mut B::Batch,
        slots: B::View<'_>,
        token_ids: B::View<'_>,
        mults: B::View<'_>,
        head_sizes: B::View<'_>,
        head_row_offs: B::View<'_>,
        table_w: B::View<'_>,
        table_s: B::View<'_>,
        table_b: B::View<'_>,
        emb_out: B::View<'_>,
        params: PleHashParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_hash_lookup_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.ple_hash_lookup)?;
        batch.set_buffer(0, slots)?;
        batch.set_buffer(1, token_ids)?;
        batch.set_buffer(2, mults)?;
        batch.set_buffer(3, head_sizes)?;
        batch.set_buffer(4, head_row_offs)?;
        batch.set_buffer(5, table_w)?;
        batch.set_buffer(6, table_s)?;
        batch.set_buffer(7, table_b)?;
        batch.set_buffer(8, emb_out)?;
        batch.set_bytes(9, &params)?;
        let hd = params.head_dim as usize;
        batch.dispatch_threads(
            (hd, params.num_heads as usize, params.s as usize),
            (hd.min(128), 1, 1),
        )
    }

    /// Encodes batched pointer-table Layer-1 PLE dilated short-conv1d + SiLU + residual add across
    /// `params.s` slots in ONE launch.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_short_conv_add_batched(
        &self,
        batch: &mut B::Batch,
        conv_in: B::View<'_>,
        gated: B::View<'_>,
        slots: B::View<'_>,
        conv_w: B::View<'_>,
        hidden_inout: B::View<'_>,
        params: PleGateParams,
    ) -> Result<()> {
        let Some(bs) = &self.batched_slots else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_short_conv_add_batched",
                reason: "batched slot table kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&bs.ple_short_conv_add)?;
        batch.set_buffer(0, conv_in)?;
        batch.set_buffer(1, gated)?;
        batch.set_buffer(2, slots)?;
        batch.set_buffer(3, conv_w)?;
        batch.set_buffer(4, hidden_inout)?;
        batch.set_bytes(5, &params)?;
        let width = (params.hc as usize).saturating_mul(params.d as usize);
        batch.dispatch_threads((width, params.s as usize, 1), (width.min(256), 1, 1))
    }
}

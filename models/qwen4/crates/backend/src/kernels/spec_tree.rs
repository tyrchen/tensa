//! Speculative tree W8 verification and rollback kernel launchers on [`Qwen4Kernels`].

use tensa_core::{Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, Result};

use super::Qwen4Kernels;
use crate::params::{
    GdnParams, IndexerParams, PleGateParams, PleHashParams, QsaParams, SpecTreeMetaW8,
    SpecTreeSampleW8,
};

#[allow(clippy::too_many_arguments)]
impl<B: Backend> Qwen4Kernels<B> {
    /// Encodes tree-aware GDN Stage 1 (`Conv1d + SiLU + Q/K norm + (g, beta)` along ancestor
    /// paths, leaving `prev_conv_state` untouched).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_pre_gbeta_tree_w8(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        prev_conv: B::View<'_>,
        conv_w: B::View<'_>,
        a_log: B::View<'_>,
        dt_bias: B::View<'_>,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        params: GdnParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_pre_gbeta_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let total_heads = 2 * params.hk + params.hv;
        let conv_head_grid = (total_heads + 1).div_ceil(4) * 4;
        batch.set_kernel(&st.gdn_pre_gbeta_tree)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, prev_conv)?;
        batch.set_buffer(2, conv_w)?;
        batch.set_buffer(3, a_log)?;
        batch.set_buffer(4, dt_bias)?;
        batch.set_buffer(5, q_buf)?;
        batch.set_buffer(6, k_buf)?;
        batch.set_buffer(7, v_buf)?;
        batch.set_buffer(8, g_buf)?;
        batch.set_buffer(9, beta_buf)?;
        batch.set_bytes(10, &params)?;
        batch.set_bytes(11, &tree)?;
        batch.dispatch_threads(
            (32, conv_head_grid as usize, tree.width as usize),
            (32, 4, 1),
        )
    }

    /// Encodes topological `W <= 8` GDN recurrence (read-only state, FP32 or INT8).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_step_tree_w8(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_in: B::View<'_>,
        y_buf: B::View<'_>,
        params: GdnParams,
        tree: SpecTreeMetaW8,
        state_mode: u8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_step_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let kern = match state_mode {
            2 => &st.gdn_step_tree_i8,
            _ => &st.gdn_step_tree_f32,
        };
        batch.set_kernel(kern)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_in)?;
        batch.set_buffer(6, y_buf)?;
        batch.set_bytes(7, &params)?;
        batch.set_bytes(8, &tree)?;
        batch.dispatch_threads((32, params.d as usize, params.hv as usize), (32, 4, 1))
    }

    /// Encodes indexed-row GDN recurrent state replay (in-place state-only update along
    /// `tree.accepted_rows[0..tree.accepted_len]`).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_replay_rows_typed(
        &self,
        batch: &mut B::Batch,
        q_buf: B::View<'_>,
        k_buf: B::View<'_>,
        v_buf: B::View<'_>,
        g_buf: B::View<'_>,
        beta_buf: B::View<'_>,
        state_inout: B::View<'_>,
        params: GdnParams,
        tree: SpecTreeMetaW8,
        state_mode: u8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_replay_rows_typed",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let kern = match state_mode {
            2 => &st.gdn_replay_rows_i8,
            _ => &st.gdn_replay_rows_f32,
        };
        let dv_groups = (params.d as usize) / 4;
        batch.set_kernel(kern)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_buf)?;
        batch.set_buffer(2, v_buf)?;
        batch.set_buffer(3, g_buf)?;
        batch.set_buffer(4, beta_buf)?;
        batch.set_buffer(5, state_inout)?;
        batch.set_bytes(6, &params)?;
        batch.set_bytes(7, &tree)?;
        batch.dispatch_threads((32, dv_groups, params.hv as usize), (32, 4, 1))
    }

    /// Encodes indexed-row GDN Conv1d state commit/rollback along `tree.accepted_rows`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn gdn_conv_rollback_rows(
        &self,
        batch: &mut B::Batch,
        prev_conv: B::View<'_>,
        saved_proj: B::View<'_>,
        out_conv: B::View<'_>,
        conv_dim: u32,
        in_stride: u32,
        keep: u32,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "gdn_conv_rollback_rows",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ConvRollbackParams {
            conv_dim: u32,
            in_stride: u32,
            keep: u32,
            accepted: u32,
        }
        batch.set_kernel(&st.gdn_conv_rollback_rows)?;
        batch.set_buffer(0, prev_conv)?;
        batch.set_buffer(1, saved_proj)?;
        batch.set_buffer(2, out_conv)?;
        batch.set_bytes(
            3,
            &ConvRollbackParams {
                conv_dim,
                in_stride,
                keep,
                accepted: tree.accepted_len,
            },
        )?;
        batch.set_bytes(4, &tree)?;
        batch.dispatch_threads(
            (conv_dim as usize, 1, 1),
            ((conv_dim as usize).min(256), 1, 1),
        )
    }

    /// Encodes tree-aware PLE n-gram hash + 16-head lookup (leaves `prev_tail` untouched).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_hash_lookup_tree_w8(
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
        params: PleHashParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_hash_lookup_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&st.ple_hash_lookup_tree)?;
        batch.set_buffer(0, prev_tail)?;
        batch.set_buffer(1, token_ids)?;
        batch.set_buffer(2, mults)?;
        batch.set_buffer(3, head_sizes)?;
        batch.set_buffer(4, head_row_offs)?;
        batch.set_buffer(5, table_w)?;
        batch.set_buffer(6, table_s)?;
        batch.set_buffer(7, table_b)?;
        batch.set_buffer(8, emb_out)?;
        batch.set_bytes(9, &params)?;
        batch.set_bytes(10, &tree)?;
        let tg_x = (params.head_dim as usize).min(128);
        batch.dispatch_threads(
            (
                params.head_dim as usize,
                params.num_heads as usize,
                tree.width as usize,
            ),
            (tg_x, 1, 1),
        )
    }

    /// Encodes tree-aware PLE gate/norm + dilated causal short-conv1d (leaves `prev_conv_state`
    /// untouched).
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_gate_and_conv_tree_w8(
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
        gated_buf: B::View<'_>,
        conv_in_buf: B::View<'_>,
        params: PleGateParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_gate_and_conv_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let dim = params
            .hc
            .checked_mul(params.d)
            .map(|v| v as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "ple_gate_and_conv_tree_w8",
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
        batch.set_kernel(&st.ple_short_conv_add_tree)?;
        batch.set_buffer(0, conv_in_buf)?;
        batch.set_buffer(1, gated_buf)?;
        batch.set_buffer(2, prev_conv_state)?;
        batch.set_buffer(3, conv_w)?;
        batch.set_buffer(4, hidden_inout)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &tree)?;
        batch.dispatch_threads((dim, tree.width as usize, 1), (dim.min(256), 1, 1))
    }

    /// Encodes indexed-row PLE Conv1d + n-gram tail commit/rollback along `tree.accepted_rows`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn ple_rollback_rows(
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
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "ple_rollback_rows",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PleRollbackParams {
            dim: u32,
            conv_keep: u32,
            tail_len: u32,
            accepted: u32,
        }
        batch.set_kernel(&st.ple_rollback_rows)?;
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
                accepted: tree.accepted_len,
            },
        )?;
        batch.set_bytes(7, &tree)?;
        batch.dispatch_threads((dim as usize, 1, 1), ((dim as usize).min(256), 1, 1))
    }

    /// Encodes tree-aware QSA Q/K RMSNorm + depth-indexed NeoX RoPE + KV write (+ optional raw
    /// indexer key capture) followed by tree-masked dense GQA SDPA + fused output gate.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_dense_gated_tree_w8(
        &self,
        batch: &mut B::Batch,
        proj_all: B::View<'_>,
        q_w: B::View<'_>,
        k_w: B::View<'_>,
        q_buf: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        saved_idx_k: B::View<'_>,
        gated_out: B::View<'_>,
        params: QsaParams,
        tree: SpecTreeMetaW8,
        idx_k_off: u32,
        idx_hd: u32,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_dense_gated_tree_w8",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let total_slots = (params.hq + 2 * params.hk + u32::from(idx_hd > 0)) as usize;
        let idx_meta = [idx_k_off, idx_hd];
        batch.set_kernel(&st.qsa_qk_rope_kv_tree)?;
        batch.set_buffer(0, proj_all)?;
        batch.set_buffer(1, q_w)?;
        batch.set_buffer(2, k_w)?;
        batch.set_buffer(3, q_buf)?;
        batch.set_buffer(4, k_cache)?;
        batch.set_buffer(5, v_cache)?;
        batch.set_buffer(6, saved_idx_k)?;
        batch.set_bytes(7, &params)?;
        batch.set_bytes(8, &tree)?;
        batch.set_bytes(9, &idx_meta)?;
        batch.dispatch_threads((32, total_slots, tree.width as usize), (32, 1, 1))?;
        batch.barrier()?;

        batch.set_kernel(&st.qsa_dense_sdpa_tree)?;
        batch.set_buffer(0, q_buf)?;
        batch.set_buffer(1, k_cache)?;
        batch.set_buffer(2, v_cache)?;
        batch.set_buffer(3, proj_all)?;
        batch.set_buffer(4, gated_out)?;
        batch.set_bytes(5, &params)?;
        batch.set_bytes(6, &tree)?;
        batch.dispatch_threadgroups((1, params.hq as usize, tree.width as usize), (256, 1, 1))
    }

    /// Encodes race-free sequential in-place QSA KV compaction for accepted side branches.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_compact_tree_kv(
        &self,
        batch: &mut B::Batch,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: QsaParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_compact_tree_kv",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        batch.set_kernel(&st.qsa_compact_kv)?;
        batch.set_buffer(0, k_cache)?;
        batch.set_buffer(1, v_cache)?;
        batch.set_bytes(2, &params)?;
        batch.set_bytes(3, &tree)?;
        batch.dispatch_threads(
            (params.d as usize, params.hk as usize, 1),
            ((params.d as usize).min(256), 1, 1),
        )
    }

    /// Encodes indexed-row QSA indexer `pending_k` + `block_keys` update along
    /// `tree.accepted_rows`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub fn qsa_indexer_update_rows(
        &self,
        batch: &mut B::Batch,
        saved_idx_k: B::View<'_>,
        k_norm_w: B::View<'_>,
        pending_k: B::View<'_>,
        block_keys: B::View<'_>,
        params: IndexerParams,
        tree: SpecTreeMetaW8,
    ) -> Result<()> {
        let Some(st) = &self.spec_tree else {
            return Err(BackendError::InvalidArgs {
                kernel: "qsa_indexer_update_rows",
                reason: "spec tree kernels unavailable on this backend".to_owned(),
            });
        };
        let prev_blocks = params.prev_offset / params.r;
        let new_blocks = params.n_blocks.saturating_sub(prev_blocks).max(1);
        batch.set_kernel(&st.qsa_indexer_update_rows)?;
        batch.set_buffer(0, saved_idx_k)?;
        batch.set_buffer(1, k_norm_w)?;
        batch.set_buffer(2, pending_k)?;
        batch.set_buffer(3, block_keys)?;
        batch.set_bytes(4, &params)?;
        batch.set_bytes(5, &tree)?;
        batch.dispatch_threads((32, new_blocks as usize, 1), (32, 1, 1))
    }

    /// Encodes 3-pass exact multi-branch deterministic-set stochastic tree verification (`W <= 8`,
    /// `clade:DES-477` V4-P2), preserving exact target sampling distribution `p(v)` at every node.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable or `params.width == 0`.
    pub fn tree_verify_sample_w8(
        &self,
        batch: &mut B::Batch,
        logits_bf16: B::View<'_>,
        slot_descs: B::View<'_>,
        vocab_map: Option<B::View<'_>>,
        out_tok_ids: B::View<'_>,
        params: SpecTreeSampleW8,
    ) -> Result<()> {
        let Some(k) = &self.p4.tree_verify_sample_w8 else {
            return Err(BackendError::InvalidArgs {
                kernel: "tree_verify_sample_w8",
                reason: "stochastic tree verify kernel unavailable on this backend".to_owned(),
            });
        };
        if params.width == 0 || params.width > 8 {
            return Err(BackendError::InvalidArgs {
                kernel: "tree_verify_sample_w8",
                reason: format!("width {} out of 1..=8", params.width),
            });
        }
        let vm = match vocab_map {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_vocab_map.view()),
        };
        batch.set_kernel(k)?;
        batch.set_buffer(0, logits_bf16)?;
        batch.set_buffer(1, slot_descs)?;
        batch.set_buffer(2, vm)?;
        batch.set_buffer(3, out_tok_ids)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threadgroups((params.width as usize, 1, 1), (256, 1, 1))
    }
}

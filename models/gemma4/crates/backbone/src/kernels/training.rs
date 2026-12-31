//! Gemma 4 backward-pass and training utility kernel wrappers on [`Gemma4Kernels`].

use tensa_core::{KernelEncoder, Result as CoreResult};

use super::{Gemma4Backend, Gemma4Kernels};
use crate::params::{ColSliceParams, ElemParams, QkvNormRopeSplitParams, ScatterSingleRowParams};

impl<B: Gemma4Backend> Gemma4Kernels<B> {
    /// Encodes `dst[r, col_offset + c] += alpha * src[r, c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_cols_bf16(
        &self,
        batch: &mut B::Batch,
        dst: B::View<'_>,
        src: B::View<'_>,
        rows: u32,
        full_cols: u32,
        sub_cols: u32,
        col_offset: u32,
        alpha: f32,
    ) -> CoreResult<()> {
        if rows == 0 || sub_cols == 0 {
            return Ok(());
        }
        let params = ColSliceParams {
            rows,
            full_cols,
            sub_cols,
            col_offset,
            alpha,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.add_cols_bf16)?;
        batch.set_buffer(0, dst)?;
        batch.set_buffer(1, src)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (sub_cols as usize).min(256);
        batch.dispatch_threads((sub_cols as usize, rows as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes `dst[r, c] = src[r, col_offset + c]`.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_cols_bf16(
        &self,
        batch: &mut B::Batch,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: u32,
        full_cols: u32,
        sub_cols: u32,
        col_offset: u32,
    ) -> CoreResult<()> {
        if rows == 0 || sub_cols == 0 {
            return Ok(());
        }
        let params = ColSliceParams {
            rows,
            full_cols,
            sub_cols,
            col_offset,
            alpha: 1.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        batch.set_kernel(&self.extract_cols_bf16)?;
        batch.set_buffer(0, src)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (sub_cols as usize).min(256);
        batch.dispatch_threads((sub_cols as usize, rows as usize, 1), (tg_x, 1, 1))
    }

    /// Encodes fused backward of `qkv_norm_rope_split_bf16` (inverse RoPE + `q_norm`/`k_norm`/
    /// unweighted `v_norm` backward, including `k_eq_v` folding).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_norm_rope_split_bwd(
        &self,
        batch: &mut B::Batch,
        qkv: B::View<'_>,
        q_norm_w: B::View<'_>,
        k_norm_w: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        dq_rope: B::View<'_>,
        dk_rope_f32: B::View<'_>,
        dv_norm_f32: B::View<'_>,
        d_qkv: B::View<'_>,
        params: QkvNormRopeSplitParams,
    ) -> CoreResult<()> {
        let total_heads = params.n_heads
            + if params.k_eq_v != 0 {
                params.kv_heads
            } else {
                2 * params.kv_heads
            };
        batch.set_kernel(&self.qkv_norm_rope_split_bwd_bf16)?;
        batch.set_buffer(0, qkv)?;
        batch.set_buffer(1, q_norm_w)?;
        batch.set_buffer(2, k_norm_w)?;
        batch.set_buffer(3, pos_ids)?;
        batch.set_buffer(4, cos_tbl)?;
        batch.set_buffer(5, sin_tbl)?;
        batch.set_buffer(6, dq_rope)?;
        batch.set_buffer(7, dk_rope_f32)?;
        batch.set_buffer(8, dv_norm_f32)?;
        batch.set_buffer(9, d_qkv)?;
        batch.set_bytes(10, &params)?;
        batch.dispatch_threadgroups((total_heads as usize, params.s as usize, 1), (256, 1, 1))
    }

    /// Encodes `d_pg_raw[i] = d_pg_act[i] * ple_in[i] * gelu_pytorch_tanh'(pg_raw[i])`.
    pub fn ple_gate_bwd(
        &self,
        batch: &mut B::Batch,
        pg_raw: B::View<'_>,
        ple_in: B::View<'_>,
        d_pg_act: B::View<'_>,
        d_pg_raw: B::View<'_>,
        count: u32,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let params = ElemParams {
            count,
            scalar: 1.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.ple_gate_bwd_bf16)?;
        batch.set_buffer(0, pg_raw)?;
        batch.set_buffer(1, ple_in)?;
        batch.set_buffer(2, d_pg_act)?;
        batch.set_buffer(3, d_pg_raw)?;
        batch.set_bytes(4, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes GPU-side zeroing of `count` 32-bit words (`count * 4` bytes).
    pub fn zero_u32(&self, batch: &mut B::Batch, buf: B::View<'_>, count: u32) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let params = ElemParams {
            count,
            scalar: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        batch.set_kernel(&self.zero_u32)?;
        batch.set_buffer(0, buf)?;
        batch.set_bytes(1, &params)?;
        batch.dispatch_threads((count as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes `dst[row, col] = (row == target_row) ? src_row[col] : 0`.
    pub fn scatter_single_row_zero(
        &self,
        batch: &mut B::Batch,
        src_row: B::View<'_>,
        dst: B::View<'_>,
        s: u32,
        d: u32,
        target_row: u32,
    ) -> CoreResult<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = ScatterSingleRowParams {
            s,
            d,
            target_row,
            _pad: 0,
        };
        batch.set_kernel(&self.scatter_single_row_zero_bf16)?;
        batch.set_buffer(0, src_row)?;
        batch.set_buffer(1, dst)?;
        batch.set_bytes(2, &params)?;
        let tg_x = (d as usize).min(256);
        batch.dispatch_threads((d as usize, s as usize, 1), (tg_x, 1, 1))
    }
}

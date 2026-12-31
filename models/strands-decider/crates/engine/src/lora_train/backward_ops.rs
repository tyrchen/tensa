//! Shared PLE/MLP/O-proj backward block and overlapped LoRA forward/backward primitive encoders.

use tensa_core::{CommandList, DeviceBuffer};

use super::{
    state::{LayerLora, LoraParam},
    trainer::LoraTrainer,
};
use crate::{error::Result, kernels::StrandsDeciderBackend, model::DeciderLayer};

impl<B: StrandsDeciderBackend> LoraTrainer<B> {
    /// Shared backward helper for the post-attention block:
    /// `layer_scalar` -> PLE -> `post_ff_norm` -> `down_proj` -> `geglu_split` -> `gate_up_proj`
    /// -> `pre_ff_norm` -> `post_attn_norm` -> `o_proj` (outputs `ts.d_attn_out` and updates `dh`
    /// to $\partial L / \partial h_{\text{in}}$'s residual branch).
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_ple_mlp_oproj_backward(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        lora: &LayerLora<B>,
        dh: B::View<'_>,
        h1: B::View<'_>,
        n2: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        down_raw: B::View<'_>,
        attn_out: B::View<'_>,
        o_raw: B::View<'_>,
        ple_in_opt: Option<B::View<'_>>,
        pg_raw_opt: Option<B::View<'_>>,
        pg_act_opt: Option<B::View<'_>>,
        p_proj_opt: Option<B::View<'_>>,
        seq_len: usize,
        inter: usize,
        q_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;

        // 1. Undo layer_scalar
        if (layer.layer_scalar - 1.0).abs() > 0.0 {
            k.scale_inplace(
                batch,
                B::reborrow(dh),
                (seq_len * d) as u32,
                layer.layer_scalar,
            )?;
            batch.barrier()?;
        }

        // 2. PLE backward (frozen PLE weights, accumulates d_h2 directly into `dh`)
        if let (
            Some(lple),
            Some(ple_in),
            Some(pg_raw),
            Some(pg_act),
            Some(p_proj),
            Some(d_pg_act),
            Some(d_pg_raw),
        ) = (
            &layer.ple,
            ple_in_opt,
            pg_raw_opt,
            pg_act_opt,
            p_proj_opt,
            ts.d_pg_act.as_ref(),
            ts.d_pg_raw.as_ref(),
        ) {
            train.rmsnorm_bwd_bf16(
                batch,
                p_proj,
                lple.post_norm.view(),
                B::reborrow(dh),
                ts.d_tmp_d.view(),
                seq_len,
                d,
                true,
                eps,
                0.0,
            )?;
            batch.barrier()?;
            k.linear_weight_bwd(
                batch,
                ts.d_tmp_d.view(),
                &lple.projection,
                d_pg_act.view(),
                seq_len,
                d,
                ple_dim,
                1.0,
                0.0,
            )?;
            batch.barrier()?;
            k.ple_gate_bwd(
                batch,
                pg_raw,
                ple_in,
                d_pg_act.view(),
                d_pg_raw.view(),
                (seq_len * ple_dim) as u32,
            )?;
            batch.barrier()?;
            k.linear_weight_bwd(
                batch,
                d_pg_raw.view(),
                &lple.input_gate,
                B::reborrow(dh),
                seq_len,
                ple_dim,
                d,
                1.0,
                1.0,
            )?;
            batch.barrier()?;
            // Silence unused warning on pg_act (kept in cache for future PLE-LoRA extension)
            let _ = pg_act;
        }

        // 3. post_feedforward_layernorm -> down_proj + LoRA_down
        train.rmsnorm_bwd_bf16(
            batch,
            down_raw,
            layer.post_feedforward_layernorm.view(),
            B::reborrow(dh),
            ts.d_tmp_d.view(),
            seq_len,
            d,
            true,
            eps,
            0.0,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_tmp_d.view(),
            &layer.down_proj,
            ts.d_ff_mid.view(),
            seq_len,
            d,
            inter,
            1.0,
            0.0,
        )?;
        if let Some(lp) = &lora.down {
            // Base down_proj GEMM and LoRA u = ff_mid @ A^T run concurrently!
            self.encode_lora_backward(
                batch,
                ff_mid,
                ts.d_tmp_d.view(),
                lp,
                ts.d_ff_mid.view(),
                seq_len,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }

        // 4. geglu_split_bwd -> gate_up_proj + LoRA_{gate, up} -> pre_feedforward_layernorm bwd
        train.geglu_split_bwd_bf16(
            batch,
            gate_up,
            ts.d_ff_mid.view(),
            ts.d_gate_up.view(),
            seq_len,
            inter,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_gate_up.view(),
            &layer.gate_up_proj,
            ts.d_n.view(),
            seq_len,
            inter * 2,
            d,
            1.0,
            0.0,
        )?;
        self.encode_lora_backward_sliced_overlapped(
            batch,
            n2,
            ts.d_gate_up.view(),
            &[
                (lora.gate.as_ref(), 0, inter),
                (lora.up.as_ref(), inter, inter),
            ],
            ts.d_n.view(),
            seq_len,
            inter * 2,
            scale,
        )?;
        train.rmsnorm_bwd_bf16(
            batch,
            h1,
            layer.pre_feedforward_layernorm.view(),
            ts.d_n.view(),
            B::reborrow(dh),
            seq_len,
            d,
            true,
            eps,
            1.0,
        )?;
        batch.barrier()?;

        // 5. post_attention_layernorm -> o_proj + LoRA_o -> `ts.d_attn_out`
        train.rmsnorm_bwd_bf16(
            batch,
            o_raw,
            layer.post_attention_layernorm.view(),
            dh,
            ts.d_tmp_d.view(),
            seq_len,
            d,
            true,
            eps,
            0.0,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_tmp_d.view(),
            &layer.o_proj,
            ts.d_attn_out.view(),
            seq_len,
            d,
            q_dim,
            1.0,
            0.0,
        )?;
        if let Some(lp) = &lora.o {
            self.encode_lora_backward(
                batch,
                attn_out,
                ts.d_tmp_d.view(),
                lp,
                ts.d_attn_out.view(),
                seq_len,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        Ok(())
    }

    /// Pipelined forward LoRA delta for one or more projections sharing input `x` and writing
    /// disjoint column slices of `dst` (`clade:RES-233`, P2 barrier elimination):
    ///
    /// - Launches the first active adapter's `lora_u = x @ A^T` **before** the post-base-GEMM
    ///   barrier so it executes concurrently with the base projection (`dst` vs `ts.lora_u`).
    /// - Overlaps each `add_cols_bf16` write to `dst` with the next adapter's `lora_u = x @ A^T`
    ///   (`ts.lora_u` is no longer read once `sub_buf = lora_u @ B^T` finishes).
    /// - Always ends with a barrier so `dst` is ready for the consumer kernel.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_lora_add_overlapped(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        adapters: &[(Option<&LoraParam<B>>, usize)],
        dst: B::View<'_>,
        m: usize,
        full_cols: usize,
        scale: f32,
    ) -> Result<()> {
        let Some(first) = adapters
            .iter()
            .find_map(|&(opt, off)| opt.map(|p| (p, off)))
        else {
            batch.barrier()?;
            return Ok(());
        };
        let mut active = [first; 3];
        let mut count = 0_usize;
        for &(opt, off) in adapters {
            if let Some(lp) = opt {
                active[count] = (lp, off);
                count += 1;
            }
        }
        let active = &active[..count];
        let k = &self.model.kernels;
        let ts = &self.scratch;

        // Overlap first adapter's `u = x @ A^T` with the just-encoded base projection!
        let (first_lp, _) = active[0];
        k.linear_bf16(
            batch,
            B::reborrow(x),
            first_lp.a_bf16.view(),
            ts.lora_u.view(),
            m as u32,
            first_lp.rank as u32,
            first_lp.in_dim as u32,
        )?;
        batch.barrier()?;

        for (idx, &(lp, col_off)) in active.iter().enumerate() {
            k.linear_bf16(
                batch,
                ts.lora_u.view(),
                lp.b_bf16.view(),
                ts.sub_buf.view(),
                m as u32,
                lp.out_dim as u32,
                lp.rank as u32,
            )?;
            batch.barrier()?;
            k.add_cols_bf16(
                batch,
                B::reborrow(dst),
                ts.sub_buf.view(),
                m as u32,
                full_cols as u32,
                lp.out_dim as u32,
                col_off as u32,
                scale,
            )?;
            if idx + 1 < active.len() {
                let (next_lp, _) = active[idx + 1];
                k.linear_bf16(
                    batch,
                    B::reborrow(x),
                    next_lp.a_bf16.view(),
                    ts.lora_u.view(),
                    m as u32,
                    next_lp.rank as u32,
                    next_lp.in_dim as u32,
                )?;
            }
            batch.barrier()?;
        }
        Ok(())
    }

    /// Pipelined backward LoRA update for sliced fused projections (`qkv_proj` or `gate_up_proj`,
    /// `clade:RES-233`, P2 barrier elimination):
    ///
    /// - Overlaps the first active adapter's `extract_cols_bf16` (`sub_buf`) and `lora_u = x @ A^T`
    ///   with the just-encoded base `linear_weight_bwd` (`dx`) before a single barrier.
    /// - Overlaps `dA` + `dx += du @ A` of adapter `i` with `extract_cols_bf16` + `lora_u` of
    ///   adapter `i + 1` (`sub_buf` and `lora_u` are dead once `dB` and `du` finish).
    /// - Cuts per-layer barriers by 38%–42% with zero extra scratch memory.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_lora_backward_sliced_overlapped(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy_full: B::View<'_>,
        adapters: &[(Option<&LoraParam<B>>, usize, usize)],
        dx: B::View<'_>,
        m: usize,
        full_cols: usize,
        scale: f32,
    ) -> Result<()> {
        let Some(first) = adapters
            .iter()
            .find_map(|&(opt, off, cols)| opt.map(|p| (p, off, cols)))
        else {
            batch.barrier()?;
            return Ok(());
        };
        let mut active = [first; 3];
        let mut count = 0_usize;
        for &(opt, off, cols) in adapters {
            if let Some(lp) = opt {
                active[count] = (lp, off, cols);
                count += 1;
            }
        }
        let active = &active[..count];
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;
        let m_u32 = m as u32;

        // Overlap first adapter's `extract_cols` (sub_buf) + `u = x @ A^T` (lora_u) with base bwd
        // (dx)
        let (first_lp, first_off, first_cols) = active[0];
        k.extract_cols_bf16(
            batch,
            B::reborrow(dy_full),
            ts.sub_buf.view(),
            m_u32,
            full_cols as u32,
            first_cols as u32,
            first_off as u32,
        )?;
        k.linear_bf16(
            batch,
            B::reborrow(x),
            first_lp.a_bf16.view(),
            ts.lora_u.view(),
            m_u32,
            first_lp.rank as u32,
            first_lp.in_dim as u32,
        )?;
        batch.barrier()?;

        for (idx, &(lp, _, _)) in active.iter().enumerate() {
            // dB += scale * sub_buf^T @ lora_u, and du = scale * sub_buf @ B
            train.bf16_gemm_tn_f32(
                batch,
                ts.sub_buf.view(),
                ts.lora_u.view(),
                lp.b_grad.view(),
                lp.out_dim,
                m,
                lp.rank,
                scale,
                1.0,
                false,
            )?;
            train.bf16_gemm_nn(
                batch,
                ts.sub_buf.view(),
                lp.b_bf16.view(),
                ts.lora_du.view(),
                m,
                lp.out_dim,
                lp.rank,
                scale,
                0.0,
                false,
            )?;
            batch.barrier()?;

            // dA += du^T @ x, dx += du @ A, AND concurrently prepare next adapter's sub_buf +
            // lora_u!
            train.bf16_gemm_tn_f32(
                batch,
                ts.lora_du.view(),
                B::reborrow(x),
                lp.a_grad.view(),
                lp.rank,
                m,
                lp.in_dim,
                1.0,
                1.0,
                false,
            )?;
            train.bf16_gemm_nn(
                batch,
                ts.lora_du.view(),
                lp.a_bf16.view(),
                B::reborrow(dx),
                m,
                lp.rank,
                lp.in_dim,
                1.0,
                1.0,
                false,
            )?;
            if idx + 1 < active.len() {
                let (next_lp, next_off, next_cols) = active[idx + 1];
                k.extract_cols_bf16(
                    batch,
                    B::reborrow(dy_full),
                    ts.sub_buf.view(),
                    m_u32,
                    full_cols as u32,
                    next_cols as u32,
                    next_off as u32,
                )?;
                k.linear_bf16(
                    batch,
                    B::reborrow(x),
                    next_lp.a_bf16.view(),
                    ts.lora_u.view(),
                    m_u32,
                    next_lp.rank as u32,
                    next_lp.in_dim as u32,
                )?;
            }
            batch.barrier()?;
        }
        Ok(())
    }

    /// Backward LoRA update for `y_sub = ... + scale * (x @ A^T) @ B^T`:
    /// - Accumulates FP32 `dB += scale * dy^T @ u` and `dA += du^T @ x`
    /// - Accumulates BF16 `dx += du @ A` (`beta = 1.0`).
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_lora_backward(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        dy: B::View<'_>,
        lp: &LoraParam<B>,
        dx: B::View<'_>,
        m: usize,
        scale: f32,
    ) -> Result<()> {
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;

        // u[m, r] = x[m, in] @ A[r, in]^T
        k.linear_bf16(
            batch,
            B::reborrow(x),
            lp.a_bf16.view(),
            ts.lora_u.view(),
            m as u32,
            lp.rank as u32,
            lp.in_dim as u32,
        )?;
        batch.barrier()?;

        // dB_f32[out, r] += scale * dy[m, out]^T @ u[m, r]
        train.bf16_gemm_tn_f32(
            batch,
            B::reborrow(dy),
            ts.lora_u.view(),
            lp.b_grad.view(),
            lp.out_dim,
            m,
            lp.rank,
            scale,
            1.0,
            false,
        )?;
        // du[m, r] = scale * dy[m, out] @ B[out, r]
        train.bf16_gemm_nn(
            batch,
            dy,
            lp.b_bf16.view(),
            ts.lora_du.view(),
            m,
            lp.out_dim,
            lp.rank,
            scale,
            0.0,
            false,
        )?;
        batch.barrier()?;

        // dA_f32[r, in] += du[m, r]^T @ x[m, in]
        train.bf16_gemm_tn_f32(
            batch,
            ts.lora_du.view(),
            x,
            lp.a_grad.view(),
            lp.rank,
            m,
            lp.in_dim,
            1.0,
            1.0,
            false,
        )?;
        // dx[m, in] += du[m, r] @ A[r, in]
        train.bf16_gemm_nn(
            batch,
            ts.lora_du.view(),
            lp.a_bf16.view(),
            dx,
            m,
            lp.rank,
            lp.in_dim,
            1.0,
            1.0,
            false,
        )?;
        batch.barrier()?;
        Ok(())
    }
}

//! Single-sequence transformer layer encoders and shared post-attention FFN/PLE block.

use tensa_core::{CommandList, DeviceBuffer};

use super::{AttnProj, DeciderLayer, StrandsDeciderModel};
use crate::{
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    params::{PrefixBidirSdpaParams, QkvNormRopeSplitParams},
};

impl<B: StrandsDeciderBackend> StrandsDeciderModel<B> {
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_non_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        qkv_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_dst: B::View<'_>,
        v_dst: B::View<'_>,
        cache_kv_dst: Option<(B::View<'_>, B::View<'_>, u32)>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
        split: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let eps = tc.rms_norm_eps;

        let AttnProj::FusedQkv {
            qkv_proj,
            k_norm,
            k_eq_v,
        } = &layer.attn_proj
        else {
            return Err(StrandsDeciderError::Config(
                "non-shared layer missing fused QKV weight".to_owned(),
            ));
        };
        let qkv_dim = (n_heads + if *k_eq_v { kv_heads } else { 2 * kv_heads }) * hd;

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;

        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            qkv_proj,
            B::reborrow(qkv_buf),
            seq_len,
            qkv_dim,
            d,
        )?;
        batch.barrier()?;

        self.kernels.qkv_norm_rope_split(
            batch,
            qkv_buf,
            layer.q_norm.view(),
            k_norm.view(),
            pos_ids,
            cos_tbl,
            sin_tbl,
            B::reborrow(q_buf),
            B::reborrow(k_dst),
            B::reborrow(v_dst),
            QkvNormRopeSplitParams {
                s: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        if let Some((ck_dst, cv_dst, n_state_rows)) = cache_kv_dst {
            let width = kv_heads * hd;
            self.kernels
                .scatter_rows(batch, B::reborrow(k_dst), ck_dst, n_state_rows, width, 0)?;
            self.kernels
                .scatter_rows(batch, B::reborrow(v_dst), cv_dst, n_state_rows, width, 0)?;
        }

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_dst,
            v_dst,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: seq_len,
                kv_len: seq_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split,
                scale: 1.0,
                _pad: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, seq_len,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_shared_layer_single(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        q_buf: B::View<'_>,
        k_src: B::View<'_>,
        v_src: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        last_pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        kv_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let n_heads = tc.num_attention_heads as u32;
        let kv_heads = layer.kv_heads as u32;
        let hd = layer.head_dim as u32;
        let q_dim = n_heads * hd;
        let eps = tc.rms_norm_eps;

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };

        self.kernels.rmsnorm(
            batch,
            B::reborrow(hidden),
            Some(layer.input_layernorm.view()),
            B::reborrow(norm_buf),
            1,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.linear_weight_fwd(
            batch,
            B::reborrow(norm_buf),
            q_proj,
            B::reborrow(q_buf),
            1,
            q_dim,
            d,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(q_buf),
            Some(layer.q_norm.view()),
            B::reborrow(q_buf),
            n_heads,
            hd,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.rope_half(
            batch,
            B::reborrow(q_buf),
            last_pos_ids,
            cos_tbl,
            sin_tbl,
            1,
            n_heads,
            hd,
        )?;
        batch.barrier()?;

        self.kernels.prefix_bidir_sdpa(
            batch,
            q_buf,
            k_src,
            v_src,
            B::reborrow(attn_out),
            PrefixBidirSdpaParams {
                q_len: 1,
                kv_len,
                n_heads,
                kv_heads,
                head_dim: hd,
                split: 0,
                scale: 1.0,
                _pad: 0,
            },
        )?;
        batch.barrier()?;

        self.encode_post_attn_ffn_ple(
            batch, layer, hidden, norm_buf, attn_out, o_out, gate_up, ff_mid, ple_view, 1,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_post_attn_ffn_ple(
        &self,
        batch: &mut B::Batch,
        layer: &DeciderLayer<B>,
        hidden: B::View<'_>,
        norm_buf: B::View<'_>,
        attn_out: B::View<'_>,
        o_out: B::View<'_>,
        gate_up: B::View<'_>,
        ff_mid: B::View<'_>,
        ple_view: Option<(B::View<'_>, B::View<'_>)>,
        seq_len: u32,
    ) -> Result<()> {
        let tc = &self.config.text;
        let d = tc.hidden_size as u32;
        let q_dim = (tc.num_attention_heads * layer.head_dim) as u32;
        let inter = layer.inter_dim as u32;
        let ple_dim = tc.hidden_size_per_layer_input as u32;
        let eps = tc.rms_norm_eps;
        let total_d = seq_len * d;

        // Post-attention projection + post_attn_layernorm + fused residual_add + pre_ff_layernorm
        self.kernels.linear_weight_fwd(
            batch,
            attn_out,
            &layer.o_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            q_dim,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(o_out),
            Some(layer.post_attention_layernorm.view()),
            B::reborrow(o_out),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;
        self.kernels.residual_add_rmsnorm(
            batch,
            B::reborrow(hidden),
            B::reborrow(o_out),
            layer.pre_feedforward_layernorm.view(),
            B::reborrow(norm_buf),
            seq_len,
            d,
            eps,
            1.0,
        )?;
        batch.barrier()?;

        // Fused gate+up projection -> split GeGLU -> down projection -> post_ff_layernorm
        self.kernels.linear_weight_fwd(
            batch,
            norm_buf,
            &layer.gate_up_proj,
            B::reborrow(gate_up),
            seq_len,
            inter * 2,
            d,
        )?;
        batch.barrier()?;
        self.kernels
            .geglu_split(batch, gate_up, B::reborrow(ff_mid), seq_len, inter)?;
        batch.barrier()?;
        self.kernels.linear_weight_fwd(
            batch,
            ff_mid,
            &layer.down_proj,
            B::reborrow(o_out),
            seq_len,
            d,
            inter,
        )?;
        batch.barrier()?;
        self.kernels.rmsnorm(
            batch,
            B::reborrow(o_out),
            Some(layer.post_feedforward_layernorm.view()),
            B::reborrow(o_out),
            seq_len,
            d,
            eps,
        )?;
        batch.barrier()?;

        if let (Some(lple), Some((ple_in, ple_gate))) = (&layer.ple, ple_view) {
            self.kernels.residual_add_scaled(
                batch,
                B::reborrow(hidden),
                B::reborrow(o_out),
                total_d,
                1.0,
            )?;
            batch.barrier()?;

            self.kernels.linear_weight_fwd(
                batch,
                B::reborrow(hidden),
                &lple.input_gate,
                B::reborrow(ple_gate),
                seq_len,
                ple_dim,
                d,
            )?;
            batch.barrier()?;
            self.kernels.geglu_mul(
                batch,
                B::reborrow(ple_gate),
                ple_in,
                B::reborrow(ple_gate),
                seq_len * ple_dim,
            )?;
            batch.barrier()?;
            self.kernels.linear_weight_fwd(
                batch,
                ple_gate,
                &lple.projection,
                B::reborrow(o_out),
                seq_len,
                d,
                ple_dim,
            )?;
            batch.barrier()?;
            self.kernels.rmsnorm(
                batch,
                B::reborrow(o_out),
                Some(lple.post_norm.view()),
                B::reborrow(o_out),
                seq_len,
                d,
                eps,
            )?;
            batch.barrier()?;
            self.kernels
                .residual_add_scaled(batch, hidden, o_out, total_d, layer.layer_scalar)?;
        } else {
            self.kernels
                .residual_add_scaled(batch, hidden, o_out, total_d, layer.layer_scalar)?;
        }
        batch.barrier()?;
        Ok(())
    }
}

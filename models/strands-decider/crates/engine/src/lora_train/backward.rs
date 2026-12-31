//! GPU backward pass orchestration across readout, KV-shared layers, and checkpointed non-shared
//! layers.

use tensa_core::{CommandList, DeviceBuffer};
use tensa_ops::{SdpaBwdParams, SdpaMaskMode};

use super::{config::PackedSeq, trainer::LoraTrainer};
use crate::{
    config::LayerAttentionType,
    error::{Result, StrandsDeciderError},
    kernels::StrandsDeciderBackend,
    model::AttnProj,
    params::QkvNormRopeSplitParams,
};

impl<B: StrandsDeciderBackend> LoraTrainer<B> {
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub(super) fn encode_backward_from_d_logits(
        &self,
        batch: &mut B::Batch,
        d_logits_raw: B::View<'_>,
        pos_buf: B::View<'_>,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        last_rows: &[u32],
        total_s: usize,
        v_opts: usize,
        min_lora_layer: usize,
        need_kv_grads: bool,
        use_ns_cache: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let first_shared = tc.first_kv_shared_layer();
        let num_layers = tc.num_hidden_layers;
        let eps = tc.rms_norm_eps;
        let train = self.model.kernels.train_ops();

        // Readout linear backward: d_final_hidden[B, D] = d_logits_raw[B, V] @ readout_W[V, D]
        let readout_slice = self.readout_weight_gpu.slice(0, v_opts * d * 2)?;
        train.bf16_gemm_nn(
            batch,
            d_logits_raw,
            readout_slice,
            self.scratch.d_final_hidden.view(),
            batch_size,
            v_opts,
            d,
            1.0,
            0.0,
            false,
        )?;
        batch.barrier()?;

        // Final RMSNorm backward -> dh_sliced[B, D]
        train.rmsnorm_bwd_bf16(
            batch,
            self.scratch.pre_final_hidden.view(),
            self.model.final_norm.view(),
            self.scratch.d_final_hidden.view(),
            self.scratch.dh_sliced.view(),
            batch_size,
            d,
            true,
            eps,
            0.0,
        )?;

        // Zero FP32 shared KV gradient accumulators before sweeping layers (L-1)..first_shared
        if need_kv_grads {
            let fl_kv_h = tc
                .num_global_key_value_heads
                .unwrap_or(tc.num_key_value_heads);
            let sl_kv_elems = (total_s * tc.num_key_value_heads * tc.head_dim) as u32;
            let fl_kv_elems = (total_s * fl_kv_h * tc.global_head_dim) as u32;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dk_shared_sl_f32.view(),
                sl_kv_elems,
            )?;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dv_shared_sl_f32.view(),
                sl_kv_elems,
            )?;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dk_shared_fl_f32.view(),
                fl_kv_elems,
            )?;
            self.model.kernels.zero_u32(
                batch,
                self.scratch.dv_shared_fl_f32.view(),
                fl_kv_elems,
            )?;
        }
        batch.barrier()?;

        // Backward across KV-shared layers (num_layers-1 ..= max(first_shared, min_lora_layer))
        let shared_stop = first_shared.max(min_lora_layer);
        for l in (shared_stop..num_layers).rev() {
            self.encode_shared_layer_backward(
                batch,
                l,
                B::reborrow(last_pos_buf),
                seqs,
                need_kv_grads,
            )?;
        }

        // Expand dh_sliced[B, D] into dh_full[total_s, D] at `last_rows[0..B]`
        if need_kv_grads {
            if batch_size == 1 {
                self.model.kernels.scatter_single_row_zero(
                    batch,
                    self.scratch.dh_sliced.view(),
                    self.scratch.dh_full.view(),
                    total_s as u32,
                    d as u32,
                    last_rows[0],
                )?;
                batch.barrier()?;
            } else {
                self.model.kernels.zero_u32(
                    batch,
                    self.scratch.dh_full.view(),
                    (total_s * d).div_ceil(2) as u32,
                )?;
                batch.barrier()?;
                for (bi, &dst_row) in last_rows.iter().enumerate() {
                    let src_row = self.scratch.dh_sliced.slice(bi * d * 2, d * 2)?;
                    self.model.kernels.scatter_rows(
                        batch,
                        src_row,
                        self.scratch.dh_full.view(),
                        1,
                        d as u32,
                        dst_row,
                    )?;
                }
                batch.barrier()?;
            }

            for l in (min_lora_layer..first_shared).rev() {
                self.encode_non_shared_layer_backward(
                    batch,
                    l,
                    B::reborrow(pos_buf),
                    seqs,
                    total_s,
                    l > min_lora_layer,
                    use_ns_cache,
                )?;
            }
        }
        Ok(())
    }

    /// Runs backward for KV-shared layer `l >= first_shared` on `[B, D]` (zero recompute),
    /// updating `dh_sliced` in place and accumulating FP32 `dK_shared / dV_shared` + LoRA grads.
    #[allow(clippy::cast_possible_truncation)]
    fn encode_shared_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        last_pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        need_kv_grads: bool,
    ) -> Result<()> {
        let batch_size = seqs.len();
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let first_shared = tc.first_kv_shared_layer();
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;
        let c = &ts.shared_caches[l - first_shared];
        let scale = self.config.scale();

        let AttnProj::SharedQOnly { q_proj } = &layer.attn_proj else {
            return Err(StrandsDeciderError::Config(
                "shared layer missing Q-only weight".to_owned(),
            ));
        };
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let inter = layer.inter_dim;

        // 1. Undo layer_scalar + PLE + MLP + o_proj backward -> `d_attn_out[B, q_dim]`
        let ple_in_opt = ts
            .ple_sliced
            .as_ref()
            .map(|b| b.slice(l * batch_size * ple_dim * 2, batch_size * ple_dim * 2))
            .transpose()?;
        self.encode_ple_mlp_oproj_backward(
            batch,
            layer,
            lora,
            ts.dh_sliced.view(),
            c.h1.view(),
            c.n2.view(),
            c.gate_up.view(),
            c.ff_mid.view(),
            c.down_raw.view(),
            c.attn_out.view(),
            c.o_raw.view(),
            ple_in_opt,
            c.pg_raw.as_ref().map(DeviceBuffer::view),
            c.pg_act.as_ref().map(DeviceBuffer::view),
            c.p_proj.as_ref().map(DeviceBuffer::view),
            batch_size,
            inter,
            q_dim,
            scale,
        )?;

        // 2. Concurrent per-sequence SDPA backward (q_len = 1, accumulate_kv = 1)
        let (cos_v, sin_v, k_src_buf, v_src_buf, dk_dst_buf, dv_dst_buf) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => (
                self.rope.sl_cos.view(),
                self.rope.sl_sin.view(),
                &ts.shared_sl_k,
                &ts.shared_sl_v,
                &ts.dk_shared_sl_f32,
                &ts.dv_shared_sl_f32,
            ),
            LayerAttentionType::FullAttention => (
                self.rope.fl_cos.view(),
                self.rope.fl_sin.view(),
                &ts.shared_fl_k,
                &ts.shared_fl_v,
                &ts.dk_shared_fl_f32,
                &ts.dv_shared_fl_f32,
            ),
        };
        for (bi, seq) in seqs.iter().enumerate() {
            let sdpa_p = SdpaBwdParams {
                q_len: 1,
                kv_len: seq.seq_len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::FullBidir as u32,
                split_or_window: 0,
                accumulate_kv: 1,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let q_sl = c.q.slice(bi * q_dim * 2, q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = c.attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
            let do_sl = ts.d_attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
            let dq_sl = ts.d_q.slice(bi * q_dim * 2, q_dim * 2)?;
            let lse_sl = ts.lse_f32.slice(bi * n_heads * 4, n_heads * 4)?;
            let del_sl = ts.delta_f32.slice(bi * n_heads * 4, n_heads * 4)?;
            train.sdpa_bwd_dq_lse_bf16(
                batch, q_sl, k_sl, v_sl, o_sl, do_sl, dq_sl, lse_sl, del_sl, &sdpa_p,
            )?;
        }
        batch.barrier()?;
        if need_kv_grads {
            for (bi, seq) in seqs.iter().enumerate() {
                let sdpa_p = SdpaBwdParams {
                    q_len: 1,
                    kv_len: seq.seq_len as u32,
                    n_heads: n_heads as u32,
                    kv_heads: kv_h as u32,
                    head_dim: hd as u32,
                    mask_mode: SdpaMaskMode::FullBidir as u32,
                    split_or_window: 0,
                    accumulate_kv: 1,
                    scale: 1.0,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                let q_sl = c.q.slice(bi * q_dim * 2, q_dim * 2)?;
                let k_sl =
                    k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
                let v_sl =
                    v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
                let do_sl = ts.d_attn_out.slice(bi * q_dim * 2, q_dim * 2)?;
                let lse_sl = ts.lse_f32.slice(bi * n_heads * 4, n_heads * 4)?;
                let del_sl = ts.delta_f32.slice(bi * n_heads * 4, n_heads * 4)?;
                let dk_sl =
                    dk_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
                let dv_sl =
                    dv_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
                train.sdpa_bwd_dkv_bf16(
                    batch, q_sl, k_sl, v_sl, do_sl, lse_sl, del_sl, dk_sl, dv_sl, &sdpa_p,
                )?;
            }
        }

        // 3. Inverse RoPE -> q_norm backward -> q_proj + LoRA_q backward -> input_layernorm bwd
        train.rope_bwd_bf16(
            batch,
            ts.d_q.view(),
            last_pos_buf,
            cos_v,
            sin_v,
            ts.d_q_normed.view(),
            batch_size,
            n_heads,
            hd,
        )?;
        batch.barrier()?;
        train.rmsnorm_bwd_bf16(
            batch,
            c.q_raw.view(),
            layer.q_norm.view(),
            ts.d_q_normed.view(),
            ts.d_q_raw.view(),
            batch_size * n_heads,
            hd,
            true,
            eps,
            0.0,
        )?;
        batch.barrier()?;
        k.linear_weight_bwd(
            batch,
            ts.d_q_raw.view(),
            q_proj,
            ts.d_n.view(),
            batch_size,
            q_dim,
            d,
            1.0,
            0.0,
        )?;
        if let Some(lp) = &lora.q {
            // Base q_proj GEMM and LoRA u = n1 @ A^T are independent; barrier inside
            // encode_lora_backward synchronizes both before d_n += du @ A.
            self.encode_lora_backward(
                batch,
                c.n1.view(),
                ts.d_q_raw.view(),
                lp,
                ts.d_n.view(),
                batch_size,
                scale,
            )?;
        } else {
            batch.barrier()?;
        }
        train.rmsnorm_bwd_bf16(
            batch,
            c.h_in.view(),
            layer.input_layernorm.view(),
            ts.d_n.view(),
            ts.dh_sliced.view(),
            batch_size,
            d,
            true,
            eps,
            1.0,
        )?;
        batch.barrier()?;
        Ok(())
    }

    /// Runs exact backward for layer `l < first_shared` on packed `[total_s, D]`, folding any
    /// accumulated FP32 shared KV gradients at anchor layers. Reads directly from `ts.ns_caches[l]`
    /// when `use_ns_cache` is `true` (zero recomputation), otherwise recomputes from
    /// `layer_inputs[l]`.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    fn encode_non_shared_layer_backward(
        &self,
        batch: &mut B::Batch,
        l: usize,
        pos_buf: B::View<'_>,
        seqs: &[PackedSeq],
        total_s: usize,
        propagate_dh: bool,
        use_ns_cache: bool,
    ) -> Result<()> {
        let tc = &self.model.config.text;
        let d = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let ple_dim = tc.hidden_size_per_layer_input;
        let eps = tc.rms_norm_eps;
        let layer = &self.model.layers[l];
        let lora = &self.layers[l];
        let k = &self.model.kernels;
        let train = k.train_ops();
        let ts = &self.scratch;
        let scale = self.config.scale();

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
        let hd = layer.head_dim;
        let kv_h = layer.kv_heads;
        let q_dim = n_heads * hd;
        let kv_dim = kv_h * hd;
        let qkv_dim = q_dim + if *k_eq_v { kv_dim } else { 2 * kv_dim };
        let inter = layer.inter_dim;
        let s_u32 = total_s as u32;

        // 1. Recompute layer `l` forward intermediates ONLY when not cached!
        if !use_ns_cache {
            self.encode_non_shared_layer_forward(
                batch,
                l,
                ts.layer_inputs[l].view(),
                None,
                B::reborrow(pos_buf),
                seqs,
                total_s,
                false,
                false,
                true,
            )?;
        }
        let acts = if use_ns_cache {
            &ts.ns_caches[l]
        } else {
            &ts.ns_scratch
        };
        let (k_src_buf, v_src_buf) = if use_ns_cache && layer.stores_shared_kv {
            match layer.attn_type {
                LayerAttentionType::SlidingAttention => (&ts.shared_sl_k, &ts.shared_sl_v),
                LayerAttentionType::FullAttention => (&ts.shared_fl_k, &ts.shared_fl_v),
            }
        } else {
            (&acts.k, &acts.v)
        };

        // 2. Undo layer_scalar + PLE + MLP + o_proj backward -> `d_attn_out[total_s, q_dim]`
        let ple_in_opt = ts
            .ple_layer_major
            .as_ref()
            .map(|b| b.slice(l * total_s * ple_dim * 2, total_s * ple_dim * 2))
            .transpose()?;
        self.encode_ple_mlp_oproj_backward(
            batch,
            layer,
            lora,
            ts.dh_full.view(),
            acts.h1.view(),
            acts.n2.view(),
            acts.gate_up.view(),
            acts.ff_mid.view(),
            acts.down_raw.view(),
            acts.attn_out.view(),
            acts.o_raw.view(),
            ple_in_opt,
            acts.pg_raw.as_ref().map(DeviceBuffer::view),
            acts.pg_act.as_ref().map(DeviceBuffer::view),
            acts.p_proj.as_ref().map(DeviceBuffer::view),
            total_s,
            inter,
            q_dim,
            scale,
        )?;

        // 3. Packed varlen SDPA backward (concurrent across sequences, folding into shared KV!)
        let (cos_v, sin_v) = match layer.attn_type {
            LayerAttentionType::SlidingAttention => {
                (self.rope.sl_cos.view(), self.rope.sl_sin.view())
            }
            LayerAttentionType::FullAttention => (self.rope.fl_cos.view(), self.rope.fl_sin.view()),
        };
        let (dk_dst_buf, dv_dst_buf, acc_kv) = if layer.stores_shared_kv {
            match layer.attn_type {
                LayerAttentionType::SlidingAttention => {
                    (&ts.dk_shared_sl_f32, &ts.dv_shared_sl_f32, 1_u32)
                }
                LayerAttentionType::FullAttention => {
                    (&ts.dk_shared_fl_f32, &ts.dv_shared_fl_f32, 1_u32)
                }
            }
        } else {
            (&ts.dk_tmp_f32, &ts.dv_tmp_f32, 0_u32)
        };
        for seq in seqs {
            let sdpa_p = SdpaBwdParams {
                q_len: seq.seq_len as u32,
                kv_len: seq.seq_len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::PrefixBidir as u32,
                split_or_window: seq.state_len as u32,
                accumulate_kv: acc_kv,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let q_sl = acts
                .q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let o_sl = acts
                .attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let do_sl = ts
                .d_attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let dq_sl = ts
                .d_q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let lse_sl = ts
                .lse_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            let del_sl = ts
                .delta_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            train.sdpa_bwd_dq_lse_bf16(
                batch, q_sl, k_sl, v_sl, o_sl, do_sl, dq_sl, lse_sl, del_sl, &sdpa_p,
            )?;
        }
        batch.barrier()?;
        for seq in seqs {
            let sdpa_p = SdpaBwdParams {
                q_len: seq.seq_len as u32,
                kv_len: seq.seq_len as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                mask_mode: SdpaMaskMode::PrefixBidir as u32,
                split_or_window: seq.state_len as u32,
                accumulate_kv: acc_kv,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let q_sl = acts
                .q
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let k_sl = k_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let v_sl = v_src_buf.slice(seq.row_offset * kv_dim * 2, seq.seq_len * kv_dim * 2)?;
            let do_sl = ts
                .d_attn_out
                .slice(seq.row_offset * q_dim * 2, seq.seq_len * q_dim * 2)?;
            let lse_sl = ts
                .lse_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            let del_sl = ts
                .delta_f32
                .slice(seq.row_offset * n_heads * 4, seq.seq_len * n_heads * 4)?;
            let dk_sl = dk_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
            let dv_sl = dv_dst_buf.slice(seq.row_offset * kv_dim * 4, seq.seq_len * kv_dim * 4)?;
            train.sdpa_bwd_dkv_bf16(
                batch, q_sl, k_sl, v_sl, do_sl, lse_sl, del_sl, dk_sl, dv_sl, &sdpa_p,
            )?;
        }
        batch.barrier()?;

        // 4. Fused QKV inverse-RoPE + q_norm / k_norm / v_norm backward -> d_qkv[total_s, qkv_dim]
        k.qkv_norm_rope_split_bwd(
            batch,
            acts.qkv.view(),
            layer.q_norm.view(),
            k_norm.view(),
            pos_buf,
            cos_v,
            sin_v,
            ts.d_q.view(),
            dk_dst_buf.view(),
            dv_dst_buf.view(),
            ts.d_qkv.view(),
            QkvNormRopeSplitParams {
                s: s_u32,
                n_heads: n_heads as u32,
                kv_heads: kv_h as u32,
                head_dim: hd as u32,
                k_eq_v: u32::from(*k_eq_v),
                eps,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.barrier()?;

        // 5. Base qkv_proj backward + pipelined LoRA_{q, k, v} backward -> d_n[total_s, D]
        k.linear_weight_bwd(
            batch,
            ts.d_qkv.view(),
            qkv_proj,
            ts.d_n.view(),
            total_s,
            qkv_dim,
            d,
            1.0,
            0.0,
        )?;
        self.encode_lora_backward_sliced_overlapped(
            batch,
            acts.n1.view(),
            ts.d_qkv.view(),
            &[
                (lora.q.as_ref(), 0, q_dim),
                (lora.k.as_ref(), q_dim, kv_dim),
                (lora.v.as_ref(), q_dim + kv_dim, kv_dim),
            ],
            ts.d_n.view(),
            total_s,
            qkv_dim,
            scale,
        )?;

        // 6. input_layernorm backward accumulated directly into dh_full[S, D]
        if propagate_dh {
            train.rmsnorm_bwd_bf16(
                batch,
                ts.layer_inputs[l].view(),
                layer.input_layernorm.view(),
                ts.d_n.view(),
                ts.dh_full.view(),
                total_s,
                d,
                true,
                eps,
                1.0,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }
}

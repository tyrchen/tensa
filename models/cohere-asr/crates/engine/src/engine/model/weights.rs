use crate::metal_runtime::{MetalBuffer, WeightMatrix};

pub(super) struct SubsamplerWeights {
    pub(super) conv0_w: MetalBuffer,
    pub(super) conv0_b: MetalBuffer,
    pub(super) conv2_w: MetalBuffer,
    pub(super) conv2_b: MetalBuffer,
    pub(super) conv3_w: MetalBuffer,
    pub(super) conv3_b: MetalBuffer,
    pub(super) conv5_w: MetalBuffer,
    pub(super) conv5_b: MetalBuffer,
    pub(super) conv6_w: MetalBuffer,
    pub(super) conv6_b: MetalBuffer,
    pub(super) out_w: WeightMatrix,
    pub(super) out_b: MetalBuffer,
}

pub(super) struct EncoderFfnWeights {
    pub(super) gate_up_w: WeightMatrix,
    pub(super) gate_up_b: MetalBuffer,
    pub(super) down_w: WeightMatrix,
    pub(super) down_b: MetalBuffer,
}

pub(super) struct EncoderLayerWeights {
    pub(super) norm_ff1: MetalBuffer,
    pub(super) ff1: EncoderFfnWeights,
    pub(super) norm_self_att: MetalBuffer,
    pub(super) linear_qkv: WeightMatrix,
    pub(super) q_norm: MetalBuffer,
    pub(super) k_norm: MetalBuffer,
    pub(super) linear_out_w: WeightMatrix,
    pub(super) linear_out_b: MetalBuffer,
    pub(super) norm_conv: MetalBuffer,
    pub(super) pw_conv1_w: WeightMatrix,
    pub(super) pw_conv1_b: MetalBuffer,
    pub(super) dw_conv_folded_w: MetalBuffer,
    pub(super) dw_conv_folded_b: MetalBuffer,
    pub(super) pw_conv2_w: WeightMatrix,
    pub(super) pw_conv2_b: MetalBuffer,
    pub(super) norm_ff2: MetalBuffer,
    pub(super) ff2: EncoderFfnWeights,
}

pub(super) struct DecoderLayerWeights {
    pub(super) self_norm: MetalBuffer,
    pub(super) self_qkv: WeightMatrix,
    pub(super) self_o: WeightMatrix,
    pub(super) self_q_norm: MetalBuffer,
    pub(super) self_k_norm: MetalBuffer,
    pub(super) cross_norm: MetalBuffer,
    pub(super) cross_q: WeightMatrix,
    pub(super) cross_k: WeightMatrix,
    pub(super) cross_v: WeightMatrix,
    pub(super) cross_o: WeightMatrix,
    pub(super) cross_q_norm: MetalBuffer,
    pub(super) cross_k_norm: MetalBuffer,
    pub(super) ffn_norm: MetalBuffer,
    pub(super) ffn_gate_up: WeightMatrix,
    pub(super) ffn_down: WeightMatrix,
}

pub(super) struct BoundaryBlockWeights {
    pub(super) norm_w: MetalBuffer,
    pub(super) norm_b: MetalBuffer,
    pub(super) conv_w_t: MetalBuffer,
    pub(super) conv_b: MetalBuffer,
    pub(super) pw_w: MetalBuffer,
    pub(super) pw_b: MetalBuffer,
    pub(super) dilation: usize,
}

pub(super) struct AlignmentHeadWeights {
    pub(super) ctc_w: MetalBuffer,
    pub(super) ctc_b: MetalBuffer,
    pub(super) enc_proj_w: MetalBuffer,
    pub(super) enc_proj_b: MetalBuffer,
    pub(super) sub: MetalBuffer,
    pub(super) mel_proj_w_t: MetalBuffer,
    pub(super) mel_proj_b: MetalBuffer,
    pub(super) blocks: Vec<BoundaryBlockWeights>,
    pub(super) out_w: MetalBuffer,
    pub(super) out_b: MetalBuffer,
}

pub(super) struct StaticCaches {
    // Self-attention KV caches per decoder layer: [MAX_DEC_BATCH, MAX_DEC_TOKENS, n_kv_heads *
    // head_dim] bf16
    pub(super) self_k: Vec<MetalBuffer>,
    pub(super) self_v: Vec<MetalBuffer>,
    // Cross-attention KV caches per decoder layer: [MAX_ENC_FRAMES, d_dec] bf16 (reused across
    // verbatim & clean!)
    pub(super) cross_k: Vec<MetalBuffer>,
    pub(super) cross_v: Vec<MetalBuffer>,
    // Persistent scratch buffers for encoder hidden states captured for alignment
    pub(super) h_ctc: MetalBuffer,
    pub(super) h_wb: MetalBuffer,
    // Input / output buffers for mel, alignment logits, token IDs, and argmax
    pub(super) mel_f32: MetalBuffer,
    pub(super) ctc_logits_f32: MetalBuffer,
    pub(super) boundary_logits_f32: MetalBuffer,
    pub(super) token_ids_u32: MetalBuffer,
    pub(super) pos_offset_u32: MetalBuffer,
    pub(super) argmax_vals: MetalBuffer,
    pub(super) argmax_idxs: MetalBuffer,
    pub(super) argmax_out: MetalBuffer,
    pub(super) logits_f32: MetalBuffer,
    pub(super) valid_enc_frames: usize,
}

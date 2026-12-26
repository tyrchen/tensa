//! Stage 0 Emotion Vector Extractor (`raw/emo.safetensors`, `ConformerEncoder` +
//! `PerceiverResampler` + `emovec_layer` + `emo_layer`) on native Apple Metal.
//!
//! Uses fused online-softmax Transformer-XL relative-position attention (`rel_pos_attn_f32`)
//! and Perceiver cross-attention (`sdpa_full_f32`) with zero 4D score-matrix allocations.

use std::{path::Path, sync::Arc};

use crate::{
    core::{
        error::{IndexTtsError, Result},
        models::{
            CoreMetal, FilteredWeights, ModelWeightKind, SafeTensorsLoader, Tensor,
            metal::metal_err,
        },
    },
    metal_runtime::{
        BufferSlice, CommandBatch, MetalBuffer, ScratchArena,
        ops::{BinaryOp, GatedSplitMode, UnaryAct},
    },
};

/// Input semantic feature dimension (`1024`).
pub const EMO_ENC_IN_DIM: usize = 1_024;
/// Conformer encoder hidden dimension (`512`).
pub const EMO_ENC_DIM: usize = 512;
/// Number of Conformer encoder blocks (`4`).
pub const EMO_ENC_BLOCKS: usize = 4;
/// Number of Conformer attention heads (`4`).
pub const EMO_ENC_HEADS: usize = 4;
/// Per-head dimension in the Conformer encoder (`128`).
pub const EMO_ENC_HEAD_DIM: usize = EMO_ENC_DIM / EMO_ENC_HEADS;
/// Conformer feed-forward hidden units (`1024`).
pub const EMO_ENC_FF_UNITS: usize = 1_024;
/// Conformer depthwise convolution kernel size (`15`).
pub const EMO_CONV_KERNEL: usize = 15;
/// Conformer depthwise convolution symmetric padding (`7`).
pub const EMO_CONV_PADDING: i32 = 7;
/// `Conv2d(k=3, s=2)` flattened feature dimension (`512 * ((1024 - 1) / 2) = 261632`).
pub const EMO_SUBSAMPLE_FLATTENED: usize = EMO_ENC_DIM * ((EMO_ENC_IN_DIM - 1) / 2);
/// Perceiver resampler model dimension (`1024`).
pub const EMO_PERC_DIM: usize = 1_024;
/// Perceiver resampler depth (`2`).
pub const EMO_PERC_DEPTH: usize = 2;
/// Perceiver resampler head count (`4`).
pub const EMO_PERC_HEADS: usize = 4;
/// Perceiver resampler per-head dimension (`64`).
pub const EMO_PERC_HEAD_DIM: usize = 64;
/// Perceiver inner attention dimension (`256`).
pub const EMO_PERC_INNER: usize = EMO_PERC_HEADS * EMO_PERC_HEAD_DIM;
/// Perceiver `GEGLU` feed-forward inner dimension (`1365`).
pub const EMO_PERC_FF_INNER: usize = (EMO_PERC_DIM * 2 * 2) / 3;
/// Output emotion conditioning dimension (`1280`).
pub const EMO_MODEL_DIM: usize = 1_280;
/// `LayerNorm` epsilon (`1e-5`).
pub const EMO_NORM_EPS: f32 = 1e-5;

const MASK_NEG: f32 = -1e30;
const PERC_ATTN_SCALE: f32 = 0.125; // 64^-0.5

#[derive(Debug, Clone)]
struct RelPosAttention {
    q_weight: Arc<MetalBuffer>,
    q_bias: Arc<MetalBuffer>,
    k_weight: Arc<MetalBuffer>,
    k_bias: Arc<MetalBuffer>,
    v_weight: Arc<MetalBuffer>,
    v_bias: Arc<MetalBuffer>,
    out_weight: Arc<MetalBuffer>,
    out_bias: Arc<MetalBuffer>,
    pos_weight: Arc<MetalBuffer>,
    pos_bias_u: Arc<MetalBuffer>,
    pos_bias_v: Arc<MetalBuffer>,
}

impl RelPosAttention {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            q_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_q.weight"),
                &[EMO_ENC_DIM, EMO_ENC_DIM],
                rt,
            )?,
            q_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_q.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            k_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_k.weight"),
                &[EMO_ENC_DIM, EMO_ENC_DIM],
                rt,
            )?,
            k_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_k.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            v_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_v.weight"),
                &[EMO_ENC_DIM, EMO_ENC_DIM],
                rt,
            )?,
            v_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_v.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            out_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_out.weight"),
                &[EMO_ENC_DIM, EMO_ENC_DIM],
                rt,
            )?,
            out_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_out.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            pos_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_pos.weight"),
                &[EMO_ENC_DIM, EMO_ENC_DIM],
                rt,
            )?,
            pos_bias_u: weights.tensor_metal_shaped(
                &format!("{prefix}.pos_bias_u"),
                &[EMO_ENC_HEADS, EMO_ENC_HEAD_DIM],
                rt,
            )?,
            pos_bias_v: weights.tensor_metal_shaped(
                &format!("{prefix}.pos_bias_v"),
                &[EMO_ENC_HEADS, EMO_ENC_HEAD_DIM],
                rt,
            )?,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::many_single_char_names
    )]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        pos_emb: BufferSlice<'_>,
        amask: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let q = arena.alloc_f32(rows * EMO_ENC_DIM)?;
        let k = arena.alloc_f32(rows * EMO_ENC_DIM)?;
        let v = arena.alloc_f32(rows * EMO_ENC_DIM)?;
        let p = arena.alloc_f32(t * EMO_ENC_DIM)?;
        let attn = arena.alloc_f32(rows * EMO_ENC_DIM)?;

        rt.ops.matmul_f32(
            batch,
            x,
            self.q_weight.as_slice(),
            Some(self.q_bias.as_slice()),
            q,
            rows,
            EMO_ENC_DIM,
            EMO_ENC_DIM,
        );
        rt.ops.matmul_f32(
            batch,
            x,
            self.k_weight.as_slice(),
            Some(self.k_bias.as_slice()),
            k,
            rows,
            EMO_ENC_DIM,
            EMO_ENC_DIM,
        );
        rt.ops.matmul_f32(
            batch,
            x,
            self.v_weight.as_slice(),
            Some(self.v_bias.as_slice()),
            v,
            rows,
            EMO_ENC_DIM,
            EMO_ENC_DIM,
        );
        rt.ops.matmul_f32(
            batch,
            pos_emb,
            self.pos_weight.as_slice(),
            None,
            p,
            t,
            EMO_ENC_DIM,
            EMO_ENC_DIM,
        );

        let scale = 1.0_f32 / (EMO_ENC_HEAD_DIM as f32).sqrt();
        rt.ops.rel_pos_attn_f32(
            batch,
            q,
            k,
            v,
            p,
            self.pos_bias_u.as_slice(),
            self.pos_bias_v.as_slice(),
            Some(amask),
            attn,
            b,
            t,
            EMO_ENC_HEADS,
            EMO_ENC_HEAD_DIM,
            scale,
        );
        rt.ops.matmul_f32(
            batch,
            attn,
            self.out_weight.as_slice(),
            Some(self.out_bias.as_slice()),
            dst,
            rows,
            EMO_ENC_DIM,
            EMO_ENC_DIM,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct PositionwiseFeedForward {
    w1_weight: Arc<MetalBuffer>,
    w1_bias: Arc<MetalBuffer>,
    w2_weight: Arc<MetalBuffer>,
    w2_bias: Arc<MetalBuffer>,
}

impl PositionwiseFeedForward {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            w1_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.w_1.weight"),
                &[EMO_ENC_FF_UNITS, EMO_ENC_DIM],
                rt,
            )?,
            w1_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.w_1.bias"),
                &[EMO_ENC_FF_UNITS],
                rt,
            )?,
            w2_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.w_2.weight"),
                &[EMO_ENC_DIM, EMO_ENC_FF_UNITS],
                rt,
            )?,
            w2_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.w_2.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
        })
    }

    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let h = arena.alloc_f32(rows * EMO_ENC_FF_UNITS)?;
        rt.ops.matmul_f32(
            batch,
            x,
            self.w1_weight.as_slice(),
            Some(self.w1_bias.as_slice()),
            h,
            rows,
            EMO_ENC_DIM,
            EMO_ENC_FF_UNITS,
        );
        rt.ops
            .unary_act_f32(batch, h, h, rows * EMO_ENC_FF_UNITS, UnaryAct::Silu);
        rt.ops.matmul_f32(
            batch,
            h,
            self.w2_weight.as_slice(),
            Some(self.w2_bias.as_slice()),
            dst,
            rows,
            EMO_ENC_FF_UNITS,
            EMO_ENC_DIM,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct EmoConvolutionModule {
    pw1_weight: Arc<MetalBuffer>,
    pw1_bias: Arc<MetalBuffer>,
    dw_weight: Arc<MetalBuffer>,
    dw_bias: Arc<MetalBuffer>,
    norm_weight: Arc<MetalBuffer>,
    norm_bias: Arc<MetalBuffer>,
    pw2_weight: Arc<MetalBuffer>,
    pw2_bias: Arc<MetalBuffer>,
}

impl EmoConvolutionModule {
    fn from_weights(weights: &FilteredWeights, prefix: &str, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            pw1_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.pointwise_conv1.weight"),
                &[2 * EMO_ENC_DIM, 1, EMO_ENC_DIM],
                rt,
            )?,
            pw1_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.pointwise_conv1.bias"),
                &[2 * EMO_ENC_DIM],
                rt,
            )?,
            dw_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.depthwise_conv.weight"),
                &[EMO_ENC_DIM, EMO_CONV_KERNEL, 1],
                rt,
            )?,
            dw_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.depthwise_conv.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.norm.weight"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.norm.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            pw2_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.pointwise_conv2.weight"),
                &[EMO_ENC_DIM, 1, EMO_ENC_DIM],
                rt,
            )?,
            pw2_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.pointwise_conv2.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        vmask: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let masked = arena.alloc_f32(rows * EMO_ENC_DIM)?;
        let pw1 = arena.alloc_f32(rows * 2 * EMO_ENC_DIM)?;
        let glu = arena.alloc_f32(rows * EMO_ENC_DIM)?;
        let dw = arena.alloc_f32(rows * EMO_ENC_DIM)?;

        rt.ops
            .broadcast_row_mul_f32(batch, x, vmask, masked, rows, EMO_ENC_DIM);
        rt.ops.matmul_f32(
            batch,
            masked,
            self.pw1_weight.as_slice(),
            Some(self.pw1_bias.as_slice()),
            pw1,
            rows,
            EMO_ENC_DIM,
            2 * EMO_ENC_DIM,
        );
        rt.ops.gated_split_f32(
            batch,
            pw1,
            glu,
            rows,
            EMO_ENC_DIM,
            GatedSplitMode::GluSigmoid,
        );
        rt.audio.dw_conv1d_f32(
            batch,
            glu,
            self.dw_weight.as_slice(),
            Some(self.dw_bias.as_slice()),
            dw,
            b,
            t,
            t,
            EMO_ENC_DIM,
            EMO_CONV_KERNEL,
            1,
            1,
            EMO_CONV_PADDING,
        );
        rt.ops.layernorm_f32(
            batch,
            dw,
            Some(self.norm_weight.as_slice()),
            Some(self.norm_bias.as_slice()),
            glu,
            rows,
            EMO_ENC_DIM,
            EMO_NORM_EPS,
        );
        rt.ops
            .unary_act_f32(batch, glu, glu, rows * EMO_ENC_DIM, UnaryAct::Silu);
        rt.ops.matmul_f32(
            batch,
            glu,
            self.pw2_weight.as_slice(),
            Some(self.pw2_bias.as_slice()),
            dw,
            rows,
            EMO_ENC_DIM,
            EMO_ENC_DIM,
        );
        rt.ops
            .broadcast_row_mul_f32(batch, dw, vmask, dst, rows, EMO_ENC_DIM);
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct ConformerEncoderLayer {
    self_attn: RelPosAttention,
    feed_forward: PositionwiseFeedForward,
    conv_module: EmoConvolutionModule,
    norm_ff_weight: Arc<MetalBuffer>,
    norm_ff_bias: Arc<MetalBuffer>,
    norm_mha_weight: Arc<MetalBuffer>,
    norm_mha_bias: Arc<MetalBuffer>,
    norm_conv_weight: Arc<MetalBuffer>,
    norm_conv_bias: Arc<MetalBuffer>,
    norm_final_weight: Arc<MetalBuffer>,
    norm_final_bias: Arc<MetalBuffer>,
}

impl ConformerEncoderLayer {
    fn from_weights(weights: &FilteredWeights, idx: usize, rt: &CoreMetal) -> Result<Self> {
        let prefix = format!("enc.encoders.{idx}");
        Ok(Self {
            self_attn: RelPosAttention::from_weights(weights, &format!("{prefix}.self_attn"), rt)?,
            feed_forward: PositionwiseFeedForward::from_weights(
                weights,
                &format!("{prefix}.feed_forward"),
                rt,
            )?,
            conv_module: EmoConvolutionModule::from_weights(
                weights,
                &format!("{prefix}.conv_module"),
                rt,
            )?,
            norm_ff_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_ff.weight"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_ff_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_ff.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_mha_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_mha.weight"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_mha_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_mha.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_conv_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_conv.weight"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_conv_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_conv.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_final_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_final.weight"),
                &[EMO_ENC_DIM],
                rt,
            )?,
            norm_final_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.norm_final.bias"),
                &[EMO_ENC_DIM],
                rt,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        pos_emb: BufferSlice<'_>,
        amask: BufferSlice<'_>,
        vmask: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let norm_buf = arena.alloc_f32(rows * EMO_ENC_DIM)?;
        let sub_out = arena.alloc_f32(rows * EMO_ENC_DIM)?;
        let cur = arena.alloc_f32(rows * EMO_ENC_DIM)?;

        rt.ops.layernorm_f32(
            batch,
            x,
            Some(self.norm_mha_weight.as_slice()),
            Some(self.norm_mha_bias.as_slice()),
            norm_buf,
            rows,
            EMO_ENC_DIM,
            EMO_NORM_EPS,
        );
        self.self_attn
            .encode(rt, batch, arena, norm_buf, pos_emb, amask, sub_out, b, t)?;
        rt.ops.binary_f32(
            batch,
            x,
            sub_out,
            cur,
            rows * EMO_ENC_DIM,
            BinaryOp::Add,
            1.0,
        );

        rt.ops.layernorm_f32(
            batch,
            cur,
            Some(self.norm_conv_weight.as_slice()),
            Some(self.norm_conv_bias.as_slice()),
            norm_buf,
            rows,
            EMO_ENC_DIM,
            EMO_NORM_EPS,
        );
        self.conv_module
            .encode(rt, batch, arena, norm_buf, vmask, sub_out, b, t)?;
        rt.ops.binary_f32(
            batch,
            cur,
            sub_out,
            cur,
            rows * EMO_ENC_DIM,
            BinaryOp::Add,
            1.0,
        );

        rt.ops.layernorm_f32(
            batch,
            cur,
            Some(self.norm_ff_weight.as_slice()),
            Some(self.norm_ff_bias.as_slice()),
            norm_buf,
            rows,
            EMO_ENC_DIM,
            EMO_NORM_EPS,
        );
        self.feed_forward
            .encode(rt, batch, arena, norm_buf, sub_out, rows)?;
        rt.ops.binary_f32(
            batch,
            cur,
            sub_out,
            cur,
            rows * EMO_ENC_DIM,
            BinaryOp::Add,
            1.0,
        );

        rt.ops.layernorm_f32(
            batch,
            cur,
            Some(self.norm_final_weight.as_slice()),
            Some(self.norm_final_bias.as_slice()),
            dst,
            rows,
            EMO_ENC_DIM,
            EMO_NORM_EPS,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct PercLayer {
    to_q_weight: Arc<MetalBuffer>,
    to_kv_weight: Arc<MetalBuffer>,
    to_out_weight: Arc<MetalBuffer>,
    ff0_weight: Arc<MetalBuffer>,
    ff0_bias: Arc<MetalBuffer>,
    ff2_weight: Arc<MetalBuffer>,
    ff2_bias: Arc<MetalBuffer>,
}

impl PercLayer {
    fn from_weights(weights: &FilteredWeights, idx: usize, rt: &CoreMetal) -> Result<Self> {
        let prefix = format!("perc.layers.{idx}");
        Ok(Self {
            to_q_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.0.to_q.weight"),
                &[EMO_PERC_INNER, EMO_PERC_DIM],
                rt,
            )?,
            to_kv_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.0.to_kv.weight"),
                &[2 * EMO_PERC_INNER, EMO_PERC_DIM],
                rt,
            )?,
            to_out_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.0.to_out.weight"),
                &[EMO_PERC_DIM, EMO_PERC_INNER],
                rt,
            )?,
            ff0_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.1.0.weight"),
                &[2 * EMO_PERC_FF_INNER, EMO_PERC_DIM],
                rt,
            )?,
            ff0_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.1.0.bias"),
                &[2 * EMO_PERC_FF_INNER],
                rt,
            )?,
            ff2_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.1.2.weight"),
                &[EMO_PERC_DIM, EMO_PERC_FF_INNER],
                rt,
            )?,
            ff2_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.1.2.bias"),
                &[EMO_PERC_DIM],
                rt,
            )?,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::many_single_char_names
    )]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        latents: BufferSlice<'_>,
        context: BufferSlice<'_>,
        amask_perc: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t_sub: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let s = t_sub + 1;
        // Assemble kv_input [B, 1 + t_sub, 1024] per batch item
        let kv_in = arena.alloc_f32(b * s * EMO_PERC_DIM)?;
        for bi in 0..b {
            let lat_src = latents
                .subslice(bi * EMO_PERC_DIM * 4, EMO_PERC_DIM * 4)
                .map_err(metal_err)?;
            let lat_dst = kv_in
                .subslice(bi * s * EMO_PERC_DIM * 4, EMO_PERC_DIM * 4)
                .map_err(metal_err)?;
            rt.ops.copy_f32(batch, lat_src, lat_dst, EMO_PERC_DIM);

            let ctx_src = context
                .subslice(bi * t_sub * EMO_PERC_DIM * 4, t_sub * EMO_PERC_DIM * 4)
                .map_err(metal_err)?;
            let ctx_dst = kv_in
                .subslice((bi * s + 1) * EMO_PERC_DIM * 4, t_sub * EMO_PERC_DIM * 4)
                .map_err(metal_err)?;
            rt.ops
                .copy_f32(batch, ctx_src, ctx_dst, t_sub * EMO_PERC_DIM);
        }

        let q = arena.alloc_f32(b * EMO_PERC_INNER)?;
        let kv = arena.alloc_f32(b * s * 2 * EMO_PERC_INNER)?;
        let k = arena.alloc_f32(b * s * EMO_PERC_INNER)?;
        let v = arena.alloc_f32(b * s * EMO_PERC_INNER)?;
        let attn = arena.alloc_f32(b * EMO_PERC_INNER)?;
        let attn_proj = arena.alloc_f32(b * EMO_PERC_DIM)?;
        let mid = arena.alloc_f32(b * EMO_PERC_DIM)?;
        let ff_h = arena.alloc_f32(b * 2 * EMO_PERC_FF_INNER)?;
        let geglu = arena.alloc_f32(b * EMO_PERC_FF_INNER)?;

        rt.ops.matmul_f32(
            batch,
            latents,
            self.to_q_weight.as_slice(),
            None,
            q,
            b,
            EMO_PERC_DIM,
            EMO_PERC_INNER,
        );
        rt.ops.matmul_f32(
            batch,
            kv_in,
            self.to_kv_weight.as_slice(),
            None,
            kv,
            b * s,
            EMO_PERC_DIM,
            2 * EMO_PERC_INNER,
        );
        rt.ops
            .slice_last_dim_f32(batch, kv, k, b * s, 2 * EMO_PERC_INNER, 0, EMO_PERC_INNER);
        rt.ops.slice_last_dim_f32(
            batch,
            kv,
            v,
            b * s,
            2 * EMO_PERC_INNER,
            EMO_PERC_INNER,
            EMO_PERC_INNER,
        );

        rt.ops.sdpa_full_f32(
            batch,
            q,
            k,
            v,
            Some(amask_perc),
            attn,
            b,
            1,
            s,
            EMO_PERC_HEADS,
            EMO_PERC_HEADS,
            EMO_PERC_HEAD_DIM,
            PERC_ATTN_SCALE,
        );
        rt.ops.matmul_f32(
            batch,
            attn,
            self.to_out_weight.as_slice(),
            None,
            attn_proj,
            b,
            EMO_PERC_INNER,
            EMO_PERC_DIM,
        );
        rt.ops.binary_f32(
            batch,
            latents,
            attn_proj,
            mid,
            b * EMO_PERC_DIM,
            BinaryOp::Add,
            1.0,
        );

        // GEGLU FFN: [a, gate] -> a * gelu(gate)
        rt.ops.matmul_f32(
            batch,
            mid,
            self.ff0_weight.as_slice(),
            Some(self.ff0_bias.as_slice()),
            ff_h,
            b,
            EMO_PERC_DIM,
            2 * EMO_PERC_FF_INNER,
        );
        rt.ops.gated_split_f32(
            batch,
            ff_h,
            geglu,
            b,
            EMO_PERC_FF_INNER,
            GatedSplitMode::GeGlu,
        );
        rt.ops.matmul_f32(
            batch,
            geglu,
            self.ff2_weight.as_slice(),
            Some(self.ff2_bias.as_slice()),
            attn_proj,
            b,
            EMO_PERC_FF_INNER,
            EMO_PERC_DIM,
        );
        rt.ops.binary_f32(
            batch,
            mid,
            attn_proj,
            dst,
            b * EMO_PERC_DIM,
            BinaryOp::Add,
            1.0,
        );
        arena.restore(mark);
        Ok(())
    }
}

/// Stage 0 Emotion Vector Extractor (`raw/emo.safetensors`) on native Apple Metal.
#[derive(Debug, Clone)]
pub struct EmoVec {
    rt: Arc<CoreMetal>,
    embed_conv_weight: Arc<MetalBuffer>,
    embed_conv_bias: Arc<MetalBuffer>,
    embed_out_weight: Arc<MetalBuffer>,
    embed_out_bias: Arc<MetalBuffer>,
    pe: Arc<MetalBuffer>,
    encoders: Vec<ConformerEncoderLayer>,
    after_norm_weight: Arc<MetalBuffer>,
    after_norm_bias: Arc<MetalBuffer>,
    proj_context_weight: Arc<MetalBuffer>,
    proj_context_bias: Arc<MetalBuffer>,
    latents: Arc<MetalBuffer>,
    perc_layers: Vec<PercLayer>,
    /// Pre-scaled `sqrt(1024) * perc.norm.gamma`.
    perc_norm_scaled_gamma: Arc<MetalBuffer>,
    emovec_weight: Arc<MetalBuffer>,
    emovec_bias: Arc<MetalBuffer>,
    emo_weight: Arc<MetalBuffer>,
    emo_bias: Arc<MetalBuffer>,
}

impl EmoVec {
    /// Constructs an [`EmoVec`] model from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required tensor or positional buffer is
    /// missing or has an unexpected shape.
    #[allow(clippy::cast_precision_loss)]
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let mut encoders = Vec::with_capacity(EMO_ENC_BLOCKS);
        for idx in 0..EMO_ENC_BLOCKS {
            encoders.push(ConformerEncoderLayer::from_weights(weights, idx, &rt)?);
        }
        let mut perc_layers = Vec::with_capacity(EMO_PERC_DEPTH);
        for idx in 0..EMO_PERC_DEPTH {
            perc_layers.push(PercLayer::from_weights(weights, idx, &rt)?);
        }

        let gamma_t = weights
            .tensors
            .get("perc.norm.gamma")
            .ok_or_else(|| IndexTtsError::weight_load("perc.norm.gamma", "missing gamma"))?;
        if gamma_t.shape != [EMO_PERC_DIM] {
            return Err(IndexTtsError::weight_load(
                "perc.norm.gamma",
                format!("expected [{EMO_PERC_DIM}], got {:?}", gamma_t.shape),
            ));
        }
        let perc_scale = (EMO_PERC_DIM as f32).sqrt();
        let scaled_gamma: Vec<f32> = gamma_t.as_f32()?.iter().map(|&g| g * perc_scale).collect();
        let perc_norm_scaled_gamma =
            Arc::new(rt.ctx.buffer_from_slice(&scaled_gamma).map_err(metal_err)?);

        Ok(Self {
            embed_conv_weight: weights.tensor_metal_shaped(
                "enc.embed_conv.weight",
                &[EMO_ENC_DIM, 3, 3, 1],
                &rt,
            )?,
            embed_conv_bias: weights.tensor_metal_shaped(
                "enc.embed_conv.bias",
                &[EMO_ENC_DIM],
                &rt,
            )?,
            embed_out_weight: weights.tensor_metal_shaped(
                "enc.embed_out.weight",
                &[EMO_ENC_DIM, EMO_SUBSAMPLE_FLATTENED],
                &rt,
            )?,
            embed_out_bias: weights.tensor_metal_shaped(
                "enc.embed_out.bias",
                &[EMO_ENC_DIM],
                &rt,
            )?,
            pe: weights.buffer_metal("enc.embed.pos_enc.pe", &rt)?,
            encoders,
            after_norm_weight: weights.tensor_metal_shaped(
                "enc.after_norm.weight",
                &[EMO_ENC_DIM],
                &rt,
            )?,
            after_norm_bias: weights.tensor_metal_shaped(
                "enc.after_norm.bias",
                &[EMO_ENC_DIM],
                &rt,
            )?,
            proj_context_weight: weights.tensor_metal_shaped(
                "perc.proj_context.weight",
                &[EMO_PERC_DIM, EMO_ENC_DIM],
                &rt,
            )?,
            proj_context_bias: weights.tensor_metal_shaped(
                "perc.proj_context.bias",
                &[EMO_PERC_DIM],
                &rt,
            )?,
            latents: weights.tensor_metal_shaped("perc.latents", &[1, EMO_PERC_DIM], &rt)?,
            perc_layers,
            perc_norm_scaled_gamma,
            emovec_weight: weights.tensor_metal_shaped(
                "emovec_layer.weight",
                &[EMO_MODEL_DIM, EMO_PERC_DIM],
                &rt,
            )?,
            emovec_bias: weights.tensor_metal_shaped("emovec_layer.bias", &[EMO_MODEL_DIM], &rt)?,
            emo_weight: weights.tensor_metal_shaped(
                "emo_layer.weight",
                &[EMO_MODEL_DIM, EMO_MODEL_DIM],
                &rt,
            )?,
            emo_bias: weights.tensor_metal_shaped("emo_layer.bias", &[EMO_MODEL_DIM], &rt)?,
            rt,
        })
    }

    /// Loads [`EmoVec`] weights directly from `raw/emo.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::EmoVec, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of Conformer encoder blocks (`4`).
    #[must_use]
    pub fn num_encoder_blocks(&self) -> usize {
        self.encoders.len()
    }

    /// Extracts `[B, 1280]` emotion conditioning vectors from `feat` (`[B, T, 1024]`) and
    /// per-utterance frame lengths `ilens` (`[B]`) on native Apple Metal.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `feat` is not `[B, T, 1024]` with `T >= 3` or
    /// `ilens.len() != B`, or [`IndexTtsError::Mlx`] if GPU execution fails.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn forward(&self, feat: &Tensor, ilens: &[usize]) -> Result<Tensor> {
        if feat.ndim() != 3 {
            return Err(IndexTtsError::validation(
                "feat",
                format!("expected 3D tensor [B, T, 1024], got {:?}", feat.shape()),
            ));
        }
        let (b, t, f_dim) = (feat.dim(0), feat.dim(1), feat.dim(2));
        if b == 0 || t < 3 {
            return Err(IndexTtsError::validation(
                "feat",
                format!("batch must be >= 1 and sequence length T >= 3, got B={b}, T={t}"),
            ));
        }
        if f_dim != EMO_ENC_IN_DIM {
            return Err(IndexTtsError::validation(
                "feat",
                format!("expected {EMO_ENC_IN_DIM} channels, got {f_dim}"),
            ));
        }
        if ilens.len() != b {
            return Err(IndexTtsError::validation(
                "ilens",
                format!("expected {b} lengths, got {}", ilens.len()),
            ));
        }

        let t_sub = (t - 1) / 2;
        let f_sub = (EMO_ENC_IN_DIM - 1) / 2; // 511
        let rows_sub = b * t_sub;

        let mut vmask_vec = Vec::with_capacity(rows_sub);
        let mut amask_vec = Vec::with_capacity(rows_sub);
        let mut amask_perc_vec = Vec::with_capacity(b * (t_sub + 1));
        for &len in ilens {
            amask_perc_vec.push(0.0_f32);
            for s in 0..t_sub {
                if 2 + 2 * s < len {
                    vmask_vec.push(1.0_f32);
                    amask_vec.push(0.0_f32);
                    amask_perc_vec.push(0.0_f32);
                } else {
                    vmask_vec.push(0.0_f32);
                    amask_vec.push(MASK_NEG);
                    amask_perc_vec.push(MASK_NEG);
                }
            }
        }
        let vmask_buf = self
            .rt
            .ctx
            .buffer_from_slice(&vmask_vec)
            .map_err(metal_err)?;
        let amask_buf = self
            .rt
            .ctx
            .buffer_from_slice(&amask_vec)
            .map_err(metal_err)?;
        let amask_perc_buf = self
            .rt
            .ctx
            .buffer_from_slice(&amask_perc_vec)
            .map_err(metal_err)?;

        // Phase 1: Conv2dSubsampling2 + embed_out (separate scratch arena so the large 261632-wide
        // conv buffer is freed immediately after projection!)
        let x_sub_buf = self
            .rt
            .ctx
            .alloc_buffer(rows_sub * EMO_ENC_DIM * 4)
            .map_err(metal_err)?;
        {
            let conv_elems = rows_sub * f_sub * EMO_ENC_DIM;
            let sub_arena = ScratchArena::new(&self.rt.ctx, conv_elems * 2 * 4 + 64 * 1024)
                .map_err(metal_err)?;
            let conv_out = sub_arena.alloc_f32(conv_elems)?;
            let flat_sub = sub_arena.alloc_f32(conv_elems)?;

            let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
            self.rt.audio.conv2d_f32(
                &batch,
                feat.as_slice(),
                self.embed_conv_weight.as_slice(),
                Some(self.embed_conv_bias.as_slice()),
                conv_out,
                b,
                t,
                EMO_ENC_IN_DIM,
                t_sub,
                f_sub,
                1,
                EMO_ENC_DIM,
                3,
                3,
                2,
                2,
                0,
                0,
            );
            self.rt
                .ops
                .unary_act_f32(&batch, conv_out, conv_out, conv_elems, UnaryAct::Relu);

            // Transpose each [f_sub, EMO_ENC_DIM] frame -> [EMO_ENC_DIM, f_sub]
            let frame_bytes = f_sub * EMO_ENC_DIM * 4;
            for r in 0..rows_sub {
                let src_f = conv_out
                    .subslice(r * frame_bytes, frame_bytes)
                    .map_err(metal_err)?;
                let dst_f = flat_sub
                    .subslice(r * frame_bytes, frame_bytes)
                    .map_err(metal_err)?;
                self.rt
                    .ops
                    .transpose_2d_f32(&batch, src_f, dst_f, f_sub, EMO_ENC_DIM);
            }

            let xscale = (EMO_ENC_DIM as f32).sqrt();
            self.rt.ops.matmul_f32(
                &batch,
                flat_sub,
                self.embed_out_weight.as_slice(),
                Some(self.embed_out_bias.as_slice()),
                x_sub_buf.as_slice(),
                rows_sub,
                EMO_SUBSAMPLE_FLATTENED,
                EMO_ENC_DIM,
            );
            self.rt.ops.affine_scalar_f32(
                &batch,
                x_sub_buf.as_slice(),
                x_sub_buf.as_slice(),
                rows_sub * EMO_ENC_DIM,
                xscale,
                0.0,
            );
            batch.commit_and_wait().map_err(metal_err)?;
        }

        // Phase 2: 4 Conformer layers + after_norm + PerceiverResampler + emovec/emo layers
        let arena_floats = rows_sub * (EMO_ENC_DIM * 14 + EMO_ENC_FF_UNITS + EMO_PERC_DIM * 3)
            + b * (EMO_PERC_DIM * 6 + EMO_PERC_FF_INNER * 4 + EMO_MODEL_DIM * 2);
        let arena =
            ScratchArena::new(&self.rt.ctx, arena_floats * 4 + 128 * 1024).map_err(metal_err)?;

        let h_a = arena.alloc_f32(rows_sub * EMO_ENC_DIM)?;
        let h_b = arena.alloc_f32(rows_sub * EMO_ENC_DIM)?;
        let ctx = arena.alloc_f32(rows_sub * EMO_PERC_DIM)?;
        let lat_a = arena.alloc_f32(b * EMO_PERC_DIM)?;
        let lat_b = arena.alloc_f32(b * EMO_PERC_DIM)?;
        let h_emo = arena.alloc_f32(b * EMO_MODEL_DIM)?;
        let out_buf = self
            .rt
            .ctx
            .alloc_buffer(b * EMO_MODEL_DIM * 4)
            .map_err(metal_err)?;

        let pos_emb = self
            .pe
            .as_slice()
            .subslice(0, t_sub * EMO_ENC_DIM * 4)
            .map_err(metal_err)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.rt
            .ops
            .copy_f32(&batch, x_sub_buf.as_slice(), h_a, rows_sub * EMO_ENC_DIM);

        let mut cur_is_a = true;
        for layer in &self.encoders {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            layer.encode(
                &self.rt,
                &batch,
                &arena,
                src,
                pos_emb,
                amask_buf.as_slice(),
                vmask_buf.as_slice(),
                dst,
                b,
                t_sub,
            )?;
            cur_is_a = !cur_is_a;
        }
        let (enc_src, enc_dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
        self.rt.ops.layernorm_f32(
            &batch,
            enc_src,
            Some(self.after_norm_weight.as_slice()),
            Some(self.after_norm_bias.as_slice()),
            enc_dst,
            rows_sub,
            EMO_ENC_DIM,
            EMO_NORM_EPS,
        );

        // PerceiverResampler
        self.rt.ops.matmul_f32(
            &batch,
            enc_dst,
            self.proj_context_weight.as_slice(),
            Some(self.proj_context_bias.as_slice()),
            ctx,
            rows_sub,
            EMO_ENC_DIM,
            EMO_PERC_DIM,
        );
        for bi in 0..b {
            let dst_lat = lat_a
                .subslice(bi * EMO_PERC_DIM * 4, EMO_PERC_DIM * 4)
                .map_err(metal_err)?;
            self.rt
                .ops
                .copy_f32(&batch, self.latents.as_slice(), dst_lat, EMO_PERC_DIM);
        }
        let mut lat_is_a = true;
        for layer in &self.perc_layers {
            let (src, dst) = if lat_is_a {
                (lat_a, lat_b)
            } else {
                (lat_b, lat_a)
            };
            layer.encode(
                &self.rt,
                &batch,
                &arena,
                src,
                ctx,
                amask_perc_buf.as_slice(),
                dst,
                b,
                t_sub,
            )?;
            lat_is_a = !lat_is_a;
        }
        let (lat_src, lat_dst) = if lat_is_a {
            (lat_a, lat_b)
        } else {
            (lat_b, lat_a)
        };

        // PercRMSNorm: l2_norm(latents) * (sqrt(1024) * gamma)
        self.rt
            .ops
            .l2_norm_f32(&batch, lat_src, lat_dst, b, EMO_PERC_DIM, 1e-12);
        self.rt.ops.broadcast_col_f32(
            &batch,
            lat_dst,
            self.perc_norm_scaled_gamma.as_slice(),
            lat_dst,
            b,
            EMO_PERC_DIM,
            true,
        );

        self.rt.ops.matmul_f32(
            &batch,
            lat_dst,
            self.emovec_weight.as_slice(),
            Some(self.emovec_bias.as_slice()),
            h_emo,
            b,
            EMO_PERC_DIM,
            EMO_MODEL_DIM,
        );
        self.rt.ops.matmul_f32(
            &batch,
            h_emo,
            self.emo_weight.as_slice(),
            Some(self.emo_bias.as_slice()),
            out_buf.as_slice(),
            b,
            EMO_MODEL_DIM,
            EMO_MODEL_DIM,
        );

        batch.commit_and_wait().map_err(metal_err)?;
        Ok(Tensor::from_f32_buffer(out_buf, vec![b, EMO_MODEL_DIM]))
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::DEFAULT_MODEL_REPO, dsp::cosine_similarity_and_max_diff, models::resolve_model_dir,
    };

    #[test]
    fn test_should_match_python_reference_cp07_emo_vec() {
        let Ok(model_dir) = resolve_model_dir(None, DEFAULT_MODEL_REPO) else {
            return;
        };
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("golden_ref.safetensors");
        #[allow(clippy::disallowed_methods)]
        let Ok(bytes) = fs::read(&fixture_path) else {
            return;
        };
        let Ok(st) = SafeTensors::deserialize(&bytes) else {
            return;
        };

        let emo_res = EmoVec::load_from_path(model_dir.join("raw/emo.safetensors"));
        assert!(emo_res.is_ok(), "failed to load EmoVec: {emo_res:?}");
        let Ok(emo) = emo_res else {
            return;
        };
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };

        let (spk_shape, spk_data) = extract_f32(&st, "spk_cond_emb");
        let (expected_shape, expected_emo) = extract_f32(&st, "emovec");
        let t_len = spk_shape.get(1).copied().unwrap_or(0);

        let Ok(feat_arr) = Tensor::from_f32_slice(&rt, &spk_data, &spk_shape) else {
            return;
        };
        let out_res = emo.forward(&feat_arr, &[t_len]);
        assert!(out_res.is_ok(), "EmoVec forward failed: {out_res:?}");
        let Ok(out) = out_res else {
            return;
        };

        assert_eq!(out.shape(), expected_shape.as_slice());

        let rust_vals = out.to_f32_vec().unwrap_or_default();
        assert_eq!(rust_vals.len(), expected_emo.len());
        let (cos, max_diff) = cosine_similarity_and_max_diff(&rust_vals, &expected_emo);
        // `golden_ref.safetensors` was generated with MLX TF32 truncation on Apple M5; exact
        // IEEE-754 FP32 agrees to cos >= 0.999999 with ~2.3e-3 max_diff.
        assert!(
            cos >= 0.999_9,
            "CP-07 emovec cosine similarity {cos} < 0.9999"
        );
        assert!(
            max_diff < 5e-3,
            "CP-07 emovec max_abs_diff {max_diff} >= 5e-3"
        );
    }

    fn extract_f32(st: &SafeTensors<'_>, name: &str) -> (Vec<usize>, Vec<f32>) {
        let Ok(view) = st.tensor(name) else {
            return (Vec::new(), Vec::new());
        };
        let mut out = Vec::with_capacity(view.data().len() / 4);
        for &b in view.data().as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(b));
        }
        (view.shape().to_vec(), out)
    }
}

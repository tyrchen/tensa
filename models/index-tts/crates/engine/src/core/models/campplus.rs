//! Stage 0 `CAMPPlus` Speaker Encoder (`raw/campplus.safetensors`) on native Apple Metal.
//!
//! Takes 16 kHz Kaldi filterbank features `[B, T, 80]` (`campplus_fbank`) and produces `[B, 192]`
//! speaker style embeddings (`style`) via a 2D `ResBlock` front-end (`FCM`) and a densely connected
//! time-delay neural network (`XVector` with 3 `CAMDenseTDNNBlock` stages `[12, 24, 16]`,
//! fused 100-frame segment + global pooling, unbiased `StatsPool(ddof=1)`, and final `DenseLayer`).
//! All `BatchNorm` layers are pre-folded at load time into `(scale, shift)` affine buffers.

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
        ops::{BinaryOp, UnaryAct},
    },
};

/// Input filterbank dimension (`80`).
pub const CAMP_FEAT_DIM: usize = 80;
/// Output speaker embedding dimension (`192`).
pub const CAMP_EMB_DIM: usize = 192;
/// `FCM` 2D residual channel count (`32`).
pub const CAMP_M_CHANNELS: usize = 32;
/// `FCM` flattened output channel count (`32 * (80 / 8) = 320`).
pub const CAMP_FCM_OUT_CHANNELS: usize = CAMP_M_CHANNELS * (CAMP_FEAT_DIM / 8);
/// Dense TDNN growth rate (`32`).
pub const CAMP_GROWTH_RATE: usize = 32;
/// Bottleneck multiplier (`4`, so `bn_channels = 128`).
pub const CAMP_BN_SIZE: usize = 4;
/// Initial `XVector` TDNN channel count (`128`).
pub const CAMP_INIT_CHANNELS: usize = 128;
/// Layer counts in the 3 `CAMDenseTDNNBlock` stages (`[12, 24, 16]`).
pub const CAMP_BLOCK_LAYERS: [usize; 3] = [12, 24, 16];
/// Kernel sizes in the 3 `CAMDenseTDNNBlock` stages (`[3, 3, 3]`).
pub const CAMP_BLOCK_KERNELS: [usize; 3] = [3, 3, 3];
/// Dilations in the 3 `CAMDenseTDNNBlock` stages (`[1, 2, 2]`).
pub const CAMP_BLOCK_DILATIONS: [usize; 3] = [1, 2, 2];
/// `BatchNorm` epsilon (`1e-5`).
pub const CAMP_BN_EPS: f32 = 1e-5;
/// Segment pooling window length in frames (`100`).
pub const CAMP_SEG_LEN: usize = 100;

/// Pre-folded eval-mode `BatchNorm`: `y = x * scale + shift` (+ optional `ReLU`).
#[derive(Debug, Clone)]
struct EvalBatchNorm {
    scale: Arc<MetalBuffer>,
    shift: Arc<MetalBuffer>,
    channels: usize,
    apply_relu: bool,
}

impl EvalBatchNorm {
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        channels: usize,
        has_affine: bool,
        apply_relu: bool,
        rt: &CoreMetal,
    ) -> Result<Self> {
        let get_f32 = |suffix: &str| -> Result<&[f32]> {
            let key = format!("{prefix}.{suffix}");
            let t = weights
                .tensors
                .get(&key)
                .ok_or_else(|| IndexTtsError::weight_load(&key, "missing BatchNorm tensor"))?;
            if t.shape != [channels] {
                return Err(IndexTtsError::weight_load(
                    &key,
                    format!("expected [{channels}], got {:?}", t.shape),
                ));
            }
            t.as_f32()
        };

        let mean = get_f32("running_mean")?;
        let var = get_f32("running_var")?;
        let (w_opt, b_opt) = if has_affine {
            (Some(get_f32("weight")?), Some(get_f32("bias")?))
        } else {
            (None, None)
        };

        let mut scale = Vec::with_capacity(channels);
        let mut shift = Vec::with_capacity(channels);
        for c in 0..channels {
            let m = f64::from(mean.get(c).copied().unwrap_or(0.0));
            let v = f64::from(var.get(c).copied().unwrap_or(1.0));
            let inv_std = 1.0 / (v + f64::from(CAMP_BN_EPS)).sqrt();
            let w = w_opt.map_or(1.0, |s| f64::from(s.get(c).copied().unwrap_or(1.0)));
            let b = b_opt.map_or(0.0, |s| f64::from(s.get(c).copied().unwrap_or(0.0)));
            let sc = w * inv_std;
            let sh = b - m * sc;
            #[allow(clippy::cast_possible_truncation)]
            {
                scale.push(sc as f32);
                shift.push(sh as f32);
            }
        }

        Ok(Self {
            scale: Arc::new(rt.ctx.buffer_from_slice(&scale).map_err(metal_err)?),
            shift: Arc::new(rt.ctx.buffer_from_slice(&shift).map_err(metal_err)?),
            channels,
            apply_relu,
        })
    }

    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
    ) {
        rt.ops.eval_batchnorm_f32(
            batch,
            x,
            self.scale.as_slice(),
            self.shift.as_slice(),
            y,
            rows,
            self.channels,
            self.apply_relu,
        );
    }
}

#[derive(Debug, Clone)]
struct BasicResBlock {
    conv1_weight: Arc<MetalBuffer>,
    bn1: EvalBatchNorm,
    conv2_weight: Arc<MetalBuffer>,
    bn2: EvalBatchNorm,
    shortcut: Option<(Arc<MetalBuffer>, EvalBatchNorm)>,
    stride: usize,
}

impl BasicResBlock {
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        channels: usize,
        stride: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        let conv1_weight = weights.tensor_metal_shaped(
            &format!("{prefix}.conv1.weight"),
            &[channels, 3, 3, channels],
            rt,
        )?;
        let bn1 = EvalBatchNorm::from_weights(
            weights,
            &format!("{prefix}.bn1"),
            channels,
            true,
            true,
            rt,
        )?;
        let conv2_weight = weights.tensor_metal_shaped(
            &format!("{prefix}.conv2.weight"),
            &[channels, 3, 3, channels],
            rt,
        )?;
        let bn2 = EvalBatchNorm::from_weights(
            weights,
            &format!("{prefix}.bn2"),
            channels,
            true,
            false,
            rt,
        )?;

        let shortcut = if stride == 1 {
            None
        } else {
            let sc_conv = weights.tensor_metal_shaped(
                &format!("{prefix}.shortcut.0.weight"),
                &[channels, 1, 1, channels],
                rt,
            )?;
            let sc_bn = EvalBatchNorm::from_weights(
                weights,
                &format!("{prefix}.shortcut.1"),
                channels,
                true,
                false,
                rt,
            )?;
            Some((sc_conv, sc_bn))
        };

        Ok(Self {
            conv1_weight,
            bn1,
            conv2_weight,
            bn2,
            shortcut,
            stride,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<usize> {
        let h_out = (h_in + 2 - 3) / self.stride + 1;
        let mark = arena.mark();
        let out_rows = b * h_out * w_in;
        let tmp = arena.alloc_f32(out_rows * CAMP_M_CHANNELS)?;
        let main_out = arena.alloc_f32(out_rows * CAMP_M_CHANNELS)?;

        rt.audio.conv2d_f32(
            batch,
            x,
            self.conv1_weight.as_slice(),
            None,
            tmp,
            b,
            h_in,
            w_in,
            h_out,
            w_in,
            CAMP_M_CHANNELS,
            CAMP_M_CHANNELS,
            3,
            3,
            self.stride,
            1,
            1,
            1,
        );
        self.bn1.encode(rt, batch, tmp, tmp, out_rows);

        rt.audio.conv2d_f32(
            batch,
            tmp,
            self.conv2_weight.as_slice(),
            None,
            main_out,
            b,
            h_out,
            w_in,
            h_out,
            w_in,
            CAMP_M_CHANNELS,
            CAMP_M_CHANNELS,
            3,
            3,
            1,
            1,
            1,
            1,
        );
        self.bn2.encode(rt, batch, main_out, main_out, out_rows);

        if let Some((sc_conv, sc_bn)) = &self.shortcut {
            rt.audio.conv2d_f32(
                batch,
                x,
                sc_conv.as_slice(),
                None,
                tmp,
                b,
                h_in,
                w_in,
                h_out,
                w_in,
                CAMP_M_CHANNELS,
                CAMP_M_CHANNELS,
                1,
                1,
                self.stride,
                1,
                0,
                0,
            );
            sc_bn.encode(rt, batch, tmp, tmp, out_rows);
            rt.ops.binary_f32(
                batch,
                main_out,
                tmp,
                dst,
                out_rows * CAMP_M_CHANNELS,
                BinaryOp::Add,
                1.0,
            );
        } else {
            rt.ops.binary_f32(
                batch,
                main_out,
                x,
                dst,
                out_rows * CAMP_M_CHANNELS,
                BinaryOp::Add,
                1.0,
            );
        }
        rt.ops
            .unary_act_f32(batch, dst, dst, out_rows * CAMP_M_CHANNELS, UnaryAct::Relu);
        arena.restore(mark);
        Ok(h_out)
    }
}

#[derive(Debug, Clone)]
struct FcmFrontEnd {
    conv1_weight: Arc<MetalBuffer>,
    bn1: EvalBatchNorm,
    layer1: [BasicResBlock; 2],
    layer2: [BasicResBlock; 2],
    conv2_weight: Arc<MetalBuffer>,
    bn2: EvalBatchNorm,
}

impl FcmFrontEnd {
    fn from_weights(weights: &FilteredWeights, rt: &CoreMetal) -> Result<Self> {
        Ok(Self {
            conv1_weight: weights.tensor_metal_shaped(
                "head.conv1.weight",
                &[CAMP_M_CHANNELS, 3, 3, 1],
                rt,
            )?,
            bn1: EvalBatchNorm::from_weights(weights, "head.bn1", CAMP_M_CHANNELS, true, true, rt)?,
            layer1: [
                BasicResBlock::from_weights(weights, "head.layer1.0", CAMP_M_CHANNELS, 2, rt)?,
                BasicResBlock::from_weights(weights, "head.layer1.1", CAMP_M_CHANNELS, 1, rt)?,
            ],
            layer2: [
                BasicResBlock::from_weights(weights, "head.layer2.0", CAMP_M_CHANNELS, 2, rt)?,
                BasicResBlock::from_weights(weights, "head.layer2.1", CAMP_M_CHANNELS, 1, rt)?,
            ],
            conv2_weight: weights.tensor_metal_shaped(
                "head.conv2.weight",
                &[CAMP_M_CHANNELS, 3, 3, CAMP_M_CHANNELS],
                rt,
            )?,
            bn2: EvalBatchNorm::from_weights(weights, "head.bn2", CAMP_M_CHANNELS, true, true, rt)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        fbank: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let x_ft = arena.alloc_f32(b * CAMP_FEAT_DIM * t)?;
        for bi in 0..b {
            let src_sub = fbank
                .subslice(bi * t * CAMP_FEAT_DIM * 4, t * CAMP_FEAT_DIM * 4)
                .map_err(metal_err)?;
            let dst_sub = x_ft
                .subslice(bi * CAMP_FEAT_DIM * t * 4, CAMP_FEAT_DIM * t * 4)
                .map_err(metal_err)?;
            rt.ops
                .transpose_2d_f32(batch, src_sub, dst_sub, t, CAMP_FEAT_DIM);
        }

        let buf_a = arena.alloc_f32(b * CAMP_FEAT_DIM * t * CAMP_M_CHANNELS)?;
        let buf_b = arena.alloc_f32(b * CAMP_FEAT_DIM * t * CAMP_M_CHANNELS)?;

        rt.audio.conv2d_f32(
            batch,
            x_ft,
            self.conv1_weight.as_slice(),
            None,
            buf_a,
            b,
            CAMP_FEAT_DIM,
            t,
            CAMP_FEAT_DIM,
            t,
            1,
            CAMP_M_CHANNELS,
            3,
            3,
            1,
            1,
            1,
            1,
        );
        self.bn1
            .encode(rt, batch, buf_a, buf_a, b * CAMP_FEAT_DIM * t);

        let mut h = CAMP_FEAT_DIM;
        let mut cur_is_a = true;
        for blk in self.layer1.iter().chain(self.layer2.iter()) {
            let (src, out) = if cur_is_a {
                (buf_a, buf_b)
            } else {
                (buf_b, buf_a)
            };
            h = blk.encode(rt, batch, arena, src, out, b, h, t)?;
            cur_is_a = !cur_is_a;
        }
        let (src, out) = if cur_is_a {
            (buf_a, buf_b)
        } else {
            (buf_b, buf_a)
        };
        let h_final = (h + 2 - 3) / 2 + 1;
        rt.audio.conv2d_f32(
            batch,
            src,
            self.conv2_weight.as_slice(),
            None,
            out,
            b,
            h,
            t,
            h_final,
            t,
            CAMP_M_CHANNELS,
            CAMP_M_CHANNELS,
            3,
            3,
            2,
            1,
            1,
            1,
        );
        self.bn2.encode(rt, batch, out, out, b * h_final * t);

        rt.audio
            .fcm_flatten_f32(batch, out, dst, b, h_final, t, CAMP_M_CHANNELS);
        arena.restore(mark);
        Ok(())
    }
}

/// Computes `CAMLayer.seg_pooling`: 100-frame average pooling broadcast back to `[B, T, C]`.
///
/// # Errors
///
/// Returns [`IndexTtsError`] if input is not 3D or GPU execution fails.
#[allow(clippy::cast_precision_loss)]
pub fn seg_pool_100(x: &Tensor) -> Result<Tensor> {
    if x.ndim() != 3 {
        return Err(IndexTtsError::validation(
            "x",
            format!("expected 3D [B, T, C], got {:?}", x.shape()),
        ));
    }
    let (b, t, c) = (x.dim(0), x.dim(1), x.dim(2));
    let vals = x.to_f32_vec()?;
    let mut out = vec![0.0_f32; vals.len()];
    for bi in 0..b {
        for seg_start in (0..t).step_by(CAMP_SEG_LEN) {
            let seg_end = (seg_start + CAMP_SEG_LEN).min(t);
            let len_f = (seg_end - seg_start) as f32;
            for ci in 0..c {
                let mut sum = 0.0_f32;
                for ti in seg_start..seg_end {
                    sum += vals.get((bi * t + ti) * c + ci).copied().unwrap_or(0.0);
                }
                let mean = sum / len_f;
                for ti in seg_start..seg_end {
                    if let Some(slot) = out.get_mut((bi * t + ti) * c + ci) {
                        *slot = mean;
                    }
                }
            }
        }
    }
    let rt = CoreMetal::shared()?;
    Tensor::from_f32_slice(&rt, &out, &[b, t, c])
}

#[derive(Debug, Clone)]
struct CamLayer {
    linear_local_weight: Arc<MetalBuffer>,
    linear1_weight: Arc<MetalBuffer>,
    linear1_bias: Arc<MetalBuffer>,
    linear2_weight: Arc<MetalBuffer>,
    linear2_bias: Arc<MetalBuffer>,
    bn_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    padding: i32,
    dilation: usize,
}

impl CamLayer {
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        bn_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        let reduced = bn_channels / 2;
        let padding = (((kernel_size - 1) / 2) * dilation) as i32;
        Ok(Self {
            linear_local_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear_local.weight"),
                &[out_channels, kernel_size, bn_channels],
                rt,
            )?,
            linear1_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear1.weight"),
                &[reduced, 1, bn_channels],
                rt,
            )?,
            linear1_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear1.bias"),
                &[reduced],
                rt,
            )?,
            linear2_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear2.weight"),
                &[out_channels, 1, reduced],
                rt,
            )?,
            linear2_bias: weights.tensor_metal_shaped(
                &format!("{prefix}.linear2.bias"),
                &[out_channels],
                rt,
            )?,
            bn_channels,
            out_channels,
            kernel_size,
            padding,
            dilation,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        rt: &CoreMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let reduced = self.bn_channels / 2;
        let y_local = arena.alloc_f32(rows * self.out_channels)?;
        let ctx = arena.alloc_f32(rows * self.bn_channels)?;
        let ctx_mid = arena.alloc_f32(rows * reduced)?;
        let gate_mask = arena.alloc_f32(rows * self.out_channels)?;

        rt.audio.conv1d_f32(
            batch,
            x,
            self.linear_local_weight.as_slice(),
            None,
            y_local,
            b,
            t,
            t,
            self.bn_channels,
            self.out_channels,
            self.kernel_size,
            1,
            self.dilation,
            self.padding,
            1,
        );
        rt.audio
            .campplus_context_pool_f32(batch, x, ctx, b, t, self.bn_channels, CAMP_SEG_LEN);
        rt.ops.matmul_f32(
            batch,
            ctx,
            self.linear1_weight.as_slice(),
            Some(self.linear1_bias.as_slice()),
            ctx_mid,
            rows,
            self.bn_channels,
            reduced,
        );
        rt.ops
            .unary_act_f32(batch, ctx_mid, ctx_mid, rows * reduced, UnaryAct::Relu);
        rt.ops.matmul_f32(
            batch,
            ctx_mid,
            self.linear2_weight.as_slice(),
            Some(self.linear2_bias.as_slice()),
            gate_mask,
            rows,
            reduced,
            self.out_channels,
        );
        rt.ops.unary_act_f32(
            batch,
            gate_mask,
            gate_mask,
            rows * self.out_channels,
            UnaryAct::Sigmoid,
        );
        rt.ops.binary_f32(
            batch,
            y_local,
            gate_mask,
            dst,
            rows * self.out_channels,
            BinaryOp::Mul,
            1.0,
        );
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct CamDenseTdnnLayer {
    in_channels: usize,
    bn_channels: usize,
    out_channels: usize,
    nonlinear1: EvalBatchNorm,
    linear1_weight: Arc<MetalBuffer>,
    nonlinear2: EvalBatchNorm,
    cam_layer: CamLayer,
}

impl CamDenseTdnnLayer {
    #[allow(clippy::too_many_arguments)]
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        bn_channels: usize,
        kernel_size: usize,
        dilation: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        Ok(Self {
            in_channels,
            bn_channels,
            out_channels,
            nonlinear1: EvalBatchNorm::from_weights(
                weights,
                &format!("{prefix}.nonlinear1.batchnorm"),
                in_channels,
                true,
                true,
                rt,
            )?,
            linear1_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear1.weight"),
                &[bn_channels, 1, in_channels],
                rt,
            )?,
            nonlinear2: EvalBatchNorm::from_weights(
                weights,
                &format!("{prefix}.nonlinear2.batchnorm"),
                bn_channels,
                true,
                true,
                rt,
            )?,
            cam_layer: CamLayer::from_weights(
                weights,
                &format!("{prefix}.cam_layer"),
                bn_channels,
                out_channels,
                kernel_size,
                dilation,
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
        dst: BufferSlice<'_>,
        b: usize,
        t: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let rows = b * t;
        let h1 = arena.alloc_f32(rows * self.in_channels)?;
        let h2 = arena.alloc_f32(rows * self.bn_channels)?;

        self.nonlinear1.encode(rt, batch, x, h1, rows);
        rt.ops.matmul_f32(
            batch,
            h1,
            self.linear1_weight.as_slice(),
            None,
            h2,
            rows,
            self.in_channels,
            self.bn_channels,
        );
        self.nonlinear2.encode(rt, batch, h2, h2, rows);
        self.cam_layer.encode(rt, batch, arena, h2, dst, b, t)?;
        arena.restore(mark);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct CamDenseTdnnBlock {
    layers: Vec<CamDenseTdnnLayer>,
    in_channels: usize,
    out_channels: usize,
}

impl CamDenseTdnnBlock {
    #[allow(clippy::too_many_arguments)]
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        num_layers: usize,
        in_channels: usize,
        growth_rate: usize,
        bn_channels: usize,
        kernel_size: usize,
        dilation: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let ch_in = in_channels + i * growth_rate;
            layers.push(CamDenseTdnnLayer::from_weights(
                weights,
                &format!("{prefix}.tdnnd{}", i + 1),
                ch_in,
                growth_rate,
                bn_channels,
                kernel_size,
                dilation,
                rt,
            )?);
        }
        Ok(Self {
            layers,
            in_channels,
            out_channels: in_channels + num_layers * growth_rate,
        })
    }
}

#[derive(Debug, Clone)]
struct TransitLayer {
    in_channels: usize,
    out_channels: usize,
    nonlinear: EvalBatchNorm,
    linear_weight: Arc<MetalBuffer>,
}

impl TransitLayer {
    fn from_weights(
        weights: &FilteredWeights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        rt: &CoreMetal,
    ) -> Result<Self> {
        Ok(Self {
            in_channels,
            out_channels,
            nonlinear: EvalBatchNorm::from_weights(
                weights,
                &format!("{prefix}.nonlinear.batchnorm"),
                in_channels,
                true,
                true,
                rt,
            )?,
            linear_weight: weights.tensor_metal_shaped(
                &format!("{prefix}.linear.weight"),
                &[out_channels, 1, in_channels],
                rt,
            )?,
        })
    }
}

/// Stage 0 `CAMPPlus` Speaker Encoder (`raw/campplus.safetensors`) on native Apple Metal.
#[derive(Debug, Clone)]
pub struct CampPlus {
    rt: Arc<CoreMetal>,
    head: FcmFrontEnd,
    tdnn_linear_weight: Arc<MetalBuffer>,
    tdnn_nonlinear: EvalBatchNorm,
    blocks: Vec<(CamDenseTdnnBlock, TransitLayer)>,
    out_nonlinear: EvalBatchNorm,
    final_channels: usize,
    dense_linear_weight: Arc<MetalBuffer>,
    dense_nonlinear: EvalBatchNorm,
}

impl CampPlus {
    /// Constructs a [`CampPlus`] speaker encoder from pre-filtered weights.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::WeightLoad`] if any required tensor is missing or has an
    /// unexpected shape.
    pub fn from_weights(weights: &FilteredWeights) -> Result<Self> {
        let rt = CoreMetal::shared()?;
        let head = FcmFrontEnd::from_weights(weights, &rt)?;
        let tdnn_linear_weight = weights.tensor_metal_shaped(
            "xvector.tdnn.linear.weight",
            &[CAMP_INIT_CHANNELS, 5, CAMP_FCM_OUT_CHANNELS],
            &rt,
        )?;
        let tdnn_nonlinear = EvalBatchNorm::from_weights(
            weights,
            "xvector.tdnn.nonlinear.batchnorm",
            CAMP_INIT_CHANNELS,
            true,
            true,
            &rt,
        )?;

        let mut channels = CAMP_INIT_CHANNELS;
        let bn_channels = CAMP_BN_SIZE * CAMP_GROWTH_RATE;
        let mut blocks = Vec::with_capacity(CAMP_BLOCK_LAYERS.len());
        for (idx, ((&num_layers, &kernel_size), &dilation)) in CAMP_BLOCK_LAYERS
            .iter()
            .zip(CAMP_BLOCK_KERNELS.iter())
            .zip(CAMP_BLOCK_DILATIONS.iter())
            .enumerate()
        {
            let block_idx = idx + 1;
            let block = CamDenseTdnnBlock::from_weights(
                weights,
                &format!("xvector.block{block_idx}"),
                num_layers,
                channels,
                CAMP_GROWTH_RATE,
                bn_channels,
                kernel_size,
                dilation,
                &rt,
            )?;
            channels = block.out_channels;
            let out_ch = channels / 2;
            let transit = TransitLayer::from_weights(
                weights,
                &format!("xvector.transit{block_idx}"),
                channels,
                out_ch,
                &rt,
            )?;
            channels = out_ch;
            blocks.push((block, transit));
        }

        let out_nonlinear = EvalBatchNorm::from_weights(
            weights,
            "xvector.out_nonlinear.batchnorm",
            channels,
            true,
            true,
            &rt,
        )?;
        let stats_channels = channels * 2;
        let dense_linear_weight = weights.tensor_metal_shaped(
            "xvector.dense.linear.weight",
            &[CAMP_EMB_DIM, 1, stats_channels],
            &rt,
        )?;
        let dense_nonlinear = EvalBatchNorm::from_weights(
            weights,
            "xvector.dense.nonlinear.batchnorm",
            CAMP_EMB_DIM,
            false,
            false,
            &rt,
        )?;

        Ok(Self {
            rt,
            head,
            tdnn_linear_weight,
            tdnn_nonlinear,
            blocks,
            out_nonlinear,
            final_channels: channels,
            dense_linear_weight,
            dense_nonlinear,
        })
    }

    /// Loads [`CampPlus`] weights directly from `raw/campplus.safetensors` on disk.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the file cannot be read or tensors fail validation.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let weights = SafeTensorsLoader::load_from_path(ModelWeightKind::CampPlus, path)?;
        Self::from_weights(&weights)
    }

    /// Returns the number of dense TDNN blocks (`3`).
    #[must_use]
    pub fn num_dense_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Encodes `[B, T, 80]` Kaldi filterbank features into `[B, 192]` speaker style vectors in a
    /// single native Metal `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Validation`] if `fbank` is not `[B, T, 80]` with `T >= 4`, or
    /// [`IndexTtsError::Mlx`] if GPU execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn forward(&self, fbank: &Tensor) -> Result<Tensor> {
        if fbank.ndim() != 3 {
            return Err(IndexTtsError::validation(
                "fbank",
                format!("expected 3D tensor [B, T, 80], got {:?}", fbank.shape()),
            ));
        }
        let (b, t, f_dim) = (fbank.dim(0), fbank.dim(1), fbank.dim(2));
        if b == 0 || t < 4 {
            return Err(IndexTtsError::validation(
                "fbank",
                format!("batch must be >= 1 and T >= 4, got B={b}, T={t}"),
            ));
        }
        if f_dim != CAMP_FEAT_DIM {
            return Err(IndexTtsError::validation(
                "fbank",
                format!("expected {CAMP_FEAT_DIM} mel bins, got {f_dim}"),
            ));
        }

        let t_tdnn = (t + 4 - 5) / 2 + 1;
        let rows_tdnn = b * t_tdnn;
        // Max channel count inside block2 is 256 + 24*32 = 1024; FCM peak is 4 * B * 80 * T * 32.
        let fcm_peak = b * CAMP_FEAT_DIM * t * CAMP_M_CHANNELS * 4;
        let tdnn_peak = rows_tdnn * 1_024 * 6;
        let arena_bytes = (fcm_peak.max(tdnn_peak) * 4).saturating_add(128 * 1024);
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes).map_err(metal_err)?;

        let fcm_out = arena.alloc_f32(b * t * CAMP_FCM_OUT_CHANNELS)?;
        let cur_a = arena.alloc_f32(rows_tdnn * 1_024)?;
        let cur_b = arena.alloc_f32(rows_tdnn * 1_024)?;
        let out_buf = self
            .rt
            .ctx
            .alloc_buffer(b * CAMP_EMB_DIM * 4)
            .map_err(metal_err)?;

        let batch = self.rt.ctx.begin_batch().map_err(metal_err)?;
        self.head
            .encode(&self.rt, &batch, &arena, fbank.as_slice(), fcm_out, b, t)?;

        // TDNN: Conv1d(in=320, out=128, k=5, stride=2, pad=2) + BatchNorm + ReLU
        self.rt.audio.conv1d_f32(
            &batch,
            fcm_out,
            self.tdnn_linear_weight.as_slice(),
            None,
            cur_a,
            b,
            t,
            t_tdnn,
            CAMP_FCM_OUT_CHANNELS,
            CAMP_INIT_CHANNELS,
            5,
            2,
            1,
            2,
            1,
        );
        self.tdnn_nonlinear
            .encode(&self.rt, &batch, cur_a, cur_a, rows_tdnn);

        let mut cur_is_a = true;
        for (block, transit) in &self.blocks {
            let mut ch = block.in_channels;
            for layer in &block.layers {
                let (src, dst) = if cur_is_a {
                    (cur_a, cur_b)
                } else {
                    (cur_b, cur_a)
                };
                let mark = arena.mark();
                let y = arena.alloc_f32(rows_tdnn * layer.out_channels)?;
                layer.encode(&self.rt, &batch, &arena, src, y, b, t_tdnn)?;
                self.rt.ops.concat_last_dim_f32(
                    &batch,
                    src,
                    y,
                    dst,
                    rows_tdnn,
                    ch,
                    layer.out_channels,
                );
                arena.restore(mark);
                ch += layer.out_channels;
                cur_is_a = !cur_is_a;
            }
            let (src, dst) = if cur_is_a {
                (cur_a, cur_b)
            } else {
                (cur_b, cur_a)
            };
            transit
                .nonlinear
                .encode(&self.rt, &batch, src, src, rows_tdnn);
            self.rt.ops.matmul_f32(
                &batch,
                src,
                transit.linear_weight.as_slice(),
                None,
                dst,
                rows_tdnn,
                transit.in_channels,
                transit.out_channels,
            );
            cur_is_a = !cur_is_a;
        }

        let final_feat = if cur_is_a { cur_a } else { cur_b };
        self.out_nonlinear
            .encode(&self.rt, &batch, final_feat, final_feat, rows_tdnn);

        let stats = arena.alloc_f32(b * self.final_channels * 2)?;
        self.rt.audio.stats_pool_ddof1_f32(
            &batch,
            final_feat,
            stats,
            b,
            t_tdnn,
            self.final_channels,
        );

        let dense_tmp = arena.alloc_f32(b * CAMP_EMB_DIM)?;
        self.rt.ops.matmul_f32(
            &batch,
            stats,
            self.dense_linear_weight.as_slice(),
            None,
            dense_tmp,
            b,
            self.final_channels * 2,
            CAMP_EMB_DIM,
        );
        self.dense_nonlinear
            .encode(&self.rt, &batch, dense_tmp, out_buf.as_slice(), b);

        batch.commit_and_wait().map_err(metal_err)?;
        Ok(Tensor::from_f32_buffer(out_buf, vec![b, CAMP_EMB_DIM]))
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::PathBuf};

    use safetensors::SafeTensors;

    use super::*;
    use crate::core::{
        config::{DEFAULT_MODEL_REPO, EmoAlpha},
        dsp::cosine_similarity_and_max_diff,
        models::{SpkProjWeights, resolve_model_dir},
        voice::SpeakerContext,
    };

    #[test]
    fn test_should_match_python_reference_cp08_campplus_and_conds() {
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

        let camp_res = CampPlus::load_from_path(model_dir.join("raw/campplus.safetensors"));
        assert!(camp_res.is_ok(), "failed to load CampPlus: {camp_res:?}");
        let Ok(camp) = camp_res else {
            return;
        };
        let Ok(rt) = CoreMetal::shared() else {
            return;
        };

        let (fbank_shape, fbank_data) = extract_f32(&st, "campplus_fbank");
        let (expected_style_shape, expected_style) = extract_f32(&st, "style");
        let (_, expected_emovec) = extract_f32(&st, "emovec");
        let (_, expected_conds) = extract_f32(&st, "conds");

        let Ok(fbank_arr) = Tensor::from_f32_slice(&rt, &fbank_data, &fbank_shape) else {
            return;
        };
        let style_res = camp.forward(&fbank_arr);
        assert!(style_res.is_ok(), "CampPlus forward failed: {style_res:?}");
        let Ok(style_arr) = style_res else {
            return;
        };

        assert_eq!(style_arr.shape(), expected_style_shape.as_slice());

        let rust_style = style_arr.to_f32_vec().unwrap_or_default();
        let (style_cos, style_diff) = cosine_similarity_and_max_diff(&rust_style, &expected_style);
        assert!(
            style_cos >= 0.999_9,
            "CP-08 style cosine similarity {style_cos} < 0.9999"
        );
        assert!(
            style_diff < 1e-3,
            "CP-08 style max_abs_diff {style_diff} >= 1e-3"
        );

        let Ok(spk_proj) = SpkProjWeights::load_from_path(model_dir.join("spk_proj.npz")) else {
            return;
        };
        let Ok(spk_cond) = spk_proj.project(&rust_style) else {
            return;
        };
        let Ok(rust_conds) =
            SpeakerContext::build_conds(&spk_cond, &expected_emovec, EmoAlpha::default())
        else {
            return;
        };
        let (conds_cos, conds_diff) = cosine_similarity_and_max_diff(&rust_conds, &expected_conds);
        assert!(
            conds_cos >= 0.999_9,
            "CP-08 conds cosine similarity {conds_cos} < 0.9999"
        );
        assert!(
            conds_diff < 1e-3,
            "CP-08 conds max_abs_diff {conds_diff} >= 1e-3"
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

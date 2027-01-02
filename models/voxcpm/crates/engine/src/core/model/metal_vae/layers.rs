//! Core AudioVAE V2 neural network primitives (causal 1D convs, transposed convs, Snake1d,
//! dilated residual units, stochastic noise blocks, and sample-rate FiLM conditioning).

use super::{TensorRef, VaeLoader, VaeRun, sample_gaussian_f32};
use crate::{
    core::error::{Result, VoxCpmError},
    metal_runtime::MetalBuffer,
};

/// Pads `x_ref` on the left by `left_frames` (zero-padding in batch mode, or concatenating the
/// saved causal tail in streaming mode) and persists the new trailing `left_frames` slice into
/// `state` when streaming.
fn pad_left_and_update_state(
    run: &mut VaeRun<'_>,
    x_ref: TensorRef,
    t_in: usize,
    c_in: usize,
    left_frames: usize,
    state: Option<&mut Option<MetalBuffer>>,
) -> Result<(TensorRef, usize)> {
    let pad_t = t_in + left_frames;
    let pad_idx = run.alloc_f32(pad_t, c_in)?;
    let prev = state
        .as_deref()
        .and_then(Option::as_ref)
        .map(MetalBuffer::as_slice);
    run.ops.pad_or_concat_left_f32(
        &run.batch,
        prev,
        run.resolve(x_ref),
        run.slice(pad_idx),
        left_frames,
        t_in,
        c_in,
    )?;
    if let Some(st) = state {
        let tail_buf = run
            .ops
            .ctx()
            .alloc_buffer(left_frames * c_in * std::mem::size_of::<f32>())?;
        run.ops.slice_time_f32(
            &run.batch,
            run.slice(pad_idx),
            tail_buf.as_slice(),
            t_in,
            left_frames,
            c_in,
        )?;
        // Keep the old state buffer alive until this serial batch completes.
        if let Some(old) = st.replace(tail_buf) {
            run.keep_alive(old);
        }
    }
    Ok((TensorRef::Temp(pad_idx), pad_t))
}

/// Causal 1D convolution in channel-last `(T, C)` FP32 layout.
#[derive(Debug)]
pub(super) struct CausalConv1d {
    weight: MetalBuffer,
    bias: Option<MetalBuffer>,
    c_in: usize,
    pub(super) c_out: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    left_pad: usize,
    groups: usize,
}

impl CausalConv1d {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        stride: usize,
        dilation: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let (weight, [c_out, kernel_size, c_in_g]) =
            loader.load_conv3d_weight(prefix, "conv1d [C_out, K, C_in/g]")?;
        let c_in = c_in_g.checked_mul(groups).ok_or_else(|| {
            VoxCpmError::weight(format!("{prefix}.weight"), "c_in * groups overflow")
        })?;
        let bias = loader.load_conv_bias(prefix, c_out, has_bias)?;
        let left_pad = (padding * 2).saturating_sub(output_padding);
        Ok(Self {
            weight,
            bias,
            c_in,
            c_out,
            kernel_size,
            stride,
            dilation,
            left_pad,
            groups,
        })
    }

    pub(super) fn load_simple(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        padding: usize,
        groups: usize,
        has_bias: bool,
    ) -> Result<Self> {
        Self::load(loader, prefix, 1, 1, padding, 0, groups, has_bias)
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_in: usize,
        state: Option<&mut Option<MetalBuffer>>,
    ) -> Result<(TensorRef, usize)> {
        let (conv_in_ref, padded_t) = if self.left_pad > 0 {
            pad_left_and_update_state(run, x_ref, t_in, self.c_in, self.left_pad, state)?
        } else {
            (x_ref, t_in)
        };
        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        let t_out = padded_t
            .checked_sub(eff_k)
            .ok_or_else(|| VoxCpmError::Audio("CausalConv1d input shorter than kernel".into()))?
            / self.stride
            + 1;
        let out = run.emit_f32(t_out, self.c_out, |r, dst| {
            r.ops.conv1d_f32(
                &r.batch,
                r.resolve(conv_in_ref),
                &self.weight,
                self.bias.as_ref(),
                dst,
                padded_t,
                self.c_in,
                self.c_out,
                self.kernel_size,
                self.stride,
                self.dilation,
                self.groups,
            )
        })?;
        if self.left_pad > 0 {
            run.release(conv_in_ref);
        }
        Ok((out, t_out))
    }
}

/// Causal 1D transposed convolution in channel-last `(T, C)` FP32 layout.
#[derive(Debug)]
pub(super) struct CausalTransposeConv1d {
    weight: MetalBuffer,
    bias: Option<MetalBuffer>,
    c_in: usize,
    pub(super) c_out: usize,
    kernel_size: usize,
    stride: usize,
    trim: usize,
    ctx_frames: usize,
}

impl CausalTransposeConv1d {
    pub(super) fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        stride: usize,
        padding: usize,
        output_padding: usize,
    ) -> Result<Self> {
        let (weight, [c_out, kernel_size, c_in]) =
            loader.load_conv3d_weight(prefix, "conv_transpose1d [C_out, K, C_in]")?;
        let bias = loader.load_conv_bias(prefix, c_out, false)?;
        let trim = (padding * 2).saturating_sub(output_padding);
        let ctx_frames = kernel_size.saturating_sub(1) / stride.max(1);
        Ok(Self {
            weight,
            bias,
            c_in,
            c_out,
            kernel_size,
            stride,
            trim,
            ctx_frames,
        })
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_in: usize,
        state: Option<&mut Option<MetalBuffer>>,
    ) -> Result<(TensorRef, usize)> {
        let streaming = state.is_some() && self.ctx_frames > 0;
        let (in_ref, t_full, left) = if streaming {
            let (full_ref, t_full) =
                pad_left_and_update_state(run, x_ref, t_in, self.c_in, self.ctx_frames, state)?;
            (full_ref, t_full, self.ctx_frames * self.stride)
        } else {
            (x_ref, t_in, 0)
        };

        let raw_len = (t_full - 1) * self.stride + self.kernel_size;
        let end = raw_len.checked_sub(self.trim).ok_or_else(|| {
            VoxCpmError::Audio(format!(
                "CausalTransposeConv1d trim {} exceeds raw output length {raw_len}",
                self.trim
            ))
        })?;
        if end <= left {
            return Err(VoxCpmError::Audio(format!(
                "CausalTransposeConv1d output slice [{left}..{end}] is empty"
            )));
        }
        let out_len = end - left;
        let out = run.emit_f32(out_len, self.c_out, |r, dst| {
            r.ops.conv_transpose1d_f32(
                &r.batch,
                r.resolve(in_ref),
                &self.weight,
                self.bias.as_ref(),
                dst,
                t_full,
                out_len,
                left,
                self.c_in,
                self.c_out,
                self.kernel_size,
                self.stride,
            )
        })?;
        if streaming {
            run.release(in_ref);
        }
        Ok((out, out_len))
    }
}

/// Periodic Snake activation: `x + (1 / (alpha + 1e-9)) * sin(alpha * x)^2`.
#[derive(Debug)]
pub(super) struct Snake1d {
    alpha: MetalBuffer,
    inv_alpha: MetalBuffer,
    channels: usize,
}

impl Snake1d {
    pub(super) fn load(loader: &mut VaeLoader<'_>, prefix: &str) -> Result<Self> {
        let (alpha_vals, _) = loader.reader.load_f32_vec(&format!("{prefix}.alpha"))?;
        let channels = alpha_vals.len();
        let inv_vals: Vec<f32> = alpha_vals.iter().map(|&a| 1.0_f32 / (a + 1e-9)).collect();
        let alpha = loader.upload_f32_slice(&alpha_vals)?;
        let inv_alpha = loader.upload_f32_slice(&inv_vals)?;
        Ok(Self {
            alpha,
            inv_alpha,
            channels,
        })
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_len: usize,
    ) -> Result<TensorRef> {
        run.emit_f32(t_len, self.channels, |r, dst| {
            r.ops.snake1d_f32(
                &r.batch,
                r.resolve(x_ref),
                &self.alpha,
                &self.inv_alpha,
                dst,
                t_len,
                self.channels,
            )
        })
    }
}

/// Dilated causal residual unit (`Snake -> CausalConv(k=7) -> Snake -> CausalConv(k=1) + x`).
#[derive(Debug)]
pub(super) struct CausalResidualUnit {
    snake1: Snake1d,
    conv1: CausalConv1d,
    snake2: Snake1d,
    conv2: CausalConv1d,
}

impl CausalResidualUnit {
    pub(super) fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        dilation: usize,
        kernel: usize,
        groups: usize,
    ) -> Result<Self> {
        let pad = ((kernel - 1) * dilation) / 2;
        Ok(Self {
            snake1: Snake1d::load(loader, &format!("{prefix}.snake1"))?,
            conv1: CausalConv1d::load(
                loader,
                &format!("{prefix}.conv1"),
                1,
                dilation,
                pad,
                0,
                groups,
                true,
            )?,
            snake2: Snake1d::load(loader, &format!("{prefix}.snake2"))?,
            conv2: CausalConv1d::load_simple(loader, &format!("{prefix}.conv2"), 0, 1, true)?,
        })
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_len: usize,
        conv1_state: Option<&mut Option<MetalBuffer>>,
    ) -> Result<TensorRef> {
        let h1 = self.snake1.forward(run, x_ref, t_len)?;
        let (h2, t1) = self.conv1.forward(run, h1, t_len, conv1_state)?;
        run.release(h1);
        let h3 = self.snake2.forward(run, h2, t1)?;
        run.release(h2);
        let (h4, t2) = self.conv2.forward(run, h3, t1, None)?;
        run.release(h3);
        let out = run.emit_f32(t2, self.conv2.c_out, |r, dst| {
            r.ops.add_f32(
                &r.batch,
                r.resolve(x_ref),
                r.resolve(h4),
                dst,
                t2 * self.conv2.c_out,
            )
        })?;
        run.release(h4);
        Ok(out)
    }
}

/// Loads the standard 3-unit dilated residual stack (`res1/res2/res3` with dilations 1, 3, 9).
pub(super) fn load_res_stack(
    loader: &mut VaeLoader<'_>,
    prefix: &str,
    groups: usize,
) -> Result<[CausalResidualUnit; 3]> {
    Ok([
        CausalResidualUnit::load(loader, &format!("{prefix}.res1"), 1, 7, groups)?,
        CausalResidualUnit::load(loader, &format!("{prefix}.res2"), 3, 7, groups)?,
        CausalResidualUnit::load(loader, &format!("{prefix}.res3"), 9, 7, groups)?,
    ])
}

/// Optional stochastic noise injection layer inside decoder blocks.
#[derive(Debug)]
pub(super) struct NoiseBlock {
    linear: CausalConv1d,
}

impl NoiseBlock {
    pub(super) fn load(loader: &mut VaeLoader<'_>, prefix: &str) -> Result<Self> {
        Ok(Self {
            linear: CausalConv1d::load_simple(loader, &format!("{prefix}.linear"), 0, 1, false)?,
        })
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_len: usize,
        rng_state: &mut u64,
    ) -> Result<TensorRef> {
        let (h, _) = self.linear.forward(run, x_ref, t_len, None)?;
        let noise_buf = run
            .ops
            .ctx()
            .buffer_from_slice(&sample_gaussian_f32(t_len, rng_state))?;
        let noise_idx = run.keep_alive(noise_buf);
        let out = run.emit_f32(t_len, self.linear.c_out, |r, dst| {
            r.ops.noise_block_f32(
                &r.batch,
                r.resolve(x_ref),
                r.resolve(h),
                r.slice(noise_idx),
                dst,
                t_len,
                self.linear.c_out,
            )
        })?;
        run.release(h);
        Ok(out)
    }
}

/// Sample-rate conditioning layer (FiLM scale + bias, add, or concat per decoder block).
#[derive(Debug)]
pub(super) struct SampleRateConditionLayer {
    kind: SrCondKind,
    num_buckets: usize,
    out_layer: Option<(Snake1d, CausalConv1d)>,
}

#[derive(Debug)]
enum SrCondKind {
    ScaleBias {
        scale_embed: MetalBuffer,
        bias_embed: MetalBuffer,
        channels: usize,
    },
    Add {
        cond_embed: MetalBuffer,
        channels: usize,
    },
    Concat {
        cond_embed: MetalBuffer,
        cond_dim: usize,
    },
}

impl SampleRateConditionLayer {
    pub(super) fn load(
        loader: &mut VaeLoader<'_>,
        prefix: &str,
        cond_type: &str,
        out_layer: bool,
    ) -> Result<Self> {
        let (kind, num_buckets) = match cond_type {
            "scale_bias" | "scale_bias_init" => {
                let s_key = format!("{prefix}.scale_embed.weight");
                let (scale_embed, s_rows, s_cols) = loader.load_embed_2d(&s_key, "scale_embed")?;
                let (bias_embed, b_rows, b_cols) =
                    loader.load_embed_2d(&format!("{prefix}.bias_embed.weight"), "bias_embed")?;
                if (s_rows, s_cols) != (b_rows, b_cols) {
                    return Err(VoxCpmError::weight(
                        s_key,
                        format!(
                            "expected matching 2D scale/bias embed, got [{s_rows}, {s_cols}] vs \
                             [{b_rows}, {b_cols}]"
                        ),
                    ));
                }
                (
                    SrCondKind::ScaleBias {
                        scale_embed,
                        bias_embed,
                        channels: s_cols,
                    },
                    s_rows,
                )
            }
            "add" | "concat" => {
                let (cond_embed, rows, dim) =
                    loader.load_embed_2d(&format!("{prefix}.cond_embed.weight"), "cond_embed")?;
                let kind = if cond_type == "add" {
                    SrCondKind::Add {
                        cond_embed,
                        channels: dim,
                    }
                } else {
                    SrCondKind::Concat {
                        cond_embed,
                        cond_dim: dim,
                    }
                };
                (kind, rows)
            }
            other => {
                return Err(VoxCpmError::Config(format!(
                    "unsupported AudioVAE cond_type: {other}"
                )));
            }
        };

        let out_layer = if out_layer {
            let snake = Snake1d::load(loader, &format!("{prefix}.out_snake"))?;
            let conv =
                CausalConv1d::load_simple(loader, &format!("{prefix}.out_conv"), 0, 1, true)?;
            Some((snake, conv))
        } else {
            None
        };
        Ok(Self {
            kind,
            num_buckets,
            out_layer,
        })
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        x_ref: TensorRef,
        t_len: usize,
        c_in: usize,
        sr_idx: usize,
    ) -> Result<TensorRef> {
        if sr_idx >= self.num_buckets {
            return Err(VoxCpmError::Config(format!(
                "AudioVAE sr_bucket_idx {sr_idx} out of range for num_buckets={}",
                self.num_buckets
            )));
        }
        let mut h = match &self.kind {
            SrCondKind::ScaleBias {
                scale_embed,
                bias_embed,
                channels,
            } => run.emit_f32(t_len, *channels, |r, dst| {
                r.ops.sr_cond_scale_bias_f32(
                    &r.batch,
                    r.resolve(x_ref),
                    scale_embed,
                    bias_embed,
                    dst,
                    t_len,
                    *channels,
                    sr_idx,
                )
            })?,
            SrCondKind::Add {
                cond_embed,
                channels,
            } => run.emit_f32(t_len, *channels, |r, dst| {
                r.ops.sr_cond_add_f32(
                    &r.batch,
                    r.resolve(x_ref),
                    cond_embed,
                    dst,
                    t_len,
                    *channels,
                    sr_idx,
                )
            })?,
            SrCondKind::Concat {
                cond_embed,
                cond_dim,
            } => run.emit_f32(t_len, c_in + *cond_dim, |r, dst| {
                r.ops.sr_cond_concat_f32(
                    &r.batch,
                    r.resolve(x_ref),
                    cond_embed,
                    dst,
                    t_len,
                    c_in,
                    *cond_dim,
                    sr_idx,
                )
            })?,
        };

        if let Some((snake, conv)) = &self.out_layer {
            let s = snake.forward(run, h, t_len)?;
            run.release(h);
            let (h2, _) = conv.forward(run, s, t_len, None)?;
            run.release(s);
            h = h2;
        }
        Ok(h)
    }
}

/// Depthwise-separable or standard `conv_in` front-end of `CausalDecoder`.
#[derive(Debug)]
pub(super) enum DecoderConvIn {
    Depthwise { dw: CausalConv1d, pw: CausalConv1d },
    Dense(CausalConv1d),
}

impl DecoderConvIn {
    pub(super) fn out_channels(&self) -> usize {
        match self {
            Self::Depthwise { pw, .. } => pw.c_out,
            Self::Dense(c) => c.c_out,
        }
    }

    pub(super) fn forward(
        &self,
        run: &mut VaeRun<'_>,
        t_in: usize,
        state: Option<&mut Option<MetalBuffer>>,
    ) -> Result<(TensorRef, usize)> {
        match self {
            Self::Depthwise { dw, pw } => {
                let (h, t1) = dw.forward(run, TensorRef::Input, t_in, state)?;
                let out = pw.forward(run, h, t1, None)?;
                run.release(h);
                Ok(out)
            }
            Self::Dense(conv) => conv.forward(run, TensorRef::Input, t_in, state),
        }
    }
}

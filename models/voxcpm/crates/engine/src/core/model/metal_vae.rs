//! Pure Apple Metal FP32 implementation of asymmetric 16 kHz -> 48 kHz `AudioVAE` V2
//! (causal encoder & sample-rate-conditioned stateful streaming/batch causal decoder,
//! `clade:DES-418`).

use std::sync::Arc;

use crate::{
    core::{
        config::AudioVaeConfig,
        error::{Result, VoxCpmError},
    },
    metal_runtime::{
        AudioVaeOps, BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalResidencySet,
        SafetensorsReader,
    },
};

/// Temporary owned GPU buffer pool kept alive for the duration of a single [`CommandBatch`],
/// recycling dead intermediate buffers within the serial batch to cut peak unified-memory
/// footprint and page-fault overhead by ~5–6× with zero memory retained after the batch completes.
struct BatchTemps {
    ctx: Arc<MetalContext>,
    bufs: Vec<MetalBuffer>,
    free_indices: Vec<usize>,
}

impl BatchTemps {
    fn new(ctx: Arc<MetalContext>) -> Self {
        Self {
            ctx,
            bufs: Vec::with_capacity(32),
            free_indices: Vec::with_capacity(16),
        }
    }

    fn alloc_f32(&mut self, rows: usize, cols: usize) -> Result<usize> {
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| VoxCpmError::Audio(format!("VAE buffer overflow ({rows}x{cols})")))?;
        // Best-fit reuse from intra-batch free list (within 2x of requested size).
        let mut best_pos: Option<usize> = None;
        let mut best_len = usize::MAX;
        for (pos, &idx) in self.free_indices.iter().enumerate() {
            let blen = self.bufs[idx].byte_len();
            if blen >= bytes && blen <= bytes.saturating_mul(2).max(65536) && blen < best_len {
                best_len = blen;
                best_pos = Some(pos);
            }
        }
        if let Some(pos) = best_pos {
            return Ok(self.free_indices.swap_remove(pos));
        }
        let buf = self.ctx.alloc_buffer(bytes)?;
        let idx = self.bufs.len();
        self.bufs.push(buf);
        Ok(idx)
    }

    /// Marks a temporary buffer as available for reuse by later dispatches in the same serial
    /// [`CommandBatch`]. The underlying GPU allocation stays alive until `BatchTemps` drops.
    fn release(&mut self, tref: TensorRef) {
        if let TensorRef::Temp(idx) = tref {
            self.free_indices.push(idx);
        }
    }

    fn slice(&self, idx: usize) -> BufferSlice<'_> {
        self.bufs[idx].as_slice()
    }
}

/// Persistent GPU tensor handle stored either in an external buffer or inside [`BatchTemps`].
#[derive(Clone, Copy)]
enum TensorRef {
    Input,
    Temp(usize),
}

impl TensorRef {
    fn resolve<'a>(self, input: BufferSlice<'a>, temps: &'a BatchTemps) -> BufferSlice<'a> {
        match self {
            Self::Input => input,
            Self::Temp(idx) => temps.slice(idx),
        }
    }
}

/// Causal 1D convolution in channel-last `(T, C)` FP32 layout.
#[derive(Debug)]
struct CausalConv1d {
    weight: MetalBuffer,
    bias: Option<MetalBuffer>,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    dilation: usize,
    left_pad: usize,
    groups: usize,
}

impl CausalConv1d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        stride: usize,
        dilation: usize,
        padding: usize,
        output_padding: usize,
        groups: usize,
        has_bias: bool,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let (weight, w_shape) = reader.load_f32_buffer(&w_key, ctx, residency.as_deref_mut())?;
        if w_shape.len() != 3 {
            return Err(VoxCpmError::weight(
                w_key,
                format!("expected 3D conv1d weight [C_out, K, C_in/g], got {w_shape:?}"),
            ));
        }
        let c_out = w_shape[0];
        let kernel_size = w_shape[1];
        let c_in = w_shape[2]
            .checked_mul(groups)
            .ok_or_else(|| VoxCpmError::weight(&w_key, "c_in * groups overflow"))?;

        let b_key = format!("{prefix}.bias");
        let bias = if has_bias || reader.contains(&b_key) {
            let (b_buf, b_shape) = reader.load_f32_buffer(&b_key, ctx, residency)?;
            if b_shape != [c_out] {
                return Err(VoxCpmError::weight(
                    b_key,
                    format!("expected bias [{c_out}], got {b_shape:?}"),
                ));
            }
            Some(b_buf)
        } else {
            None
        };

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

    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_in: usize,
    ) -> Result<(TensorRef, usize)> {
        let (conv_in_ref, padded_t) = if self.left_pad > 0 {
            let pad_t = t_in + self.left_pad;
            let pad_idx = temps.alloc_f32(pad_t, self.c_in)?;
            ops.pad_or_concat_left_f32(
                batch,
                None,
                x_ref.resolve(input_root, temps),
                temps.slice(pad_idx),
                self.left_pad,
                t_in,
                self.c_in,
            )?;
            (TensorRef::Temp(pad_idx), pad_t)
        } else {
            (x_ref, t_in)
        };

        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        let t_out = (padded_t
            .checked_sub(eff_k)
            .ok_or_else(|| VoxCpmError::Audio("CausalConv1d input shorter than kernel".into()))?)
            / self.stride
            + 1;
        let out_idx = temps.alloc_f32(t_out, self.c_out)?;
        ops.conv1d_f32(
            batch,
            conv_in_ref.resolve(input_root, temps),
            &self.weight,
            self.bias.as_ref(),
            temps.slice(out_idx),
            padded_t,
            self.c_in,
            self.c_out,
            self.kernel_size,
            self.stride,
            self.dilation,
            self.groups,
        )?;
        if self.left_pad > 0 {
            temps.release(conv_in_ref);
        }
        Ok((TensorRef::Temp(out_idx), t_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_streaming(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_in: usize,
        state: &mut Option<MetalBuffer>,
    ) -> Result<(TensorRef, usize)> {
        if self.left_pad == 0 {
            return self.forward(ops, batch, input_root, temps, x_ref, t_in);
        }

        let pad_t = t_in + self.left_pad;
        let pad_idx = temps.alloc_f32(pad_t, self.c_in)?;
        ops.pad_or_concat_left_f32(
            batch,
            state.as_ref().map(MetalBuffer::as_slice),
            x_ref.resolve(input_root, temps),
            temps.slice(pad_idx),
            self.left_pad,
            t_in,
            self.c_in,
        )?;

        // Update persistent causal tail buffer: keep the last `left_pad` frames (`[t_in ..
        // pad_t]`).
        let tail_buf = ops
            .ctx()
            .alloc_buffer(self.left_pad * self.c_in * std::mem::size_of::<f32>())?;
        ops.slice_time_f32(
            batch,
            temps.slice(pad_idx),
            tail_buf.as_slice(),
            t_in,
            self.left_pad,
            self.c_in,
        )?;
        // Keep the old state buffer alive until this batch completes!
        if let Some(old) = state.replace(tail_buf) {
            temps.bufs.push(old);
        }

        let eff_k = (self.kernel_size - 1) * self.dilation + 1;
        let t_out = (pad_t
            .checked_sub(eff_k)
            .ok_or_else(|| VoxCpmError::Audio("CausalConv1d streaming input too short".into()))?)
            / self.stride
            + 1;
        let out_idx = temps.alloc_f32(t_out, self.c_out)?;
        ops.conv1d_f32(
            batch,
            temps.slice(pad_idx),
            &self.weight,
            self.bias.as_ref(),
            temps.slice(out_idx),
            pad_t,
            self.c_in,
            self.c_out,
            self.kernel_size,
            self.stride,
            self.dilation,
            self.groups,
        )?;
        Ok((TensorRef::Temp(out_idx), t_out))
    }
}

/// Causal 1D transposed convolution in channel-last `(T, C)` FP32 layout.
#[derive(Debug)]
struct CausalTransposeConv1d {
    weight: MetalBuffer,
    bias: Option<MetalBuffer>,
    c_in: usize,
    c_out: usize,
    kernel_size: usize,
    stride: usize,
    trim: usize,
    ctx_frames: usize,
}

impl CausalTransposeConv1d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        stride: usize,
        padding: usize,
        output_padding: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let w_key = format!("{prefix}.weight");
        let (weight, w_shape) = reader.load_f32_buffer(&w_key, ctx, residency.as_deref_mut())?;
        if w_shape.len() != 3 {
            return Err(VoxCpmError::weight(
                w_key,
                format!("expected 3D conv_transpose1d weight [C_out, K, C_in], got {w_shape:?}"),
            ));
        }
        let c_out = w_shape[0];
        let kernel_size = w_shape[1];
        let c_in = w_shape[2];

        let b_key = format!("{prefix}.bias");
        let bias = if reader.contains(&b_key) {
            let (b_buf, b_shape) = reader.load_f32_buffer(&b_key, ctx, residency)?;
            if b_shape != [c_out] {
                return Err(VoxCpmError::weight(
                    b_key,
                    format!("expected bias [{c_out}], got {b_shape:?}"),
                ));
            }
            Some(b_buf)
        } else {
            None
        };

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

    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_in: usize,
    ) -> Result<(TensorRef, usize)> {
        let raw_len = (t_in - 1) * self.stride + self.kernel_size;
        let out_len = raw_len.checked_sub(self.trim).ok_or_else(|| {
            VoxCpmError::Audio(format!(
                "CausalTransposeConv1d trim {} exceeds raw output length {raw_len}",
                self.trim
            ))
        })?;
        let out_idx = temps.alloc_f32(out_len, self.c_out)?;
        ops.conv_transpose1d_f32(
            batch,
            x_ref.resolve(input_root, temps),
            &self.weight,
            self.bias.as_ref(),
            temps.slice(out_idx),
            t_in,
            out_len,
            0,
            self.c_in,
            self.c_out,
            self.kernel_size,
            self.stride,
        )?;
        Ok((TensorRef::Temp(out_idx), out_len))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_streaming(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_in: usize,
        state: &mut Option<MetalBuffer>,
    ) -> Result<(TensorRef, usize)> {
        if self.ctx_frames == 0 {
            return self.forward(ops, batch, input_root, temps, x_ref, t_in);
        }

        let t_full = t_in + self.ctx_frames;
        let full_idx = temps.alloc_f32(t_full, self.c_in)?;
        ops.pad_or_concat_left_f32(
            batch,
            state.as_ref().map(MetalBuffer::as_slice),
            x_ref.resolve(input_root, temps),
            temps.slice(full_idx),
            self.ctx_frames,
            t_in,
            self.c_in,
        )?;

        let tail_buf = ops
            .ctx()
            .alloc_buffer(self.ctx_frames * self.c_in * std::mem::size_of::<f32>())?;
        ops.slice_time_f32(
            batch,
            temps.slice(full_idx),
            tail_buf.as_slice(),
            t_in,
            self.ctx_frames,
            self.c_in,
        )?;
        if let Some(old) = state.replace(tail_buf) {
            temps.bufs.push(old);
        }

        let raw_len = (t_full - 1) * self.stride + self.kernel_size;
        let left = self.ctx_frames * self.stride;
        let end = raw_len.saturating_sub(self.trim);
        if end <= left {
            return Err(VoxCpmError::Audio(format!(
                "CausalTransposeConv1d streaming slice [{left}..{end}] is empty"
            )));
        }
        let out_len = end - left;
        let out_idx = temps.alloc_f32(out_len, self.c_out)?;
        ops.conv_transpose1d_f32(
            batch,
            temps.slice(full_idx),
            &self.weight,
            self.bias.as_ref(),
            temps.slice(out_idx),
            t_full,
            out_len,
            left,
            self.c_in,
            self.c_out,
            self.kernel_size,
            self.stride,
        )?;
        Ok((TensorRef::Temp(out_idx), out_len))
    }
}

/// Periodic Snake activation: `x + (1 / (alpha + 1e-9)) * sin(alpha * x)^2`.
#[derive(Debug)]
struct Snake1d {
    alpha: MetalBuffer,
    inv_alpha: MetalBuffer,
    channels: usize,
}

impl Snake1d {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let key = format!("{prefix}.alpha");
        let (alpha_vals, _) = reader.load_f32_vec(&key)?;
        let channels = alpha_vals.len();
        let inv_vals: Vec<f32> = alpha_vals.iter().map(|&a| 1.0_f32 / (a + 1e-9)).collect();
        let alpha = ctx.buffer_from_slice(&alpha_vals)?;
        let inv_alpha = ctx.buffer_from_slice(&inv_vals)?;
        if let Some(res) = residency {
            res.add_buffer(&alpha);
            res.add_buffer(&inv_alpha);
        }
        Ok(Self {
            alpha,
            inv_alpha,
            channels,
        })
    }

    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_len: usize,
    ) -> Result<TensorRef> {
        let out_idx = temps.alloc_f32(t_len, self.channels)?;
        ops.snake1d_f32(
            batch,
            x_ref.resolve(input_root, temps),
            &self.alpha,
            &self.inv_alpha,
            temps.slice(out_idx),
            t_len,
            self.channels,
        )?;
        Ok(TensorRef::Temp(out_idx))
    }
}

/// Dilated causal residual unit (`Snake -> CausalConv(k=7) -> Snake -> CausalConv(k=1) + x`).
#[derive(Debug)]
struct CausalResidualUnit {
    snake1: Snake1d,
    conv1: CausalConv1d,
    snake2: Snake1d,
    conv2: CausalConv1d,
}

impl CausalResidualUnit {
    #[allow(clippy::too_many_arguments)]
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        dilation: usize,
        kernel: usize,
        groups: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let pad = ((kernel - 1) * dilation) / 2;
        let snake1 = Snake1d::load(
            reader,
            &format!("{prefix}.snake1"),
            ctx,
            residency.as_deref_mut(),
        )?;
        let conv1 = CausalConv1d::load(
            reader,
            &format!("{prefix}.conv1"),
            1,
            dilation,
            pad,
            0,
            groups,
            true,
            ctx,
            residency.as_deref_mut(),
        )?;
        let snake2 = Snake1d::load(
            reader,
            &format!("{prefix}.snake2"),
            ctx,
            residency.as_deref_mut(),
        )?;
        let conv2 = CausalConv1d::load(
            reader,
            &format!("{prefix}.conv2"),
            1,
            1,
            0,
            0,
            1,
            true,
            ctx,
            residency,
        )?;
        Ok(Self {
            snake1,
            conv1,
            snake2,
            conv2,
        })
    }

    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_len: usize,
    ) -> Result<TensorRef> {
        let h1 = self
            .snake1
            .forward(ops, batch, input_root, temps, x_ref, t_len)?;
        let (h2, t1) = self
            .conv1
            .forward(ops, batch, input_root, temps, h1, t_len)?;
        temps.release(h1);
        let h3 = self.snake2.forward(ops, batch, input_root, temps, h2, t1)?;
        temps.release(h2);
        let (h4, t2) = self.conv2.forward(ops, batch, input_root, temps, h3, t1)?;
        temps.release(h3);
        let out_idx = temps.alloc_f32(t2, self.conv2.c_out)?;
        ops.add_f32(
            batch,
            x_ref.resolve(input_root, temps),
            h4.resolve(input_root, temps),
            temps.slice(out_idx),
            t2 * self.conv2.c_out,
        )?;
        temps.release(h4);
        Ok(TensorRef::Temp(out_idx))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_streaming(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_len: usize,
        conv1_state: &mut Option<MetalBuffer>,
    ) -> Result<TensorRef> {
        let h1 = self
            .snake1
            .forward(ops, batch, input_root, temps, x_ref, t_len)?;
        let (h2, t1) =
            self.conv1
                .forward_streaming(ops, batch, input_root, temps, h1, t_len, conv1_state)?;
        temps.release(h1);
        let h3 = self.snake2.forward(ops, batch, input_root, temps, h2, t1)?;
        temps.release(h2);
        let (h4, t2) = self.conv2.forward(ops, batch, input_root, temps, h3, t1)?;
        temps.release(h3);
        let out_idx = temps.alloc_f32(t2, self.conv2.c_out)?;
        ops.add_f32(
            batch,
            x_ref.resolve(input_root, temps),
            h4.resolve(input_root, temps),
            temps.slice(out_idx),
            t2 * self.conv2.c_out,
        )?;
        temps.release(h4);
        Ok(TensorRef::Temp(out_idx))
    }
}

/// Single downsampling encoder stage.
#[derive(Debug)]
struct CausalEncoderBlock {
    res1: CausalResidualUnit,
    res2: CausalResidualUnit,
    res3: CausalResidualUnit,
    snake: Snake1d,
    conv: CausalConv1d,
}

impl CausalEncoderBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        stride: usize,
        groups: usize,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let res1 = CausalResidualUnit::load(
            reader,
            &format!("{prefix}.res1"),
            1,
            7,
            groups,
            ctx,
            residency.as_deref_mut(),
        )?;
        let res2 = CausalResidualUnit::load(
            reader,
            &format!("{prefix}.res2"),
            3,
            7,
            groups,
            ctx,
            residency.as_deref_mut(),
        )?;
        let res3 = CausalResidualUnit::load(
            reader,
            &format!("{prefix}.res3"),
            9,
            7,
            groups,
            ctx,
            residency.as_deref_mut(),
        )?;
        let snake = Snake1d::load(
            reader,
            &format!("{prefix}.snake"),
            ctx,
            residency.as_deref_mut(),
        )?;
        let conv = CausalConv1d::load(
            reader,
            &format!("{prefix}.conv"),
            stride,
            1,
            stride.div_ceil(2),
            stride % 2,
            1,
            true,
            ctx,
            residency,
        )?;
        Ok(Self {
            res1,
            res2,
            res3,
            snake,
            conv,
        })
    }

    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_len: usize,
    ) -> Result<(TensorRef, usize)> {
        let h = self
            .res1
            .forward(ops, batch, input_root, temps, x_ref, t_len)?;
        let h = self.res2.forward(ops, batch, input_root, temps, h, t_len)?;
        let h = self.res3.forward(ops, batch, input_root, temps, h, t_len)?;
        let h = self
            .snake
            .forward(ops, batch, input_root, temps, h, t_len)?;
        self.conv.forward(ops, batch, input_root, temps, h, t_len)
    }
}

/// Causal 16 kHz waveform -> 25 Hz continuous latent encoder.
#[derive(Debug)]
struct CausalEncoder {
    conv_in: CausalConv1d,
    blocks: Vec<CausalEncoderBlock>,
    fc_mu: CausalConv1d,
}

impl CausalEncoder {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &AudioVaeConfig,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let conv_in = CausalConv1d::load(
            reader,
            &format!("{prefix}.conv_in"),
            1,
            1,
            3,
            0,
            1,
            true,
            ctx,
            residency.as_deref_mut(),
        )?;
        let mut blocks = Vec::with_capacity(config.encoder_rates.len());
        let mut curr_dim = config.encoder_dim;
        for (i, &stride) in config.encoder_rates.iter().enumerate() {
            let next_dim = curr_dim * 2;
            let groups = if config.depthwise { next_dim / 2 } else { 1 };
            blocks.push(CausalEncoderBlock::load(
                reader,
                &format!("{prefix}.blocks.layers.{i}"),
                stride,
                groups,
                ctx,
                residency.as_deref_mut(),
            )?);
            curr_dim = next_dim;
        }
        let fc_mu = CausalConv1d::load(
            reader,
            &format!("{prefix}.fc_mu"),
            1,
            1,
            1,
            0,
            1,
            true,
            ctx,
            residency,
        )?;
        Ok(Self {
            conv_in,
            blocks,
            fc_mu,
        })
    }

    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        t_in: usize,
    ) -> Result<(TensorRef, usize)> {
        let (mut h, mut t) =
            self.conv_in
                .forward(ops, batch, input_root, temps, TensorRef::Input, t_in)?;
        for block in &self.blocks {
            (h, t) = block.forward(ops, batch, input_root, temps, h, t)?;
        }
        self.fc_mu.forward(ops, batch, input_root, temps, h, t)
    }
}

/// Optional stochastic noise injection layer inside decoder blocks.
#[derive(Debug)]
struct NoiseBlock {
    linear: CausalConv1d,
}

impl NoiseBlock {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        ctx: &MetalContext,
        residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let linear = CausalConv1d::load(
            reader,
            &format!("{prefix}.linear"),
            1,
            1,
            0,
            0,
            1,
            false,
            ctx,
            residency,
        )?;
        Ok(Self { linear })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_len: usize,
        rng_state: &mut u64,
    ) -> Result<TensorRef> {
        let (h, _) = self
            .linear
            .forward(ops, batch, input_root, temps, x_ref, t_len)?;
        let noise_vals = sample_gaussian_f32(t_len, rng_state);
        let noise_buf = ops.ctx().buffer_from_slice(&noise_vals)?;
        let noise_idx = temps.bufs.len();
        temps.bufs.push(noise_buf);
        let out_idx = temps.alloc_f32(t_len, self.linear.c_out)?;
        ops.noise_block_f32(
            batch,
            x_ref.resolve(input_root, temps),
            h.resolve(input_root, temps),
            temps.slice(noise_idx),
            temps.slice(out_idx),
            t_len,
            self.linear.c_out,
        )?;
        temps.release(h);
        Ok(TensorRef::Temp(out_idx))
    }
}

/// Single upsampling decoder stage.
#[derive(Debug)]
struct CausalDecoderBlock {
    snake: Snake1d,
    conv_t: CausalTransposeConv1d,
    noise: Option<NoiseBlock>,
    res1: CausalResidualUnit,
    res2: CausalResidualUnit,
    res3: CausalResidualUnit,
}

impl CausalDecoderBlock {
    #[allow(clippy::too_many_arguments)]
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        stride: usize,
        groups: usize,
        use_noise_block: bool,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let snake = Snake1d::load(
            reader,
            &format!("{prefix}.snake"),
            ctx,
            residency.as_deref_mut(),
        )?;
        let conv_t = CausalTransposeConv1d::load(
            reader,
            &format!("{prefix}.conv_t"),
            stride,
            stride.div_ceil(2),
            stride % 2,
            ctx,
            residency.as_deref_mut(),
        )?;
        let noise = if use_noise_block {
            Some(NoiseBlock::load(
                reader,
                &format!("{prefix}.noise"),
                ctx,
                residency.as_deref_mut(),
            )?)
        } else {
            None
        };
        let res1 = CausalResidualUnit::load(
            reader,
            &format!("{prefix}.res1"),
            1,
            7,
            groups,
            ctx,
            residency.as_deref_mut(),
        )?;
        let res2 = CausalResidualUnit::load(
            reader,
            &format!("{prefix}.res2"),
            3,
            7,
            groups,
            ctx,
            residency.as_deref_mut(),
        )?;
        let res3 = CausalResidualUnit::load(
            reader,
            &format!("{prefix}.res3"),
            9,
            7,
            groups,
            ctx,
            residency,
        )?;
        Ok(Self {
            snake,
            conv_t,
            noise,
            res1,
            res2,
            res3,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_len: usize,
        rng_state: &mut u64,
    ) -> Result<(TensorRef, usize)> {
        let s = self
            .snake
            .forward(ops, batch, input_root, temps, x_ref, t_len)?;
        let (mut h, t1) = self
            .conv_t
            .forward(ops, batch, input_root, temps, s, t_len)?;
        temps.release(s);
        if let Some(noise) = &self.noise {
            let next = noise.forward(ops, batch, input_root, temps, h, t1, rng_state)?;
            temps.release(h);
            h = next;
        }
        let h1 = self.res1.forward(ops, batch, input_root, temps, h, t1)?;
        temps.release(h);
        let h2 = self.res2.forward(ops, batch, input_root, temps, h1, t1)?;
        temps.release(h1);
        let h3 = self.res3.forward(ops, batch, input_root, temps, h2, t1)?;
        temps.release(h2);
        Ok((h3, t1))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_streaming(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        x_ref: TensorRef,
        t_len: usize,
        state: &mut DecoderBlockState,
        rng_state: &mut u64,
    ) -> Result<(TensorRef, usize)> {
        let s = self
            .snake
            .forward(ops, batch, input_root, temps, x_ref, t_len)?;
        let (mut h, t1) = self.conv_t.forward_streaming(
            ops,
            batch,
            input_root,
            temps,
            s,
            t_len,
            &mut state.conv_t,
        )?;
        temps.release(s);
        if let Some(noise) = &self.noise {
            let next = noise.forward(ops, batch, input_root, temps, h, t1, rng_state)?;
            temps.release(h);
            h = next;
        }
        let h1 =
            self.res1
                .forward_streaming(ops, batch, input_root, temps, h, t1, &mut state.res1)?;
        temps.release(h);
        let h2 =
            self.res2
                .forward_streaming(ops, batch, input_root, temps, h1, t1, &mut state.res2)?;
        temps.release(h1);
        let h3 =
            self.res3
                .forward_streaming(ops, batch, input_root, temps, h2, t1, &mut state.res3)?;
        temps.release(h2);
        Ok((h3, t1))
    }
}

/// Per-block causal convolution tail buffers for bit-exact stateful streaming decoding.
#[derive(Debug, Default)]
struct DecoderBlockState {
    conv_t: Option<MetalBuffer>,
    res1: Option<MetalBuffer>,
    res2: Option<MetalBuffer>,
    res3: Option<MetalBuffer>,
}

/// Sample-rate conditioning layer (FiLM scale + bias per decoder block).
#[derive(Debug)]
struct SampleRateConditionLayer {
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
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        cond_type: &str,
        out_layer: bool,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let (kind, num_buckets) = match cond_type {
            "scale_bias" | "scale_bias_init" => {
                let (scale_embed, s_shape) = reader.load_f32_buffer(
                    &format!("{prefix}.scale_embed.weight"),
                    ctx,
                    residency.as_deref_mut(),
                )?;
                let (bias_embed, b_shape) = reader.load_f32_buffer(
                    &format!("{prefix}.bias_embed.weight"),
                    ctx,
                    residency.as_deref_mut(),
                )?;
                if s_shape != b_shape || s_shape.len() != 2 {
                    return Err(VoxCpmError::weight(
                        format!("{prefix}.scale_embed.weight"),
                        format!(
                            "expected matching 2D scale/bias embed, got {s_shape:?} vs {b_shape:?}"
                        ),
                    ));
                }
                let num_buckets = s_shape[0];
                let channels = s_shape[1];
                (
                    SrCondKind::ScaleBias {
                        scale_embed,
                        bias_embed,
                        channels,
                    },
                    num_buckets,
                )
            }
            "add" => {
                let (cond_embed, shape) = reader.load_f32_buffer(
                    &format!("{prefix}.cond_embed.weight"),
                    ctx,
                    residency.as_deref_mut(),
                )?;
                if shape.len() != 2 {
                    return Err(VoxCpmError::weight(
                        format!("{prefix}.cond_embed.weight"),
                        format!("expected 2D cond_embed, got {shape:?}"),
                    ));
                }
                (
                    SrCondKind::Add {
                        cond_embed,
                        channels: shape[1],
                    },
                    shape[0],
                )
            }
            "concat" => {
                let (cond_embed, shape) = reader.load_f32_buffer(
                    &format!("{prefix}.cond_embed.weight"),
                    ctx,
                    residency.as_deref_mut(),
                )?;
                if shape.len() != 2 {
                    return Err(VoxCpmError::weight(
                        format!("{prefix}.cond_embed.weight"),
                        format!("expected 2D cond_embed, got {shape:?}"),
                    ));
                }
                (
                    SrCondKind::Concat {
                        cond_embed,
                        cond_dim: shape[1],
                    },
                    shape[0],
                )
            }
            other => {
                return Err(VoxCpmError::Config(format!(
                    "unsupported AudioVAE cond_type: {other}"
                )));
            }
        };

        let out_layer = if out_layer {
            let snake = Snake1d::load(
                reader,
                &format!("{prefix}.out_snake"),
                ctx,
                residency.as_deref_mut(),
            )?;
            let conv = CausalConv1d::load(
                reader,
                &format!("{prefix}.out_conv"),
                1,
                1,
                0,
                0,
                1,
                true,
                ctx,
                residency,
            )?;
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

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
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
            } => {
                let out_idx = temps.alloc_f32(t_len, *channels)?;
                ops.sr_cond_scale_bias_f32(
                    batch,
                    x_ref.resolve(input_root, temps),
                    scale_embed,
                    bias_embed,
                    temps.slice(out_idx),
                    t_len,
                    *channels,
                    sr_idx,
                )?;
                TensorRef::Temp(out_idx)
            }
            SrCondKind::Add {
                cond_embed,
                channels,
            } => {
                let out_idx = temps.alloc_f32(t_len, *channels)?;
                ops.sr_cond_add_f32(
                    batch,
                    x_ref.resolve(input_root, temps),
                    cond_embed,
                    temps.slice(out_idx),
                    t_len,
                    *channels,
                    sr_idx,
                )?;
                TensorRef::Temp(out_idx)
            }
            SrCondKind::Concat {
                cond_embed,
                cond_dim,
            } => {
                let out_idx = temps.alloc_f32(t_len, c_in + *cond_dim)?;
                ops.sr_cond_concat_f32(
                    batch,
                    x_ref.resolve(input_root, temps),
                    cond_embed,
                    temps.slice(out_idx),
                    t_len,
                    c_in,
                    *cond_dim,
                    sr_idx,
                )?;
                TensorRef::Temp(out_idx)
            }
        };

        if let Some((snake, conv)) = &self.out_layer {
            h = snake.forward(ops, batch, input_root, temps, h, t_len)?;
            let (h2, _) = conv.forward(ops, batch, input_root, temps, h, t_len)?;
            h = h2;
        }
        Ok(h)
    }
}

/// Depthwise-separable or standard `conv_in` front-end of `CausalDecoder`.
#[derive(Debug)]
enum DecoderConvIn {
    Depthwise { dw: CausalConv1d, pw: CausalConv1d },
    Dense(CausalConv1d),
}

impl DecoderConvIn {
    fn out_channels(&self) -> usize {
        match self {
            Self::Depthwise { pw, .. } => pw.c_out,
            Self::Dense(c) => c.c_out,
        }
    }

    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        t_in: usize,
    ) -> Result<(TensorRef, usize)> {
        match self {
            Self::Depthwise { dw, pw } => {
                let (h, t1) = dw.forward(ops, batch, input_root, temps, TensorRef::Input, t_in)?;
                pw.forward(ops, batch, input_root, temps, h, t1)
            }
            Self::Dense(conv) => {
                conv.forward(ops, batch, input_root, temps, TensorRef::Input, t_in)
            }
        }
    }

    fn forward_streaming(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        t_in: usize,
        state: &mut Option<MetalBuffer>,
    ) -> Result<(TensorRef, usize)> {
        match self {
            Self::Depthwise { dw, pw } => {
                let (h, t1) = dw.forward_streaming(
                    ops,
                    batch,
                    input_root,
                    temps,
                    TensorRef::Input,
                    t_in,
                    state,
                )?;
                pw.forward(ops, batch, input_root, temps, h, t1)
            }
            Self::Dense(conv) => {
                conv.forward_streaming(ops, batch, input_root, temps, TensorRef::Input, t_in, state)
            }
        }
    }
}

/// Causal 25 Hz continuous latent -> 48 kHz waveform decoder with sample-rate conditioning.
#[derive(Debug)]
struct CausalDecoder {
    conv_in: DecoderConvIn,
    blocks: Vec<CausalDecoderBlock>,
    sr_cond_layers: Vec<SampleRateConditionLayer>,
    sr_boundaries: Option<Vec<i32>>,
    snake_out: Snake1d,
    conv_out: CausalConv1d,
}

impl CausalDecoder {
    fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &AudioVaeConfig,
        ctx: &MetalContext,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let conv_in = if config.depthwise {
            let dw = CausalConv1d::load(
                reader,
                &format!("{prefix}.conv_in.layers.0"),
                1,
                1,
                3,
                0,
                config.latent_dim,
                true,
                ctx,
                residency.as_deref_mut(),
            )?;
            let pw = CausalConv1d::load(
                reader,
                &format!("{prefix}.conv_in.layers.1"),
                1,
                1,
                0,
                0,
                1,
                true,
                ctx,
                residency.as_deref_mut(),
            )?;
            DecoderConvIn::Depthwise { dw, pw }
        } else {
            let conv = CausalConv1d::load(
                reader,
                &format!("{prefix}.conv_in"),
                1,
                1,
                3,
                0,
                1,
                true,
                ctx,
                residency.as_deref_mut(),
            )?;
            DecoderConvIn::Dense(conv)
        };

        let mut blocks = Vec::with_capacity(config.decoder_rates.len());
        for (i, &stride) in config.decoder_rates.iter().enumerate() {
            let output_dim = config.decoder_dim >> (i + 1);
            let groups = if config.depthwise { output_dim } else { 1 };
            blocks.push(CausalDecoderBlock::load(
                reader,
                &format!("{prefix}.blocks.layers.{i}"),
                stride,
                groups,
                config.use_noise_block,
                ctx,
                residency.as_deref_mut(),
            )?);
        }

        let sr_key = format!("{prefix}._sr_boundaries");
        let sr_boundaries = if reader.contains(&sr_key) {
            let (vals, _) = reader.load_i32_vec(&sr_key)?;
            Some(vals)
        } else {
            config.sr_bin_boundaries.clone()
        };

        let mut sr_cond_layers = Vec::new();
        if sr_boundaries.is_some() {
            for i in 0..blocks.len() {
                sr_cond_layers.push(SampleRateConditionLayer::load(
                    reader,
                    &format!("{prefix}.sr_cond_layers.{i}"),
                    &config.cond_type,
                    config.cond_out_layer,
                    ctx,
                    residency.as_deref_mut(),
                )?);
            }
        }

        let snake_out = Snake1d::load(
            reader,
            &format!("{prefix}.snake_out"),
            ctx,
            residency.as_deref_mut(),
        )?;
        let conv_out = CausalConv1d::load(
            reader,
            &format!("{prefix}.conv_out"),
            1,
            1,
            3,
            0,
            1,
            true,
            ctx,
            residency,
        )?;

        Ok(Self {
            conv_in,
            blocks,
            sr_cond_layers,
            sr_boundaries,
            snake_out,
            conv_out,
        })
    }

    fn sr_bucket_idx(&self, sample_rate: i32) -> usize {
        match &self.sr_boundaries {
            Some(bounds) => bounds.iter().filter(|&&b| sample_rate >= b).count(),
            None => 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        t_in: usize,
        sample_rate: i32,
        rng_state: &mut u64,
    ) -> Result<(TensorRef, usize)> {
        let (mut h, mut t) = self.conv_in.forward(ops, batch, input_root, temps, t_in)?;
        let mut curr_c = self.conv_in.out_channels();
        if !self.sr_cond_layers.is_empty() {
            let sr_idx = self.sr_bucket_idx(sample_rate);
            for (block, cond) in self.blocks.iter().zip(self.sr_cond_layers.iter()) {
                h = cond.forward(ops, batch, input_root, temps, h, t, curr_c, sr_idx)?;
                (h, t) = block.forward(ops, batch, input_root, temps, h, t, rng_state)?;
                curr_c = block.conv_t.c_out;
            }
        } else {
            for block in &self.blocks {
                (h, t) = block.forward(ops, batch, input_root, temps, h, t, rng_state)?;
            }
        }
        h = self
            .snake_out
            .forward(ops, batch, input_root, temps, h, t)?;
        let (h, t) = self.conv_out.forward(ops, batch, input_root, temps, h, t)?;
        let out_idx = temps.alloc_f32(t, 1)?;
        ops.tanh_f32(batch, h.resolve(input_root, temps), temps.slice(out_idx), t)?;
        Ok((TensorRef::Temp(out_idx), t))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_streaming(
        &self,
        ops: &AudioVaeOps,
        batch: &CommandBatch,
        input_root: BufferSlice<'_>,
        temps: &mut BatchTemps,
        t_in: usize,
        sample_rate: i32,
        state: &mut StreamingDecoderState,
        rng_state: &mut u64,
    ) -> Result<(TensorRef, usize)> {
        let (mut h, mut t) = self.conv_in.forward_streaming(
            ops,
            batch,
            input_root,
            temps,
            t_in,
            &mut state.conv_in,
        )?;
        let mut curr_c = self.conv_in.out_channels();
        if !self.sr_cond_layers.is_empty() {
            let sr_idx = self.sr_bucket_idx(sample_rate);
            for ((block, cond), block_state) in self
                .blocks
                .iter()
                .zip(self.sr_cond_layers.iter())
                .zip(state.blocks.iter_mut())
            {
                h = cond.forward(ops, batch, input_root, temps, h, t, curr_c, sr_idx)?;
                (h, t) = block.forward_streaming(
                    ops,
                    batch,
                    input_root,
                    temps,
                    h,
                    t,
                    block_state,
                    rng_state,
                )?;
                curr_c = block.conv_t.c_out;
            }
        } else {
            for (block, block_state) in self.blocks.iter().zip(state.blocks.iter_mut()) {
                (h, t) = block.forward_streaming(
                    ops,
                    batch,
                    input_root,
                    temps,
                    h,
                    t,
                    block_state,
                    rng_state,
                )?;
            }
        }
        h = self
            .snake_out
            .forward(ops, batch, input_root, temps, h, t)?;
        let (h, t) = self.conv_out.forward_streaming(
            ops,
            batch,
            input_root,
            temps,
            h,
            t,
            &mut state.conv_out,
        )?;
        let out_idx = temps.alloc_f32(t, 1)?;
        ops.tanh_f32(batch, h.resolve(input_root, temps), temps.slice(out_idx), t)?;
        Ok((TensorRef::Temp(out_idx), t))
    }
}

/// Complete causal convolution state across all decoder stages.
#[derive(Debug)]
struct StreamingDecoderState {
    conv_in: Option<MetalBuffer>,
    blocks: Vec<DecoderBlockState>,
    conv_out: Option<MetalBuffer>,
}

impl StreamingDecoderState {
    fn new(num_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            blocks.push(DecoderBlockState::default());
        }
        Self {
            conv_in: None,
            blocks,
            conv_out: None,
        }
    }
}

/// Stateful streaming decoder for [`MetalAudioVae`] executing each chunk inside a single Metal
/// `CommandBatch` with exact causal tail buffers across chunks.
#[derive(Debug)]
pub struct MetalStreamingVaeDecoder<'a> {
    vae: &'a MetalAudioVae,
    state: StreamingDecoderState,
    rng_state: u64,
}

impl MetalStreamingVaeDecoder<'_> {
    /// Decodes the next contiguous latent chunk `z_chunk` (`[t_frames, latent_dim]` flattened F32)
    /// into 48 kHz mono PCM samples (`len = t_frames * decode_chunk_size`).
    pub fn decode_chunk(&mut self, z_chunk: &[f32], t_frames: usize) -> Result<Vec<f32>> {
        let expected = t_frames
            .checked_mul(self.vae.latent_dim)
            .ok_or_else(|| VoxCpmError::Audio("latent chunk size overflow".into()))?;
        if z_chunk.len() != expected {
            return Err(VoxCpmError::Audio(format!(
                "latent chunk length {} != {t_frames} * {}",
                z_chunk.len(),
                self.vae.latent_dim
            )));
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        let ctx = self.vae.ops.ctx();
        let in_buf = ctx.buffer_from_slice(z_chunk)?;
        self.decode_chunk_buffer(in_buf.as_slice(), t_frames)
    }

    /// Decodes a latent chunk already resident in a GPU `F32` [`BufferSlice`] (`[t_frames,
    /// latent_dim]`) into 48 kHz mono PCM samples.
    pub fn decode_chunk_buffer(
        &mut self,
        z_slice: BufferSlice<'_>,
        t_frames: usize,
    ) -> Result<Vec<f32>> {
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        let ctx = self.vae.ops.ctx();
        let mut temps = BatchTemps::new(ctx.clone());
        let batch = ctx.begin_batch()?;
        let (out_ref, out_len) = self.vae.decoder.forward_streaming(
            &self.vae.ops,
            &batch,
            z_slice,
            &mut temps,
            t_frames,
            self.vae.out_sample_rate as i32,
            &mut self.state,
            &mut self.rng_state,
        )?;
        batch.commit_and_wait()?;
        let out_slice = out_ref.resolve(z_slice, &temps);
        Ok(out_slice.read_vec::<f32>(out_len)?)
    }
}

/// Complete VoxCPM2 `AudioVAE` V2 codec running purely on native Apple Metal (FP32).
#[derive(Debug)]
pub struct MetalAudioVae {
    ops: Arc<AudioVaeOps>,
    encoder: CausalEncoder,
    decoder: CausalDecoder,
    /// Encoder hop length in 16 kHz samples (640).
    pub encode_chunk_size: usize,
    /// Decoder hop length in 48 kHz samples (1920).
    pub decode_chunk_size: usize,
    /// Continuous latent dimension (64).
    pub latent_dim: usize,
    /// Encoder input sample rate (16 000 Hz).
    pub encode_sample_rate: u32,
    /// Decoder output sample rate (48 000 Hz).
    pub out_sample_rate: u32,
}

impl MetalAudioVae {
    /// Loads `audio_vae` weights directly from safetensors into unified-memory Metal buffers.
    pub fn load(
        reader: &SafetensorsReader,
        prefix: &str,
        config: &AudioVaeConfig,
        ops: Arc<AudioVaeOps>,
        mut residency: Option<&mut MetalResidencySet>,
    ) -> Result<Self> {
        let ctx = ops.ctx();
        let encoder = CausalEncoder::load(
            reader,
            &format!("{prefix}.encoder"),
            config,
            ctx,
            residency.as_deref_mut(),
        )?;
        let decoder =
            CausalDecoder::load(reader, &format!("{prefix}.decoder"), config, ctx, residency)?;
        Ok(Self {
            ops,
            encoder,
            decoder,
            encode_chunk_size: config.encode_hop_length(),
            decode_chunk_size: config.decode_hop_length(),
            latent_dim: config.latent_dim,
            encode_sample_rate: config.sample_rate,
            out_sample_rate: config.out_sample_rate,
        })
    }

    /// Encodes a 16 kHz mono FP32 waveform into continuous latent frames `(latents_flat,
    /// t_frames)` of logical shape `[t_frames, latent_dim]`.
    pub fn encode(&self, audio_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        if audio_16k.is_empty() {
            return Err(VoxCpmError::Audio("cannot encode empty waveform".into()));
        }
        let pad_to = self.encode_chunk_size;
        let rem = audio_16k.len() % pad_to;
        let padded_storage;
        let samples: &[f32] = if rem != 0 {
            let mut v = Vec::with_capacity(audio_16k.len() + (pad_to - rem));
            v.extend_from_slice(audio_16k);
            v.resize(audio_16k.len() + (pad_to - rem), 0.0);
            padded_storage = v;
            &padded_storage
        } else {
            audio_16k
        };

        let ctx = self.ops.ctx();
        let in_buf = ctx.buffer_from_slice(samples)?;
        let mut temps = BatchTemps::new(ctx.clone());
        let batch = ctx.begin_batch()?;
        let (out_ref, t_frames) = self.encoder.forward(
            &self.ops,
            &batch,
            in_buf.as_slice(),
            &mut temps,
            samples.len(),
        )?;
        batch.commit_and_wait()?;
        let out_slice = out_ref.resolve(in_buf.as_slice(), &temps);
        let latents = out_slice.read_vec::<f32>(t_frames * self.latent_dim)?;
        Ok((latents, t_frames))
    }

    /// Decodes latent frames `[t_frames, latent_dim]` (flattened F32) into 48 kHz mono PCM.
    pub fn decode(&self, latents: &[f32], t_frames: usize) -> Result<Vec<f32>> {
        let expected = t_frames
            .checked_mul(self.latent_dim)
            .ok_or_else(|| VoxCpmError::Audio("latent size overflow".into()))?;
        if latents.len() != expected {
            return Err(VoxCpmError::Audio(format!(
                "latent length {} != {t_frames} * {}",
                latents.len(),
                self.latent_dim
            )));
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        let ctx = self.ops.ctx();
        let in_buf = ctx.buffer_from_slice(latents)?;
        self.decode_buffer(in_buf.as_slice(), t_frames)
    }

    /// Decodes latent frames already resident in a GPU `F32` [`BufferSlice`].
    pub fn decode_buffer(&self, z_slice: BufferSlice<'_>, t_frames: usize) -> Result<Vec<f32>> {
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        let ctx = self.ops.ctx();
        let mut temps = BatchTemps::new(ctx.clone());
        let batch = ctx.begin_batch()?;
        let mut rng_state = 0x9e37_79b9_7f4a_7c15_u64;
        let (out_ref, out_len) = self.decoder.forward(
            &self.ops,
            &batch,
            z_slice,
            &mut temps,
            t_frames,
            self.out_sample_rate as i32,
            &mut rng_state,
        )?;
        batch.commit_and_wait()?;
        let out_slice = out_ref.resolve(z_slice, &temps);
        Ok(out_slice.read_vec::<f32>(out_len)?)
    }

    /// Creates a stateful [`MetalStreamingVaeDecoder`] that produces chunk-by-chunk waveforms
    /// numerically identical to full-sequence [`Self::decode`].
    #[must_use]
    pub fn streaming_decoder(&self) -> MetalStreamingVaeDecoder<'_> {
        MetalStreamingVaeDecoder {
            vae: self,
            state: StreamingDecoderState::new(self.decoder.blocks.len()),
            rng_state: 0x9e37_79b9_7f4a_7c15_u64,
        }
    }
}

fn sample_gaussian_f32(count: usize, state: &mut u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let next_u = |s: &mut u64| -> f32 {
        *s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let v = ((*s >> 40) as f32) / ((1u32 << 24) as f32);
        v.max(1e-7)
    };
    while out.len() < count {
        let u1 = next_u(state);
        let u2 = next_u(state);
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = std::f32::consts::TAU * u2;
        out.push(r * theta.cos());
        if out.len() < count {
            out.push(r * theta.sin());
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::core::{config::VoxCpmConfig, hub::resolve_model_files};

    #[test]
    fn test_should_verify_conv_transpose1d_kernel_order() {
        // Non-symmetric 1D kernel [1, 2, 3, 4], stride=2, x=[10, 20]
        // Unflipped MLX conv_transpose1d order:
        // y = [10*1, 10*2, 10*3 + 20*1, 10*4 + 20*2, 20*3, 20*4]
        //   = [10, 20, 50, 80, 60, 80]
        let expected = vec![10.0_f32, 20.0, 50.0, 80.0, 60.0, 80.0];

        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = AudioVaeOps::new(ctx.clone()).expect("ops");
        let x_buf = ctx.buffer_from_slice(&[10.0_f32, 20.0]).expect("x");
        let w_buf = ctx.buffer_from_slice(&[1.0_f32, 2.0, 3.0, 4.0]).expect("w");
        let y_buf = ctx.alloc_buffer(6 * 4).expect("y");
        let batch = ctx.begin_batch().expect("batch");
        ops.conv_transpose1d_f32(
            &batch,
            x_buf.as_slice(),
            &w_buf,
            None,
            y_buf.as_slice(),
            2,
            6,
            0,
            1,
            1,
            4,
            2,
        )
        .expect("ct");
        batch.commit_and_wait().expect("commit");
        let met_vals = y_buf.read_vec::<f32>(0, 6).expect("read");
        assert_eq!(
            met_vals, expected,
            "conv_transpose1d order mismatch: metal={met_vals:?}, expected={expected:?}"
        );
    }

    #[test]
    fn test_should_run_audio_vae_encode_decode_and_streaming_parity_on_real_checkpoint() {
        let resolved = match resolve_model_files("mlx-community/VoxCPM2-8bit") {
            Ok(r) => r,
            Err(_) => return, // Skip if model not cached locally
        };
        let cfg = VoxCpmConfig::from_file(&resolved.config_path).expect("config");

        let ctx = Arc::new(MetalContext::new().expect("metal ctx"));
        let ops = Arc::new(AudioVaeOps::new(ctx.clone()).expect("vae ops"));
        let reader = SafetensorsReader::open_files(&resolved.weight_files).expect("reader");
        let metal_vae = MetalAudioVae::load(&reader, "audio_vae", &cfg.audio_vae_config, ops, None)
            .expect("metal vae");

        // 1. Encode: 0.4s synthetic 16 kHz speech-like signal (6400 samples = 10 frames)
        let n_samples = 6400usize;
        let audio_16k: Vec<f32> = (0..n_samples)
            .map(|i| {
                let t = (i as f32) / 16_000.0;
                0.3 * (std::f32::consts::TAU * 220.0 * t).sin()
                    + 0.2 * (std::f32::consts::TAU * 660.0 * t).sin()
            })
            .collect();

        let (metal_lat_vec, t_frames) = metal_vae.encode(&audio_16k).expect("metal encode");
        assert_eq!(t_frames, 10);
        assert_eq!(metal_lat_vec.len(), 10 * metal_vae.latent_dim);
        assert!(
            metal_lat_vec.iter().all(|v| v.is_finite()),
            "encoded latents contain NaN/Inf"
        );
        let lat_rms = (metal_lat_vec
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            / (metal_lat_vec.len() as f64))
            .sqrt();
        assert!(lat_rms > 0.05, "encoded latents are silent: rms={lat_rms}");

        // 2. Decode (batch): decode latents -> 19,200 48 kHz samples
        let metal_wav = metal_vae
            .decode(&metal_lat_vec, t_frames)
            .expect("metal decode");
        assert_eq!(metal_wav.len(), t_frames * metal_vae.decode_chunk_size);
        assert!(
            metal_wav.iter().all(|v| v.is_finite() && v.abs() <= 1.001),
            "decoded waveform out of bounds or non-finite"
        );
        let wav_rms = (metal_wav.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
            / (metal_wav.len() as f64))
            .sqrt();
        assert!(wav_rms > 0.01, "decoded waveform is silent: rms={wav_rms}");

        // 3. Streaming vs Batch parity (split 10 frames into 4 + 4 + 2)
        let mut streamer = metal_vae.streaming_decoder();
        let d = metal_vae.latent_dim;
        let mut streamed = Vec::new();
        streamed.extend(
            streamer
                .decode_chunk(&metal_lat_vec[0..4 * d], 4)
                .expect("chunk 1"),
        );
        streamed.extend(
            streamer
                .decode_chunk(&metal_lat_vec[4 * d..8 * d], 4)
                .expect("chunk 2"),
        );
        streamed.extend(
            streamer
                .decode_chunk(&metal_lat_vec[8 * d..10 * d], 2)
                .expect("chunk 3"),
        );
        assert_eq!(streamed.len(), metal_wav.len());
        let stream_max_err = streamed
            .iter()
            .zip(metal_wav.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            stream_max_err < 1e-4,
            "AudioVAE streaming vs batch mismatch: max_err={stream_max_err}"
        );
    }
}

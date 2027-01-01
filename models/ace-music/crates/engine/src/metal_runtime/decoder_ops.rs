//! Safe Metal dispatch wrappers for EAR-VAE2 `SpecDecoder` kernels (`clade:DES-438`).

use crate::metal_runtime::{
    MetalError, MetalResult,
    context::{BufferSlice, CommandBatch, MetalContext},
};

fn checked_u32(val: usize, name: &str) -> MetalResult<u32> {
    u32::try_from(val).map_err(|_| MetalError::Shape(format!("{name}={val} exceeds u32::MAX")))
}

fn check_aligned(
    slice: BufferSlice<'_>,
    min_bytes: usize,
    align: usize,
    name: &str,
) -> MetalResult<()> {
    if !slice.offset().is_multiple_of(align) {
        return Err(MetalError::Shape(format!(
            "{name} offset {} is not {align}-byte aligned",
            slice.offset()
        )));
    }
    if slice.byte_len() < min_bytes {
        return Err(MetalError::Shape(format!(
            "{name} buffer too small: have {}B, need {min_bytes}B",
            slice.byte_len()
        )));
    }
    Ok(())
}

/// Dispatches 1D `SnakeBeta` activation in FP32 (`x + inv_beta * sin(x * alpha)^2`).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_snake_beta_1d_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    alpha: BufferSlice<'_>,
    inv_beta: BufferSlice<'_>,
    output: BufferSlice<'_>,
    seq_len: usize,
    channels: usize,
) -> MetalResult<()> {
    if seq_len == 0 || channels == 0 {
        return Ok(());
    }
    let bytes = seq_len.saturating_mul(channels).saturating_mul(4);
    check_aligned(input, bytes, 4, "input")?;
    check_aligned(output, bytes, 4, "output")?;
    check_aligned(alpha, channels.saturating_mul(4), 4, "alpha")?;
    check_aligned(inv_beta, channels.saturating_mul(4), 4, "inv_beta")?;

    let pso = ctx.pipeline("snake_beta_1d_f32")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let c_u32 = checked_u32(channels, "channels")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, alpha);
    batch.set_slice(2, inv_beta);
    batch.set_slice(3, output);
    batch.set_bytes(4, &s_u32);
    batch.set_bytes(5, &c_u32);
    batch.dispatch_threads((channels, seq_len, 1), (channels.min(256), 1, 1));
    Ok(())
}

/// Dispatches 1D pointwise Conv1d (`k = 1`, FP32).
///
/// # Errors
/// Returns [`MetalError`] if dimensions or buffers are invalid.
#[allow(clippy::too_many_arguments)]
pub fn encode_conv1d_k1_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    bias: Option<BufferSlice<'_>>,
    output: BufferSlice<'_>,
    seq_len: usize,
    c_in: usize,
    c_out: usize,
) -> MetalResult<()> {
    if seq_len == 0 || c_out == 0 {
        return Ok(());
    }
    if c_in == 0 {
        return Err(MetalError::Shape("conv1d c_in must be non-zero".to_owned()));
    }
    check_aligned(
        input,
        seq_len.saturating_mul(c_in).saturating_mul(4),
        4,
        "input",
    )?;
    check_aligned(
        weight,
        c_out.saturating_mul(c_in).saturating_mul(4),
        4,
        "weight",
    )?;
    check_aligned(
        output,
        seq_len.saturating_mul(c_out).saturating_mul(4),
        4,
        "output",
    )?;
    if let Some(b) = bias {
        check_aligned(b, c_out.saturating_mul(4), 4, "bias")?;
    }

    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let cin_u32 = checked_u32(c_in, "c_in")?;
    let cout_u32 = checked_u32(c_out, "c_out")?;
    let has_bias: u32 = u32::from(bias.is_some());
    let shared = ctx.shared_slices();
    let bias_slice = bias.unwrap_or_else(|| shared.dummy_f32.as_slice());

    if seq_len == 1 {
        batch.set_pipeline(&shared.f32_gemv);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, output);
        batch.set_bytes(4, &cin_u32);
        batch.set_bytes(5, &cout_u32);
        batch.set_bytes(6, &has_bias);
        batch.dispatch_threadgroups((c_out.div_ceil(4), 1, 1), (128, 1, 1));
        return Ok(());
    }

    if ctx.supports_nax()
        && seq_len >= 32
        && c_out >= 32
        && let Some(nax) = &shared.f32_gemm_nax
    {
        batch.set_pipeline(nax);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, output);
        batch.set_bytes(4, &s_u32);
        batch.set_bytes(5, &cin_u32);
        batch.set_bytes(6, &cout_u32);
        batch.set_bytes(7, &has_bias);
        batch.dispatch_threadgroups((c_out.div_ceil(64), seq_len.div_ceil(64), 1), (128, 1, 1));
        return Ok(());
    }

    batch.set_pipeline(&shared.f32_gemm);
    batch.set_slice(0, input);
    batch.set_slice(1, weight);
    batch.set_slice(2, bias_slice);
    batch.set_slice(3, output);
    batch.set_bytes(4, &s_u32);
    batch.set_bytes(5, &cin_u32);
    batch.set_bytes(6, &cout_u32);
    batch.set_bytes(7, &has_bias);
    batch.dispatch_threadgroups((c_out.div_ceil(32), seq_len.div_ceil(32), 1), (128, 1, 1));
    Ok(())
}

/// Dispatches elementwise FP32 add `output = a + b` (safe in-place).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_add_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    a: BufferSlice<'_>,
    b: BufferSlice<'_>,
    output: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AddScaledParams {
        count: u32,
        alpha: f32,
        beta: f32,
    }

    if count == 0 {
        return Ok(());
    }
    let bytes = count.saturating_mul(4);
    check_aligned(a, bytes, 4, "a")?;
    check_aligned(b, bytes, 4, "b")?;
    check_aligned(output, bytes, 4, "output")?;

    let params = AddScaledParams {
        count: checked_u32(count, "count")?,
        alpha: 1.0,
        beta: 1.0,
    };
    batch.set_pipeline(&ctx.shared_slices().add_scaled_f32);
    batch.set_slice(0, a);
    batch.set_slice(1, b);
    batch.set_slice(2, output);
    batch.set_bytes(3, &params);
    batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    Ok(())
}

/// Converts FP32 buffer to FP16 (`half`).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_f32_to_f16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    dst: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    if count == 0 {
        return Ok(());
    }
    check_aligned(src, count.saturating_mul(4), 4, "src")?;
    check_aligned(dst, count.saturating_mul(2), 2, "dst")?;

    let pso = ctx.pipeline("f32_to_f16")?;
    let c_u32 = checked_u32(count, "count")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, dst);
    batch.set_bytes(2, &c_u32);
    batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    Ok(())
}

/// Transposes EAR-VAE2 1D bottleneck FP32 output `[T, C, F]` into 2D NHWC FP16 `[T, F, C]`
/// (`clade:RES-186` §5.1).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_bottleneck_to_nhwc_f16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src_f32: BufferSlice<'_>,
    dst_f16: BufferSlice<'_>,
    time_len: usize,
    channels: usize,
    freq_bins: usize,
) -> MetalResult<()> {
    let elems = time_len.saturating_mul(channels).saturating_mul(freq_bins);
    if elems == 0 {
        return Ok(());
    }
    check_aligned(src_f32, elems.saturating_mul(4), 4, "src_f32")?;
    check_aligned(dst_f16, elems.saturating_mul(2), 2, "dst_f16")?;

    let pso = ctx.pipeline("bottleneck_to_nhwc_f16")?;
    let t_u32 = checked_u32(time_len, "time_len")?;
    let c_u32 = checked_u32(channels, "channels")?;
    let f_u32 = checked_u32(freq_bins, "freq_bins")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, src_f32);
    batch.set_slice(1, dst_f16);
    batch.set_bytes(2, &t_u32);
    batch.set_bytes(3, &c_u32);
    batch.set_bytes(4, &f_u32);
    batch.dispatch_threads(
        (channels, freq_bins, time_len),
        (channels.min(32), freq_bins.min(8), 1),
    );
    Ok(())
}

/// Converts FP16 (`half`) buffer to FP32.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_f16_to_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    dst: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    if count == 0 {
        return Ok(());
    }
    check_aligned(src, count.saturating_mul(2), 2, "src")?;
    check_aligned(dst, count.saturating_mul(4), 4, "dst")?;

    let pso = ctx.pipeline("f16_to_f32")?;
    let c_u32 = checked_u32(count, "count")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, dst);
    batch.set_bytes(2, &c_u32);
    batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    Ok(())
}

/// Dispatches 2D per-frequency `SnakeBeta` activation on NHWC `[time_len, freq_bins, channels]`
/// (FP16).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_snake_beta_2d_f16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    alpha_f32: BufferSlice<'_>,
    inv_beta_f32: BufferSlice<'_>,
    output: BufferSlice<'_>,
    time_len: usize,
    freq_bins: usize,
    channels: usize,
) -> MetalResult<()> {
    if time_len == 0 || freq_bins == 0 || channels == 0 {
        return Ok(());
    }
    let bytes = time_len
        .saturating_mul(freq_bins)
        .saturating_mul(channels)
        .saturating_mul(2);
    check_aligned(input, bytes, 2, "input")?;
    check_aligned(output, bytes, 2, "output")?;
    check_aligned(alpha_f32, freq_bins.saturating_mul(4), 4, "alpha_f32")?;
    check_aligned(inv_beta_f32, freq_bins.saturating_mul(4), 4, "inv_beta_f32")?;

    let t_u32 = checked_u32(time_len, "time_len")?;
    let f_u32 = checked_u32(freq_bins, "freq_bins")?;
    let c_u32 = checked_u32(channels, "channels")?;

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    if channels.is_multiple_of(4)
        && input.offset().is_multiple_of(8)
        && output.offset().is_multiple_of(8)
    {
        let c4 = channels / 4;
        let pso = ctx.pipeline("snake_beta_2d_vec4_f16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, alpha_f32);
        batch.set_slice(2, inv_beta_f32);
        batch.set_slice(3, output);
        batch.set_bytes(4, &t_u32);
        batch.set_bytes(5, &f_u32);
        batch.set_bytes(6, &c_u32);
        batch.dispatch_threads((c4, freq_bins, time_len), (c4.min(32), freq_bins.min(8), 1));
        return Ok(());
    }

    let pso = ctx.pipeline("snake_beta_2d_f16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, alpha_f32);
    batch.set_slice(2, inv_beta_f32);
    batch.set_slice(3, output);
    batch.set_bytes(4, &t_u32);
    batch.set_bytes(5, &f_u32);
    batch.set_bytes(6, &c_u32);
    batch.dispatch_threads(
        (channels, freq_bins, time_len),
        (channels.min(32), freq_bins.min(8), 1),
    );
    Ok(())
}

/// Parameters for [`encode_conv2d_direct_f16`].
#[derive(Debug, Clone, Copy)]
pub struct Conv2dParams {
    /// Time dimension `T`.
    pub time_len: usize,
    /// Frequency dimension `F`.
    pub freq_bins: usize,
    /// Input channels `C_in`.
    pub c_in: usize,
    /// Output channels `C_out`.
    pub c_out: usize,
    /// Kernel height (time).
    pub k_t: usize,
    /// Kernel width (frequency).
    pub k_f: usize,
    /// Symmetric padding along time.
    pub pad_t: usize,
    /// Symmetric padding along frequency.
    pub pad_f: usize,
}

/// Dispatches direct stride-1 2D convolution in NHWC layout (FP16 I/O, FP32 accumulate).
///
/// # Errors
/// Returns [`MetalError`] if dimensions or buffers are invalid.
pub fn encode_conv2d_direct_f16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    bias_f32: Option<BufferSlice<'_>>,
    output: BufferSlice<'_>,
    params: Conv2dParams,
) -> MetalResult<()> {
    if params.time_len == 0 || params.freq_bins == 0 || params.c_out == 0 {
        return Ok(());
    }
    if params.c_in == 0 || params.k_t == 0 || params.k_f == 0 {
        return Err(MetalError::Shape(
            "conv2d c_in/k_t/k_f must be non-zero".to_owned(),
        ));
    }
    let in_bytes = params
        .time_len
        .saturating_mul(params.freq_bins)
        .saturating_mul(params.c_in)
        .saturating_mul(2);
    let out_bytes = params
        .time_len
        .saturating_mul(params.freq_bins)
        .saturating_mul(params.c_out)
        .saturating_mul(2);
    let w_bytes = params
        .c_out
        .saturating_mul(params.k_t)
        .saturating_mul(params.k_f)
        .saturating_mul(params.c_in)
        .saturating_mul(2);
    check_aligned(input, in_bytes, 2, "input")?;
    check_aligned(weight, w_bytes, 2, "weight")?;
    check_aligned(output, out_bytes, 2, "output")?;
    if let Some(b) = bias_f32 {
        check_aligned(b, params.c_out.saturating_mul(4), 4, "bias_f32")?;
    }

    let time_u32 = checked_u32(params.time_len, "time_len")?;
    let freq_u32 = checked_u32(params.freq_bins, "freq_bins")?;
    let cin_u32 = checked_u32(params.c_in, "c_in")?;
    let cout_u32 = checked_u32(params.c_out, "c_out")?;
    let kernel_time = checked_u32(params.k_t, "k_t")?;
    let kernel_freq = checked_u32(params.k_f, "k_f")?;
    let pad_time = checked_u32(params.pad_t, "pad_t")?;
    let pad_freq = checked_u32(params.pad_f, "pad_f")?;
    let has_bias: u32 = u32::from(bias_f32.is_some());
    let bias_slice = bias_f32.unwrap_or(input);
    let m_dim = params.time_len.saturating_mul(params.freq_bins);

    // High-throughput Implicit-GEMM / NAX / Tensor Core fast path when channel dims are large
    // enough
    if params.c_in >= 32 && params.c_out >= 32 && params.c_in.is_multiple_of(4) {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        {
            if ctx.supports_nax() {
                if params.k_t == 1 && params.k_f == 1 && params.pad_t == 0 && params.pad_f == 0 {
                    let pso = ctx.pipeline("conv2d_k1_nax_f16")?;
                    let m_u32 = checked_u32(m_dim, "m_dim")?;
                    batch.set_pipeline(&pso);
                    batch.set_slice(0, input);
                    batch.set_slice(1, weight);
                    batch.set_slice(2, bias_slice);
                    batch.set_slice(3, output);
                    batch.set_bytes(4, &m_u32);
                    batch.set_bytes(5, &cin_u32);
                    batch.set_bytes(6, &cout_u32);
                    batch.set_bytes(7, &has_bias);
                    batch.dispatch_threadgroups(
                        (params.c_out.div_ceil(64), m_dim.div_ceil(64), 1),
                        (128, 1, 1),
                    );
                    return Ok(());
                }
                let pso = ctx.pipeline("conv2d_im2col_nax_64_f16")?;
                batch.set_pipeline(&pso);
                batch.set_slice(0, input);
                batch.set_slice(1, weight);
                batch.set_slice(2, bias_slice);
                batch.set_slice(3, output);
                batch.set_bytes(4, &time_u32);
                batch.set_bytes(5, &freq_u32);
                batch.set_bytes(6, &cin_u32);
                batch.set_bytes(7, &cout_u32);
                batch.set_bytes(8, &kernel_time);
                batch.set_bytes(9, &kernel_freq);
                batch.set_bytes(10, &pad_time);
                batch.set_bytes(11, &pad_freq);
                batch.set_bytes(12, &has_bias);
                batch.dispatch_threadgroups(
                    (params.c_out.div_ceil(64), m_dim.div_ceil(64), 1),
                    (128, 1, 1),
                );
                return Ok(());
            }
            let pso = ctx.pipeline("conv2d_im2col_m3_f16")?;
            batch.set_pipeline(&pso);
            batch.set_slice(0, input);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, output);
            batch.set_bytes(4, &time_u32);
            batch.set_bytes(5, &freq_u32);
            batch.set_bytes(6, &cin_u32);
            batch.set_bytes(7, &cout_u32);
            batch.set_bytes(8, &kernel_time);
            batch.set_bytes(9, &kernel_freq);
            batch.set_bytes(10, &pad_time);
            batch.set_bytes(11, &pad_freq);
            batch.set_bytes(12, &has_bias);
            batch.dispatch_threadgroups(
                (params.c_out.div_ceil(32), m_dim.div_ceil(32), 1),
                (128, 1, 1),
            );
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            let pso = ctx.pipeline("conv2d_im2col_tc_f16")?;
            batch.set_pipeline(&pso);
            batch.set_slice(0, input);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, output);
            batch.set_bytes(4, &time_u32);
            batch.set_bytes(5, &freq_u32);
            batch.set_bytes(6, &cin_u32);
            batch.set_bytes(7, &cout_u32);
            batch.set_bytes(8, &kernel_time);
            batch.set_bytes(9, &kernel_freq);
            batch.set_bytes(10, &pad_time);
            batch.set_bytes(11, &pad_freq);
            batch.set_bytes(12, &has_bias);
            batch.dispatch_threadgroups(
                (params.c_out.div_ceil(64), m_dim.div_ceil(32), 1),
                (128, 1, 1),
            );
            return Ok(());
        }
    }

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    if params.c_out == 2
        && params.c_in >= 4
        && params.c_in <= 256
        && params.c_in.is_multiple_of(4)
        && input.offset().is_multiple_of(8)
        && weight.offset().is_multiple_of(8)
    {
        let pso = ctx.pipeline("conv2d_output2_f16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, output);
        batch.set_bytes(4, &time_u32);
        batch.set_bytes(5, &freq_u32);
        batch.set_bytes(6, &cin_u32);
        batch.set_bytes(7, &kernel_time);
        batch.set_bytes(8, &kernel_freq);
        batch.set_bytes(9, &pad_time);
        batch.set_bytes(10, &pad_freq);
        batch.set_bytes(11, &has_bias);
        batch.dispatch_threadgroups(
            (
                params.freq_bins.div_ceil(32),
                params.time_len.div_ceil(4),
                1,
            ),
            (32, 4, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("conv2d_direct_f16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, weight);
    batch.set_slice(2, bias_slice);
    batch.set_slice(3, output);
    batch.set_bytes(4, &time_u32);
    batch.set_bytes(5, &freq_u32);
    batch.set_bytes(6, &cin_u32);
    batch.set_bytes(7, &cout_u32);
    batch.set_bytes(8, &kernel_time);
    batch.set_bytes(9, &kernel_freq);
    batch.set_bytes(10, &pad_time);
    batch.set_bytes(11, &pad_freq);
    batch.set_bytes(12, &has_bias);
    batch.dispatch_threads(
        (params.c_out, params.freq_bins, params.time_len),
        (params.c_out.min(32), params.freq_bins.min(8), 1),
    );
    Ok(())
}

/// Parameters for [`encode_conv_transpose2d_phase_f16`].
#[derive(Debug, Clone, Copy)]
pub struct ConvTranspose2dParams {
    /// Input time frames `in_t`.
    pub in_t: usize,
    /// Input frequency bins `in_f`.
    pub in_f: usize,
    /// Input channels `C_in`.
    pub c_in: usize,
    /// Output channels `C_out`.
    pub c_out: usize,
    /// Kernel size along time.
    pub k_t: usize,
    /// Kernel size along frequency.
    pub k_f: usize,
    /// Upsampling stride along time (`1` or `2`).
    pub stride_t: usize,
    /// Upsampling stride along frequency (`1`, `2`, or `4`).
    pub stride_f: usize,
    /// Padding along time.
    pub pad_t: usize,
    /// Padding along frequency.
    pub pad_f: usize,
}

/// Dispatches phase-grouped 2D transposed convolution with optional fused nearest-upsample
/// shortcut addition (`clade:RES-186` §6.2).
///
/// # Errors
/// Returns [`MetalError`] if dimensions or buffers are invalid.
#[allow(clippy::too_many_arguments)]
pub fn encode_conv_transpose2d_phase_f16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    bias_f32: Option<BufferSlice<'_>>,
    shortcut: Option<BufferSlice<'_>>,
    output: BufferSlice<'_>,
    params: ConvTranspose2dParams,
) -> MetalResult<()> {
    if params.in_t == 0 || params.in_f == 0 || params.c_out == 0 {
        return Ok(());
    }
    if params.c_in == 0
        || params.k_t == 0
        || params.k_f == 0
        || params.stride_t == 0
        || params.stride_f == 0
    {
        return Err(MetalError::Shape(
            "conv_transpose2d c_in/kernel/stride must be non-zero".to_owned(),
        ));
    }
    let out_t = params.in_t.saturating_mul(params.stride_t);
    let out_f = params.in_f.saturating_mul(params.stride_f);
    check_aligned(
        input,
        params
            .in_t
            .saturating_mul(params.in_f)
            .saturating_mul(params.c_in)
            .saturating_mul(2),
        2,
        "input",
    )?;
    check_aligned(
        weight,
        params
            .c_out
            .saturating_mul(params.k_t)
            .saturating_mul(params.k_f)
            .saturating_mul(params.c_in)
            .saturating_mul(2),
        2,
        "weight",
    )?;
    check_aligned(
        output,
        out_t
            .saturating_mul(out_f)
            .saturating_mul(params.c_out)
            .saturating_mul(2),
        2,
        "output",
    )?;
    if let Some(b) = bias_f32 {
        check_aligned(b, params.c_out.saturating_mul(4), 4, "bias_f32")?;
    }
    if let Some(sc) = shortcut {
        check_aligned(
            sc,
            params
                .in_t
                .saturating_mul(params.in_f)
                .saturating_mul(params.c_out)
                .saturating_mul(2),
            2,
            "shortcut",
        )?;
    }

    let in_time = checked_u32(params.in_t, "in_t")?;
    let in_freq = checked_u32(params.in_f, "in_f")?;
    let cin_u32 = checked_u32(params.c_in, "c_in")?;
    let cout_u32 = checked_u32(params.c_out, "c_out")?;
    let kernel_time = checked_u32(params.k_t, "k_t")?;
    let kernel_freq = checked_u32(params.k_f, "k_f")?;
    let stride_time = checked_u32(params.stride_t, "stride_t")?;
    let stride_freq = checked_u32(params.stride_f, "stride_f")?;
    let pad_time = checked_u32(params.pad_t, "pad_t")?;
    let pad_freq = checked_u32(params.pad_f, "pad_f")?;
    let has_bias: u32 = u32::from(bias_f32.is_some());
    let has_sc: u32 = u32::from(shortcut.is_some());
    let bias_slice = bias_f32.unwrap_or(input);
    let sc_slice = shortcut.unwrap_or(input);

    // Phase-grouped Implicit-GEMM on Metal 4 NAX / Metal 3 simdgroup / CUDA SM80 FP16 TC
    if params.c_in >= 32 && params.c_out >= 32 && params.c_in.is_multiple_of(4) {
        let in_spatial = params.in_t.saturating_mul(params.in_f);
        let num_phases = params.stride_t.saturating_mul(params.stride_f);
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let (pso, bm, bn) = if ctx.supports_nax() {
            (
                ctx.pipeline("conv_transpose2d_phase_nax_64_f16")?,
                64usize,
                64usize,
            )
        } else {
            (
                ctx.pipeline("conv_transpose2d_phase_m3_f16")?,
                32usize,
                32usize,
            )
        };
        #[cfg(feature = "cuda")]
        let (pso, bm, bn) = (
            ctx.pipeline("conv_transpose2d_phase_tc_f16")?,
            32usize,
            64usize,
        );

        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, sc_slice);
        batch.set_slice(4, output);
        batch.set_bytes(5, &in_time);
        batch.set_bytes(6, &in_freq);
        batch.set_bytes(7, &cin_u32);
        batch.set_bytes(8, &cout_u32);
        batch.set_bytes(9, &kernel_time);
        batch.set_bytes(10, &kernel_freq);
        batch.set_bytes(11, &stride_time);
        batch.set_bytes(12, &stride_freq);
        batch.set_bytes(13, &pad_time);
        batch.set_bytes(14, &pad_freq);
        batch.set_bytes(15, &has_bias);
        batch.set_bytes(16, &has_sc);
        batch.dispatch_threadgroups(
            (
                params.c_out.div_ceil(bn),
                in_spatial.div_ceil(bm),
                num_phases,
            ),
            (128, 1, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("conv_transpose2d_phase_f16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, weight);
    batch.set_slice(2, bias_slice);
    batch.set_slice(3, sc_slice);
    batch.set_slice(4, output);
    batch.set_bytes(5, &in_time);
    batch.set_bytes(6, &in_freq);
    batch.set_bytes(7, &cin_u32);
    batch.set_bytes(8, &cout_u32);
    batch.set_bytes(9, &kernel_time);
    batch.set_bytes(10, &kernel_freq);
    batch.set_bytes(11, &stride_time);
    batch.set_bytes(12, &stride_freq);
    batch.set_bytes(13, &pad_time);
    batch.set_bytes(14, &pad_freq);
    batch.set_bytes(15, &has_bias);
    batch.set_bytes(16, &has_sc);
    batch.dispatch_threads(
        (params.c_out, out_f, out_t),
        (params.c_out.min(32), out_f.min(8), 1),
    );
    Ok(())
}

/// Splits interleaved stereo `[T, F, 2 * split_ch]` NHWC FP16 into contiguous `left` and `right`
/// `[T, F, split_ch]` buffers on GPU (zero CPU roundtrip).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_split_stereo_nhwc_f16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    left_out: BufferSlice<'_>,
    right_out: BufferSlice<'_>,
    spatial_len: usize,
    split_ch: usize,
) -> MetalResult<()> {
    if spatial_len == 0 || split_ch == 0 {
        return Ok(());
    }
    let half_bytes = spatial_len.saturating_mul(split_ch).saturating_mul(2);
    check_aligned(src, half_bytes.saturating_mul(2), 2, "src")?;
    check_aligned(left_out, half_bytes, 2, "left_out")?;
    check_aligned(right_out, half_bytes, 2, "right_out")?;

    let pso = ctx.pipeline("split_stereo_nhwc_f16")?;
    let m_u32 = checked_u32(spatial_len, "spatial_len")?;
    let c_u32 = checked_u32(split_ch, "split_ch")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, left_out);
    batch.set_slice(2, right_out);
    batch.set_bytes(3, &m_u32);
    batch.set_bytes(4, &c_u32);
    batch.dispatch_threads(
        (split_ch, spatial_len, 1),
        (split_ch.min(32), spatial_len.min(8), 1),
    );
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::similar_names,
    clippy::too_many_lines
)]
mod tests {
    use half::f16;

    use super::*;

    #[test]
    fn test_should_match_naive_conv_transpose2d_and_fused_shortcut() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let p = ConvTranspose2dParams {
                in_t: 4,
                in_f: 6,
                c_in: 4,
                c_out: 4,
                k_t: 4,
                k_f: 4,
                stride_t: 2,
                stride_f: 2,
                pad_t: 1,
                pad_f: 1,
            };
            let out_t = p.in_t * p.stride_t;
            let out_f = p.in_f * p.stride_f;
            let x: Vec<f16> = (0..p.in_t * p.in_f * p.c_in)
                .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.1))
                .collect();
            let w: Vec<f16> = (0..p.c_out * p.k_t * p.k_f * p.c_in)
                .map(|i| f16::from_f32(((i % 11) as f32 - 5.0) * 0.05))
                .collect();
            let bias: Vec<f32> = (0..p.c_out).map(|i| i as f32 * 0.03).collect();
            let sc: Vec<f16> = (0..p.in_t * p.in_f * p.c_out)
                .map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.1))
                .collect();

            // Naive scatter reference
            let mut expected = vec![0.0f64; out_t * out_f * p.c_out];
            for ot in 0..out_t {
                for of in 0..out_f {
                    for co in 0..p.c_out {
                        let st = ot / p.stride_t;
                        let sf = of / p.stride_f;
                        expected[(ot * out_f + of) * p.c_out + co] = f64::from(bias[co])
                            + f64::from(sc[(st * p.in_f + sf) * p.c_out + co].to_f32());
                    }
                }
            }
            for it in 0..p.in_t {
                for if_i in 0..p.in_f {
                    for kt in 0..p.k_t {
                        let ot_signed = (it * p.stride_t + kt) as isize - p.pad_t as isize;
                        if ot_signed < 0 || ot_signed >= out_t as isize {
                            continue;
                        }
                        let ot = ot_signed as usize;
                        for kf in 0..p.k_f {
                            let of_signed = (if_i * p.stride_f + kf) as isize - p.pad_f as isize;
                            if of_signed < 0 || of_signed >= out_f as isize {
                                continue;
                            }
                            let of = of_signed as usize;
                            for co in 0..p.c_out {
                                for ci in 0..p.c_in {
                                    let xv =
                                        f64::from(x[(it * p.in_f + if_i) * p.c_in + ci].to_f32());
                                    let wv = f64::from(
                                        w[(((co * p.k_t + kt) * p.k_f + kf) * p.c_in) + ci]
                                            .to_f32(),
                                    );
                                    expected[(ot * out_f + of) * p.c_out + co] += xv * wv;
                                }
                            }
                        }
                    }
                }
            }

            if let (Ok(xb), Ok(wb), Ok(bb), Ok(sb), Ok(ob)) = (
                ctx.buffer_from_slice(&x),
                ctx.buffer_from_slice(&w),
                ctx.buffer_from_slice(&bias),
                ctx.buffer_from_slice(&sc),
                ctx.alloc_buffer(out_t * out_f * p.c_out * 2),
            ) {
                if let Ok(batch) = ctx.begin_batch() {
                    assert!(
                        encode_conv_transpose2d_phase_f16(
                            &ctx,
                            &batch,
                            xb.as_slice(),
                            wb.as_slice(),
                            Some(bb.as_slice()),
                            Some(sb.as_slice()),
                            ob.as_slice(),
                            p,
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let Ok(got) = ob.read_vec::<f16>(0, expected.len()) {
                    let max_err = got
                        .iter()
                        .zip(expected.iter())
                        .map(|(g, &e)| (f64::from(g.to_f32()) - e).abs())
                        .fold(0.0f64, f64::max);
                    assert!(max_err < 2e-3, "phase ConvTranspose2d max_err={max_err}");
                }
            }
        }
    }

    #[test]
    fn test_should_match_reference_for_tiled_nax_conv2d_and_conv_transpose2d() {
        for force_m3 in [false, true] {
            let ctx = if force_m3 {
                MetalContext::new_metal3()
            } else {
                MetalContext::new()
            };
            let Ok(ctx) = ctx else {
                return;
            };

            // 1. 3x3 Conv2d with C_in = 64, C_out = 64 (hits NAX / M3 Implicit-GEMM!)
            let (t_len, f_len, c_in, c_out) = (5usize, 7usize, 64usize, 64usize);
            let x: Vec<f16> = (0..t_len * f_len * c_in)
                .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.04))
                .collect();
            let w: Vec<f16> = (0..c_out * 3 * 3 * c_in)
                .map(|i| f16::from_f32((((i * 7) % 11) as f32 - 5.0) * 0.02))
                .collect();
            let bias: Vec<f32> = (0..c_out).map(|i| i as f32 * 0.01 - 0.3).collect();

            let xb = ctx.buffer_from_slice(&x).expect("x");
            let wb = ctx.buffer_from_slice(&w).expect("w");
            let bb = ctx.buffer_from_slice(&bias).expect("b");
            let ob_fast = ctx
                .alloc_buffer(t_len * f_len * c_out * 2)
                .expect("ob_fast");
            let ob_ref = ctx.alloc_buffer(t_len * f_len * c_out * 2).expect("ob_ref");

            let batch = ctx.begin_batch().expect("batch");
            encode_conv2d_direct_f16(
                &ctx,
                &batch,
                xb.as_slice(),
                wb.as_slice(),
                Some(bb.as_slice()),
                ob_fast.as_slice(),
                Conv2dParams {
                    time_len: t_len,
                    freq_bins: f_len,
                    c_in,
                    c_out,
                    k_t: 3,
                    k_f: 3,
                    pad_t: 1,
                    pad_f: 1,
                },
            )
            .expect("fast conv2d");
            let pso_ref = ctx.pipeline("conv2d_direct_f16").expect("ref conv2d");
            batch.set_pipeline(&pso_ref);
            batch.set_slice(0, xb.as_slice());
            batch.set_slice(1, wb.as_slice());
            batch.set_slice(2, bb.as_slice());
            batch.set_slice(3, ob_ref.as_slice());
            batch.set_bytes(4, &(t_len as u32));
            batch.set_bytes(5, &(f_len as u32));
            batch.set_bytes(6, &(c_in as u32));
            batch.set_bytes(7, &(c_out as u32));
            batch.set_bytes(8, &3u32);
            batch.set_bytes(9, &3u32);
            batch.set_bytes(10, &1u32);
            batch.set_bytes(11, &1u32);
            batch.set_bytes(12, &1u32);
            batch.dispatch_threads((c_out, f_len, t_len), (32, 7, 1));
            batch.commit_and_wait().expect("commit conv2d");

            let gf = ob_fast
                .read_vec::<f16>(0, t_len * f_len * c_out)
                .expect("gf");
            let gr = ob_ref
                .read_vec::<f16>(0, t_len * f_len * c_out)
                .expect("gr");
            let err_c2d = gf
                .iter()
                .zip(gr.iter())
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_c2d < 5e-3,
                "force_m3={force_m3} tiled conv2d err={err_c2d}"
            );

            // 2. Phase-grouped ConvTranspose2d (stride_t=1, stride_f=4, k_t=3, k_f=8, pad_t=1,
            //    pad_f=2)
            let p = ConvTranspose2dParams {
                in_t: 4,
                in_f: 9,
                c_in: 64,
                c_out: 64,
                k_t: 3,
                k_f: 8,
                stride_t: 1,
                stride_f: 4,
                pad_t: 1,
                pad_f: 2,
            };
            let out_t = p.in_t * p.stride_t;
            let out_f = p.in_f * p.stride_f;
            let tx: Vec<f16> = (0..p.in_t * p.in_f * p.c_in)
                .map(|i| f16::from_f32(((i % 11) as f32 - 5.0) * 0.04))
                .collect();
            let tw: Vec<f16> = (0..p.c_out * p.k_t * p.k_f * p.c_in)
                .map(|i| f16::from_f32((((i * 3) % 13) as f32 - 6.0) * 0.02))
                .collect();
            let tsc: Vec<f16> = (0..p.in_t * p.in_f * p.c_out)
                .map(|i| f16::from_f32(((i % 9) as f32 - 4.0) * 0.05))
                .collect();

            let txb = ctx.buffer_from_slice(&tx).expect("tx");
            let twb = ctx.buffer_from_slice(&tw).expect("tw");
            let tscb = ctx.buffer_from_slice(&tsc).expect("tsc");
            let to_fast = ctx
                .alloc_buffer(out_t * out_f * p.c_out * 2)
                .expect("to_fast");
            let to_ref = ctx
                .alloc_buffer(out_t * out_f * p.c_out * 2)
                .expect("to_ref");

            let batch = ctx.begin_batch().expect("batch tconv");
            encode_conv_transpose2d_phase_f16(
                &ctx,
                &batch,
                txb.as_slice(),
                twb.as_slice(),
                Some(bb.as_slice()),
                Some(tscb.as_slice()),
                to_fast.as_slice(),
                p,
            )
            .expect("fast tconv");
            let pso_tref = ctx
                .pipeline("conv_transpose2d_phase_f16")
                .expect("ref tconv");
            batch.set_pipeline(&pso_tref);
            batch.set_slice(0, txb.as_slice());
            batch.set_slice(1, twb.as_slice());
            batch.set_slice(2, bb.as_slice());
            batch.set_slice(3, tscb.as_slice());
            batch.set_slice(4, to_ref.as_slice());
            batch.set_bytes(5, &(p.in_t as u32));
            batch.set_bytes(6, &(p.in_f as u32));
            batch.set_bytes(7, &(p.c_in as u32));
            batch.set_bytes(8, &(p.c_out as u32));
            batch.set_bytes(9, &(p.k_t as u32));
            batch.set_bytes(10, &(p.k_f as u32));
            batch.set_bytes(11, &(p.stride_t as u32));
            batch.set_bytes(12, &(p.stride_f as u32));
            batch.set_bytes(13, &(p.pad_t as u32));
            batch.set_bytes(14, &(p.pad_f as u32));
            batch.set_bytes(15, &1u32);
            batch.set_bytes(16, &1u32);
            batch.dispatch_threads((p.c_out, out_f, out_t), (32, 8, 1));
            batch.commit_and_wait().expect("commit tconv");

            let tf = to_fast
                .read_vec::<f16>(0, out_t * out_f * p.c_out)
                .expect("tf");
            let tr = to_ref
                .read_vec::<f16>(0, out_t * out_f * p.c_out)
                .expect("tr");
            let err_tc = tf
                .iter()
                .zip(tr.iter())
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err_tc < 5e-3,
                "force_m3={force_m3} tiled conv_transpose2d err={err_tc}"
            );
        }
    }

    #[test]
    fn test_should_transpose_bottleneck_tcf_to_nhwc_f16() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let (t_len, c_len, f_len) = (3usize, 16usize, 8usize);
        let mut src = vec![0.0f32; t_len * c_len * f_len];
        for t in 0..t_len {
            for c in 0..c_len {
                for f in 0..f_len {
                    src[(t * c_len + c) * f_len + f] = (t * 100 + c * 10 + f) as f32 * 0.25;
                }
            }
        }
        if let (Ok(sb), Ok(db)) = (ctx.buffer_from_slice(&src), ctx.alloc_buffer(src.len() * 2)) {
            if let Ok(batch) = ctx.begin_batch() {
                assert!(
                    encode_bottleneck_to_nhwc_f16(
                        &ctx,
                        &batch,
                        sb.as_slice(),
                        db.as_slice(),
                        t_len,
                        c_len,
                        f_len,
                    )
                    .is_ok()
                );
                assert!(batch.commit_and_wait().is_ok());
            }
            if let Ok(got) = db.read_vec::<f16>(0, src.len()) {
                for t in 0..t_len {
                    for f in 0..f_len {
                        for c in 0..c_len {
                            let expected = (t * 100 + c * 10 + f) as f32 * 0.25;
                            let actual = got[(t * f_len + f) * c_len + c].to_f32();
                            assert!(
                                (actual - expected).abs() < 1e-2,
                                "mismatch at (t={t}, f={f}, c={c}): {actual} != {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_reference_for_conv2d_output2_and_nax64_tiles() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        // 1. Test conv2d_output2_f16 (c_out = 2, c_in = 128, k = 7x7, non-multiple-of-32 F = 35).
        let (t, f, c_in, c_out, kt, kf) = (6usize, 35usize, 128usize, 2usize, 7usize, 7usize);
        let pad_t = 3usize;
        let pad_f = 3usize;
        let x: Vec<f16> = (0..t * f * c_in)
            .map(|i| f16::from_f32(((i % 23) as f32 - 11.0) * 0.03))
            .collect();
        let w: Vec<f16> = (0..c_out * kt * kf * c_in)
            .map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.02))
            .collect();
        let b = vec![0.125f32, -0.25f32];
        let (Ok(xb), Ok(wb), Ok(bb), Ok(ob)) = (
            ctx.buffer_from_slice(&x),
            ctx.buffer_from_slice(&w),
            ctx.buffer_from_slice(&b),
            ctx.alloc_buffer(t * f * c_out * 2),
        ) else {
            return;
        };
        let Ok(batch) = ctx.begin_batch() else {
            return;
        };
        assert!(
            encode_conv2d_direct_f16(
                &ctx,
                &batch,
                xb.as_slice(),
                wb.as_slice(),
                Some(bb.as_slice()),
                ob.as_slice(),
                Conv2dParams {
                    time_len: t,
                    freq_bins: f,
                    c_in,
                    c_out,
                    k_t: kt,
                    k_f: kf,
                    pad_t,
                    pad_f,
                },
            )
            .is_ok()
        );
        assert!(batch.commit_and_wait().is_ok());
        if let Ok(got) = ob.read_vec::<f16>(0, t * f * c_out) {
            let mut max_err = 0.0f32;
            for ot in 0..t {
                for of in 0..f {
                    for co in 0..c_out {
                        let mut acc = f64::from(b[co]);
                        for dkt in 0..kt {
                            let it = ot as isize + dkt as isize - pad_t as isize;
                            if it < 0 || it >= t as isize {
                                continue;
                            }
                            for dkf in 0..kf {
                                let if_i = of as isize + dkf as isize - pad_f as isize;
                                if if_i < 0 || if_i >= f as isize {
                                    continue;
                                }
                                let xb_i = ((it as usize) * f + (if_i as usize)) * c_in;
                                let wb_i = ((co * kt + dkt) * kf + dkf) * c_in;
                                for ci in 0..c_in {
                                    acc += f64::from(x[xb_i + ci].to_f32())
                                        * f64::from(w[wb_i + ci].to_f32());
                                }
                            }
                        }
                        let actual = got[(ot * f + of) * c_out + co].to_f32();
                        max_err = max_err.max((actual - acc as f32).abs());
                    }
                }
            }
            assert!(max_err < 1e-2, "conv2d_output2_f16 max_err={max_err}");
        }
    }
}

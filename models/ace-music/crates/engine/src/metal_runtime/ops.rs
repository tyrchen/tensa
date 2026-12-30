//! Safe, bounds-checked, alignment-checked GPU compute dispatch wrappers over `dense_ops.metal`
//! (`clade:DES-438`).

use crate::metal_runtime::{
    MetalError, MetalResult,
    context::{BufferSlice, CommandBatch, MetalContext},
    loader::{LinearWeight, QUANT_GROUP_SIZE},
};

fn checked_u32(val: usize, name: &str) -> MetalResult<u32> {
    u32::try_from(val).map_err(|_| MetalError::Shape(format!("{name}={val} exceeds u32::MAX")))
}

fn check_slice_aligned(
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

fn check_finite_nonneg(val: f32, name: &str) -> MetalResult<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(MetalError::Shape(format!(
            "{name} must be finite and >= 0.0, got {val}"
        )));
    }
    Ok(())
}

/// Dispatches a linear projection `output[rows, out_features] = input[rows, in_features] @ W^T +
/// bias` for any [`LinearWeight`] variant, automatically choosing `bf16_gemv` (`rows == 1`), Metal
/// 4 NAX (`rows >= 16` on M5+), or Metal 3 tiled GEMM (`bf16_gemm_m3`).
///
/// # Errors
/// Returns [`MetalError`] if dimensions mismatch, buffers are undersized/unaligned, or pipeline
/// lookup fails.
pub fn encode_linear(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: &LinearWeight,
    output: BufferSlice<'_>,
    rows: usize,
) -> MetalResult<()> {
    if rows == 0 {
        return Ok(());
    }
    let in_features = weight.in_features();
    let out_features = weight.out_features();
    if in_features == 0 || out_features == 0 {
        return Err(MetalError::Shape(format!(
            "linear dimensions must be non-zero: in={in_features}, out={out_features}"
        )));
    }
    check_slice_aligned(
        input,
        rows.saturating_mul(in_features).saturating_mul(2),
        2,
        "input",
    )?;
    check_slice_aligned(
        output,
        rows.saturating_mul(out_features).saturating_mul(2),
        2,
        "output",
    )?;

    match weight {
        LinearWeight::Bf16 {
            weight: w_buf,
            bias,
            ..
        } => {
            ctx.shared_bf16().linear_bf16(
                batch,
                input,
                w_buf,
                bias.as_ref(),
                output,
                rows,
                in_features,
                out_features,
                ctx.supports_nax(),
            )?;
            Ok(())
        }
        LinearWeight::Int8G32 {
            weight: w_buf,
            scales,
            bias,
            ..
        } => encode_linear_int8(
            ctx,
            batch,
            input,
            w_buf,
            scales,
            bias.as_ref(),
            output,
            rows,
            in_features,
            out_features,
        ),
        LinearWeight::Int4G32 {
            packed,
            scales,
            q_biases,
            bias,
            ..
        } => encode_linear_int4(
            ctx,
            batch,
            input,
            packed,
            scales,
            q_biases,
            bias.as_ref(),
            output,
            rows,
            in_features,
            out_features,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_int8(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    w_buf: &crate::metal_runtime::MetalBuffer,
    scales: &crate::metal_runtime::MetalBuffer,
    bias: Option<&crate::metal_runtime::MetalBuffer>,
    output: BufferSlice<'_>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> MetalResult<()> {
    if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(MetalError::Shape(format!(
            "Int8G32 requires in_features={in_features} multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    let num_groups = in_features / QUANT_GROUP_SIZE;
    check_slice_aligned(
        w_buf.as_slice(),
        out_features.saturating_mul(in_features),
        1,
        "int8_weight",
    )?;
    check_slice_aligned(
        scales.as_slice(),
        out_features.saturating_mul(num_groups).saturating_mul(2),
        2,
        "int8_scales",
    )?;
    if let Some(b) = bias {
        check_slice_aligned(b.as_slice(), out_features.saturating_mul(2), 2, "bias")?;
    }
    let k_u32 = checked_u32(in_features, "in_features")?;
    let n_u32 = checked_u32(out_features, "out_features")?;
    let has_bias: u32 = u32::from(bias.is_some());
    let bias_slice = bias.map_or(input, crate::metal_runtime::MetalBuffer::as_slice);

    if rows == 1 && input.offset().is_multiple_of(16) {
        let pso = ctx.pipeline("qmv_int8_g32_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_buffer(1, w_buf, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_slice(3, bias_slice);
        batch.set_slice(4, output);
        batch.set_bytes(5, &k_u32);
        batch.set_bytes(6, &n_u32);
        batch.set_bytes(7, &has_bias);
        #[cfg(feature = "cuda")]
        let rows_per_tg = 8usize;
        #[cfg(not(feature = "cuda"))]
        let rows_per_tg = 16usize;
        batch.dispatch_threadgroups((out_features.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        return Ok(());
    }

    let m_u32 = checked_u32(rows, "rows")?;
    if (2..=8).contains(&rows) && input.offset().is_multiple_of(16) {
        const KERNELS: [&str; 7] = [
            "qmv_m2_int8_g32_bf16",
            "qmv_m3_int8_g32_bf16",
            "qmv_m4_int8_g32_bf16",
            "qmv_m5_int8_g32_bf16",
            "qmv_m6_int8_g32_bf16",
            "qmv_m7_int8_g32_bf16",
            "qmv_m8_int8_g32_bf16",
        ];
        if let Some(&kernel) = KERNELS.get(rows - 2) {
            let pso = ctx.pipeline(kernel)?;
            batch.set_pipeline(&pso);
            batch.set_slice(0, input);
            batch.set_buffer(1, w_buf, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_slice(3, bias_slice);
            batch.set_slice(4, output);
            batch.set_bytes(5, &k_u32);
            batch.set_bytes(6, &n_u32);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((out_features.div_ceil(8), 1, 1), (128, 1, 1));
            return Ok(());
        }
    }

    if rows >= 9 && input.offset().is_multiple_of(8) {
        #[cfg(feature = "cuda")]
        let (kernel, bm, bn) = ("qmm_int8_g32_tc_bf16", 32usize, 64usize);
        #[cfg(not(feature = "cuda"))]
        let (kernel, bm, bn) = if ctx.supports_nax() && rows >= 32 && out_features >= 64 {
            ("qmm_int8_g32_nax_64_bf16", 64usize, 64usize)
        } else if ctx.supports_nax() {
            ("qmm_int8_g32_nax_bf16", 32usize, 32usize)
        } else {
            ("qmm_int8_g32_m3_bf16", 32usize, 32usize)
        };
        let pso = ctx.pipeline(kernel)?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_buffer(1, w_buf, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_slice(3, bias_slice);
        batch.set_slice(4, output);
        batch.set_bytes(5, &m_u32);
        batch.set_bytes(6, &k_u32);
        batch.set_bytes(7, &n_u32);
        batch.set_bytes(8, &has_bias);
        batch.dispatch_threadgroups(
            (out_features.div_ceil(bn), rows.div_ceil(bm), 1),
            (128, 1, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("qmm_int8_g32_bf16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_buffer(1, w_buf, 0);
    batch.set_buffer(2, scales, 0);
    batch.set_slice(3, bias_slice);
    batch.set_slice(4, output);
    batch.set_bytes(5, &m_u32);
    batch.set_bytes(6, &k_u32);
    batch.set_bytes(7, &n_u32);
    batch.set_bytes(8, &has_bias);
    batch.dispatch_threadgroups((out_features.div_ceil(4), rows, 1), (128, 1, 1));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_int4(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    packed: &crate::metal_runtime::MetalBuffer,
    scales: &crate::metal_runtime::MetalBuffer,
    q_biases: &crate::metal_runtime::MetalBuffer,
    bias: Option<&crate::metal_runtime::MetalBuffer>,
    output: BufferSlice<'_>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> MetalResult<()> {
    if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(MetalError::Shape(format!(
            "Int4G32 requires in_features={in_features} multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    let num_groups = in_features / QUANT_GROUP_SIZE;
    check_slice_aligned(
        packed.as_slice(),
        out_features
            .saturating_mul(in_features / 8)
            .saturating_mul(4),
        4,
        "int4_packed",
    )?;
    check_slice_aligned(
        scales.as_slice(),
        out_features.saturating_mul(num_groups).saturating_mul(2),
        2,
        "int4_scales",
    )?;
    check_slice_aligned(
        q_biases.as_slice(),
        out_features.saturating_mul(num_groups).saturating_mul(2),
        2,
        "int4_q_biases",
    )?;
    if let Some(b) = bias {
        check_slice_aligned(b.as_slice(), out_features.saturating_mul(2), 2, "bias")?;
    }
    let k_u32 = checked_u32(in_features, "in_features")?;
    let n_u32 = checked_u32(out_features, "out_features")?;
    let has_bias: u32 = u32::from(bias.is_some());
    let bias_slice = bias.map_or(input, crate::metal_runtime::MetalBuffer::as_slice);

    if rows == 1 && input.offset().is_multiple_of(16) {
        let pso = ctx.pipeline("qmv_int4_g32_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_buffer(1, packed, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_buffer(3, q_biases, 0);
        batch.set_slice(4, bias_slice);
        batch.set_slice(5, output);
        batch.set_bytes(6, &k_u32);
        batch.set_bytes(7, &n_u32);
        batch.set_bytes(8, &has_bias);
        #[cfg(feature = "cuda")]
        let rows_per_tg = 8usize;
        #[cfg(not(feature = "cuda"))]
        let rows_per_tg = 16usize;
        batch.dispatch_threadgroups((out_features.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        return Ok(());
    }

    let m_u32 = checked_u32(rows, "rows")?;
    if (2..=8).contains(&rows) && input.offset().is_multiple_of(16) {
        const KERNELS: [&str; 7] = [
            "qmv_m2_int4_g32_bf16",
            "qmv_m3_int4_g32_bf16",
            "qmv_m4_int4_g32_bf16",
            "qmv_m5_int4_g32_bf16",
            "qmv_m6_int4_g32_bf16",
            "qmv_m7_int4_g32_bf16",
            "qmv_m8_int4_g32_bf16",
        ];
        if let Some(&kernel) = KERNELS.get(rows - 2) {
            let pso = ctx.pipeline(kernel)?;
            batch.set_pipeline(&pso);
            batch.set_slice(0, input);
            batch.set_buffer(1, packed, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, q_biases, 0);
            batch.set_slice(4, bias_slice);
            batch.set_slice(5, output);
            batch.set_bytes(6, &k_u32);
            batch.set_bytes(7, &n_u32);
            batch.set_bytes(8, &has_bias);
            batch.dispatch_threadgroups((out_features.div_ceil(8), 1, 1), (128, 1, 1));
            return Ok(());
        }
    }

    if rows >= 9 && input.offset().is_multiple_of(8) {
        #[cfg(feature = "cuda")]
        let (kernel, bm, bn) = ("qmm_int4_g32_tc_bf16", 32usize, 64usize);
        #[cfg(not(feature = "cuda"))]
        let (kernel, bm, bn) = if ctx.supports_nax() && rows >= 32 && out_features >= 64 {
            ("qmm_int4_g32_nax_64_bf16", 64usize, 64usize)
        } else if ctx.supports_nax() {
            ("qmm_int4_g32_nax_bf16", 32usize, 32usize)
        } else {
            ("qmm_int4_g32_m3_bf16", 32usize, 32usize)
        };
        let pso = ctx.pipeline(kernel)?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_buffer(1, packed, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_buffer(3, q_biases, 0);
        batch.set_slice(4, bias_slice);
        batch.set_slice(5, output);
        batch.set_bytes(6, &m_u32);
        batch.set_bytes(7, &k_u32);
        batch.set_bytes(8, &n_u32);
        batch.set_bytes(9, &has_bias);
        batch.dispatch_threadgroups(
            (out_features.div_ceil(bn), rows.div_ceil(bm), 1),
            (128, 1, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("qmm_int4_g32_bf16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_buffer(1, packed, 0);
    batch.set_buffer(2, scales, 0);
    batch.set_buffer(3, q_biases, 0);
    batch.set_slice(4, bias_slice);
    batch.set_slice(5, output);
    batch.set_bytes(6, &m_u32);
    batch.set_bytes(7, &k_u32);
    batch.set_bytes(8, &n_u32);
    batch.set_bytes(9, &has_bias);
    batch.dispatch_threadgroups((out_features.div_ceil(4), rows, 1), (128, 1, 1));
    Ok(())
}

/// Dispatches dense BF16 projection
/// `output[rows, out_features] = input[rows, in_features] @ weight^T + bias`.
///
/// # Errors
/// Returns [`MetalError`] if dimensions or buffers are invalid.
#[allow(clippy::too_many_arguments)]
pub fn encode_linear_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    bias: Option<BufferSlice<'_>>,
    output: BufferSlice<'_>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> MetalResult<()> {
    if rows == 0 || out_features == 0 {
        return Ok(());
    }
    if in_features == 0 {
        return Err(MetalError::Shape("in_features must be non-zero".to_owned()));
    }
    check_slice_aligned(
        input,
        rows.saturating_mul(in_features).saturating_mul(2),
        2,
        "input",
    )?;
    check_slice_aligned(
        weight,
        out_features.saturating_mul(in_features).saturating_mul(2),
        2,
        "weight",
    )?;
    check_slice_aligned(
        output,
        rows.saturating_mul(out_features).saturating_mul(2),
        2,
        "output",
    )?;
    if let Some(b) = bias {
        check_slice_aligned(b, out_features.saturating_mul(2), 2, "bias")?;
    }

    let k_u32 = checked_u32(in_features, "in_features")?;
    let n_u32 = checked_u32(out_features, "out_features")?;
    let has_bias: u32 = u32::from(bias.is_some());
    let bias_slice = bias.unwrap_or(input);

    if rows == 1 {
        batch.set_pipeline(ctx.shared_bf16().bf16_gemv_pipeline());
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, output);
        batch.set_bytes(4, &k_u32);
        batch.set_bytes(5, &n_u32);
        batch.set_bytes(6, &has_bias);
        batch.dispatch_threadgroups((out_features.div_ceil(4), 1, 1), (128, 1, 1));
        return Ok(());
    }

    let m_u32 = checked_u32(rows, "rows")?;
    if ctx.supports_nax() && rows >= 16 && out_features >= 16 {
        let (kernel, tile) = if rows >= 64 && out_features >= 64 {
            ("bf16_gemm_nax_64", 64usize)
        } else {
            ("bf16_gemm_nax_32", 32usize)
        };
        let pso = ctx.pipeline(kernel)?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, output);
        batch.set_bytes(4, &m_u32);
        batch.set_bytes(5, &k_u32);
        batch.set_bytes(6, &n_u32);
        batch.set_bytes(7, &has_bias);
        batch.dispatch_threadgroups(
            (out_features.div_ceil(tile), rows.div_ceil(tile), 1),
            (128, 1, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("bf16_gemm_m3")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, weight);
    batch.set_slice(2, bias_slice);
    batch.set_slice(3, output);
    batch.set_bytes(4, &m_u32);
    batch.set_bytes(5, &k_u32);
    batch.set_bytes(6, &n_u32);
    batch.set_bytes(7, &has_bias);
    batch.dispatch_threadgroups(
        (out_features.div_ceil(16), rows.div_ceil(16), 1),
        (16, 16, 1),
    );
    Ok(())
}

/// Dispatches multi-row (`rows >= 1`) group-32 affine INT4 projection from sliced GPU buffers
/// (used by stage-sliced quantized LM heads for single-token decode and speculative block verify).
///
/// # Errors
/// Returns [`MetalError`] if dimensions or slices are invalid.
#[allow(clippy::too_many_arguments)]
pub fn encode_linear_int4_g32_slices(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    packed: BufferSlice<'_>,
    scales: BufferSlice<'_>,
    q_biases: BufferSlice<'_>,
    output: BufferSlice<'_>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> MetalResult<()> {
    if rows == 0 || out_features == 0 {
        return Ok(());
    }
    if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(MetalError::Shape(format!(
            "Int4G32 requires in_features={in_features} multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    let num_groups = in_features / QUANT_GROUP_SIZE;
    check_slice_aligned(
        input,
        rows.saturating_mul(in_features).saturating_mul(2),
        2,
        "input",
    )?;
    check_slice_aligned(
        packed,
        out_features
            .saturating_mul(in_features / 8)
            .saturating_mul(4),
        4,
        "int4_packed",
    )?;
    check_slice_aligned(
        scales,
        out_features.saturating_mul(num_groups).saturating_mul(2),
        2,
        "int4_scales",
    )?;
    check_slice_aligned(
        q_biases,
        out_features.saturating_mul(num_groups).saturating_mul(2),
        2,
        "int4_q_biases",
    )?;
    check_slice_aligned(
        output,
        rows.saturating_mul(out_features).saturating_mul(2),
        2,
        "output",
    )?;

    let k_u32 = checked_u32(in_features, "in_features")?;
    let n_u32 = checked_u32(out_features, "out_features")?;
    let has_bias: u32 = 0;

    if rows == 1 && input.offset().is_multiple_of(16) {
        let pso = ctx.pipeline("qmv_int4_g32_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, packed);
        batch.set_slice(2, scales);
        batch.set_slice(3, q_biases);
        batch.set_slice(4, input);
        batch.set_slice(5, output);
        batch.set_bytes(6, &k_u32);
        batch.set_bytes(7, &n_u32);
        batch.set_bytes(8, &has_bias);
        #[cfg(feature = "cuda")]
        let rows_per_tg = 8usize;
        #[cfg(not(feature = "cuda"))]
        let rows_per_tg = 16usize;
        batch.dispatch_threadgroups((out_features.div_ceil(rows_per_tg), 1, 1), (128, 1, 1));
        return Ok(());
    }

    let m_u32 = checked_u32(rows, "rows")?;
    if (2..=8).contains(&rows) && input.offset().is_multiple_of(16) {
        const KERNELS: [&str; 7] = [
            "qmv_m2_int4_g32_bf16",
            "qmv_m3_int4_g32_bf16",
            "qmv_m4_int4_g32_bf16",
            "qmv_m5_int4_g32_bf16",
            "qmv_m6_int4_g32_bf16",
            "qmv_m7_int4_g32_bf16",
            "qmv_m8_int4_g32_bf16",
        ];
        if let Some(&kernel) = KERNELS.get(rows - 2) {
            let pso = ctx.pipeline(kernel)?;
            batch.set_pipeline(&pso);
            batch.set_slice(0, input);
            batch.set_slice(1, packed);
            batch.set_slice(2, scales);
            batch.set_slice(3, q_biases);
            batch.set_slice(4, input);
            batch.set_slice(5, output);
            batch.set_bytes(6, &k_u32);
            batch.set_bytes(7, &n_u32);
            batch.set_bytes(8, &has_bias);
            batch.dispatch_threadgroups((out_features.div_ceil(8), 1, 1), (128, 1, 1));
            return Ok(());
        }
    }

    if rows >= 9 && input.offset().is_multiple_of(8) {
        #[cfg(feature = "cuda")]
        let (kernel, bm, bn) = ("qmm_int4_g32_tc_bf16", 32usize, 64usize);
        #[cfg(not(feature = "cuda"))]
        let (kernel, bm, bn) = if ctx.supports_nax() && rows >= 32 && out_features >= 64 {
            ("qmm_int4_g32_nax_64_bf16", 64usize, 64usize)
        } else if ctx.supports_nax() {
            ("qmm_int4_g32_nax_bf16", 32usize, 32usize)
        } else {
            ("qmm_int4_g32_m3_bf16", 32usize, 32usize)
        };
        let pso = ctx.pipeline(kernel)?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, packed);
        batch.set_slice(2, scales);
        batch.set_slice(3, q_biases);
        batch.set_slice(4, input);
        batch.set_slice(5, output);
        batch.set_bytes(6, &m_u32);
        batch.set_bytes(7, &k_u32);
        batch.set_bytes(8, &n_u32);
        batch.set_bytes(9, &has_bias);
        batch.dispatch_threadgroups(
            (out_features.div_ceil(bn), rows.div_ceil(bm), 1),
            (128, 1, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("qmm_int4_g32_bf16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, packed);
    batch.set_slice(2, scales);
    batch.set_slice(3, q_biases);
    batch.set_slice(4, input);
    batch.set_slice(5, output);
    batch.set_bytes(6, &m_u32);
    batch.set_bytes(7, &k_u32);
    batch.set_bytes(8, &n_u32);
    batch.set_bytes(9, &has_bias);
    batch.dispatch_threadgroups((out_features.div_ceil(4), rows, 1), (128, 1, 1));
    Ok(())
}

/// Dispatches single-row (`M == 1`) group-32 affine INT4 projection from sliced GPU buffers
/// (used by stage-sliced quantized LM heads).
///
/// # Errors
/// Returns [`MetalError`] if dimensions or slices are invalid.
#[allow(clippy::too_many_arguments)]
pub fn encode_qmv_int4_g32_slices(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    packed: BufferSlice<'_>,
    scales: BufferSlice<'_>,
    q_biases: BufferSlice<'_>,
    output: BufferSlice<'_>,
    in_features: usize,
    out_features: usize,
) -> MetalResult<()> {
    encode_linear_int4_g32_slices(
        ctx,
        batch,
        input,
        packed,
        scales,
        q_biases,
        output,
        1,
        in_features,
        out_features,
    )
}

/// Dispatches plain Qwen3 `RMSNorm` (`weight * x / sqrt(mean(x^2) + eps)`, NO `+ 1.0` offset)
/// used by the `DSpark` draft model. Safe in-place (`input == output`).
///
/// # Errors
/// Returns [`MetalError`] if `eps` is invalid or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_plain_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    output: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) -> MetalResult<()> {
    if num_rows == 0 || dim == 0 {
        return Ok(());
    }
    check_finite_nonneg(eps, "eps")?;
    let io_bytes = num_rows.saturating_mul(dim).saturating_mul(2);
    check_slice_aligned(input, io_bytes, 2, "input")?;
    check_slice_aligned(output, io_bytes, 2, "output")?;
    check_slice_aligned(weight, dim.saturating_mul(2), 2, "weight")?;

    let pso = ctx.pipeline("rmsnorm_plain_bf16")?;
    let rows_u32 = checked_u32(num_rows, "num_rows")?;
    let dim_u32 = checked_u32(dim, "dim")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, weight);
    batch.set_slice(2, output);
    batch.set_bytes(3, &rows_u32);
    batch.set_bytes(4, &dim_u32);
    batch.set_bytes(5, &eps);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

/// Dispatches fused residual add + plain Qwen3 `RMSNorm` (`res_out = a + b`,
/// `norm_out = weight * res_out / rms(res_out)`). Safe when `res_out == a`.
///
/// # Errors
/// Returns [`MetalError`] if `eps` is invalid or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_add_rmsnorm_plain_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    a: BufferSlice<'_>,
    b: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    res_out: BufferSlice<'_>,
    norm_out: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) -> MetalResult<()> {
    if num_rows == 0 || dim == 0 {
        return Ok(());
    }
    check_finite_nonneg(eps, "eps")?;
    let io_bytes = num_rows.saturating_mul(dim).saturating_mul(2);
    check_slice_aligned(a, io_bytes, 2, "a")?;
    check_slice_aligned(b, io_bytes, 2, "b")?;
    check_slice_aligned(res_out, io_bytes, 2, "res_out")?;
    check_slice_aligned(norm_out, io_bytes, 2, "norm_out")?;
    check_slice_aligned(weight, dim.saturating_mul(2), 2, "weight")?;

    let pso = ctx.pipeline("add_rmsnorm_plain_bf16")?;
    let rows_u32 = checked_u32(num_rows, "num_rows")?;
    let dim_u32 = checked_u32(dim, "dim")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, a);
    batch.set_slice(1, b);
    batch.set_slice(2, weight);
    batch.set_slice(3, res_out);
    batch.set_slice(4, norm_out);
    batch.set_bytes(5, &rows_u32);
    batch.set_bytes(6, &dim_u32);
    batch.set_bytes(7, &eps);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

/// Scatters one tapped hidden state `src[num_rows, dim]` into concatenated tap buffer
/// `dst[num_rows, num_taps * dim]` at column slot `tap_slot * dim`.
///
/// # Errors
/// Returns [`MetalError`] if `tap_slot >= num_taps` or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_scatter_tap_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    dst: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    tap_slot: usize,
    num_taps: usize,
) -> MetalResult<()> {
    if num_rows == 0 || dim == 0 {
        return Ok(());
    }
    if tap_slot >= num_taps {
        return Err(MetalError::Shape(format!(
            "tap_slot {tap_slot} >= num_taps {num_taps}"
        )));
    }
    check_slice_aligned(
        src,
        num_rows.saturating_mul(dim).saturating_mul(2),
        2,
        "src",
    )?;
    check_slice_aligned(
        dst,
        num_rows
            .saturating_mul(num_taps)
            .saturating_mul(dim)
            .saturating_mul(2),
        2,
        "dst",
    )?;

    let pso = ctx.pipeline("scatter_tap_bf16")?;
    let rows_u32 = checked_u32(num_rows, "num_rows")?;
    let dim_u32 = checked_u32(dim, "dim")?;
    let slot_u32 = checked_u32(tap_slot, "tap_slot")?;
    let taps_u32 = checked_u32(num_taps, "num_taps")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, dst);
    batch.set_bytes(2, &rows_u32);
    batch.set_bytes(3, &dim_u32);
    batch.set_bytes(4, &slot_u32);
    batch.set_bytes(5, &taps_u32);
    batch.dispatch_threads((dim, num_rows, 1), (dim.min(256), 1, 1));
    Ok(())
}

/// Dispatches group-32 affine INT4 embedding lookup `out[seq_len, hidden_size] =
/// dequant(table[token_ids])`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_lookup_int4_g32_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    packed: BufferSlice<'_>,
    scales: BufferSlice<'_>,
    q_biases: BufferSlice<'_>,
    token_ids: BufferSlice<'_>,
    out: BufferSlice<'_>,
    seq_len: usize,
    hidden_size: usize,
    vocab_size: usize,
) -> MetalResult<()> {
    if seq_len == 0 || hidden_size == 0 {
        return Ok(());
    }
    if !hidden_size.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(MetalError::Shape(format!(
            "Int4G32 embed requires hidden_size={hidden_size} multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    let num_groups = hidden_size / QUANT_GROUP_SIZE;
    check_slice_aligned(
        packed,
        vocab_size.saturating_mul(hidden_size / 8).saturating_mul(4),
        4,
        "embed_packed",
    )?;
    check_slice_aligned(
        scales,
        vocab_size.saturating_mul(num_groups).saturating_mul(2),
        2,
        "embed_scales",
    )?;
    check_slice_aligned(
        q_biases,
        vocab_size.saturating_mul(num_groups).saturating_mul(2),
        2,
        "embed_q_biases",
    )?;
    check_slice_aligned(token_ids, seq_len.saturating_mul(4), 4, "token_ids")?;
    check_slice_aligned(
        out,
        seq_len.saturating_mul(hidden_size).saturating_mul(2),
        2,
        "out",
    )?;

    let pso = ctx.pipeline("embed_lookup_int4_g32_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let h_u32 = checked_u32(hidden_size, "hidden_size")?;
    let v_u32 = checked_u32(vocab_size, "vocab_size")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, packed);
    batch.set_slice(1, scales);
    batch.set_slice(2, q_biases);
    batch.set_slice(3, token_ids);
    batch.set_slice(4, out);
    batch.set_bytes(5, &s_u32);
    batch.set_bytes(6, &h_u32);
    batch.set_bytes(7, &v_u32);
    batch.dispatch_threads((hidden_size, seq_len, 1), (hidden_size.min(256), 1, 1));
    Ok(())
}

/// Dispatches BF16 embedding lookup `out[seq_len, hidden_size] = table[token_ids]`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_lookup_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    table: BufferSlice<'_>,
    token_ids: BufferSlice<'_>,
    out: BufferSlice<'_>,
    seq_len: usize,
    hidden_size: usize,
    vocab_size: usize,
) -> MetalResult<()> {
    if seq_len == 0 || hidden_size == 0 {
        return Ok(());
    }
    check_slice_aligned(
        table,
        vocab_size.saturating_mul(hidden_size).saturating_mul(2),
        2,
        "table",
    )?;
    check_slice_aligned(token_ids, seq_len.saturating_mul(4), 4, "token_ids")?;
    check_slice_aligned(
        out,
        seq_len.saturating_mul(hidden_size).saturating_mul(2),
        2,
        "out",
    )?;

    let pso = ctx.pipeline("embed_lookup_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let h_u32 = checked_u32(hidden_size, "hidden_size")?;
    let v_u32 = checked_u32(vocab_size, "vocab_size")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, table);
    batch.set_slice(1, token_ids);
    batch.set_slice(2, out);
    batch.set_bytes(3, &s_u32);
    batch.set_bytes(4, &h_u32);
    batch.set_bytes(5, &v_u32);
    batch.dispatch_threads((hidden_size, seq_len, 1), (hidden_size.min(256), 1, 1));
    Ok(())
}

/// Dispatches Qwen3.5 zero-centered `RMSNorm` `(1 + weight) * x / rms(x)` in FP32.
///
/// # Errors
/// Returns [`MetalError`] if `dim == 0`, `eps` is invalid, or buffers are undersized/unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_offset_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    x: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    y: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    if dim == 0 {
        return Err(MetalError::Shape("rmsnorm dim must be non-zero".to_owned()));
    }
    check_finite_nonneg(eps, "eps")?;
    check_slice_aligned(x, num_rows.saturating_mul(dim).saturating_mul(2), 2, "x")?;
    check_slice_aligned(weight, dim.saturating_mul(2), 2, "weight")?;
    check_slice_aligned(y, num_rows.saturating_mul(dim).saturating_mul(2), 2, "y")?;

    let pso = ctx.pipeline("rmsnorm_offset_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(dim, "dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, x);
    batch.set_slice(1, weight);
    batch.set_slice(2, y);
    batch.set_bytes(3, &r_u32);
    batch.set_bytes(4, &d_u32);
    batch.set_bytes(5, &eps);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

/// Dispatches GDN `Qwen35RMSNormGated` (plain `weight`, NO `+1`, multiplied by FP32 `SiLU(z)`).
///
/// # Errors
/// Returns [`MetalError`] if `head_dim == 0`, `eps` is invalid, or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_gated_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    x_f32: BufferSlice<'_>,
    z_bf16: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    y: BufferSlice<'_>,
    num_rows: usize,
    head_dim: usize,
    eps: f32,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    if head_dim == 0 {
        return Err(MetalError::Shape(
            "rmsnorm_gated head_dim must be non-zero".to_owned(),
        ));
    }
    check_finite_nonneg(eps, "eps")?;
    check_slice_aligned(
        x_f32,
        num_rows.saturating_mul(head_dim).saturating_mul(4),
        4,
        "x_f32",
    )?;
    check_slice_aligned(
        z_bf16,
        num_rows.saturating_mul(head_dim).saturating_mul(2),
        2,
        "z_bf16",
    )?;
    check_slice_aligned(weight, head_dim.saturating_mul(2), 2, "weight")?;
    check_slice_aligned(
        y,
        num_rows.saturating_mul(head_dim).saturating_mul(2),
        2,
        "y",
    )?;

    let pso = ctx.pipeline("rmsnorm_gated_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(head_dim, "head_dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, x_f32);
    batch.set_slice(1, z_bf16);
    batch.set_slice(2, weight);
    batch.set_slice(3, y);
    batch.set_bytes(4, &r_u32);
    batch.set_bytes(5, &d_u32);
    batch.set_bytes(6, &eps);
    batch.dispatch_threadgroups((num_rows, 1, 1), (128, 1, 1));
    Ok(())
}

/// Dispatches fused residual add + Qwen3.5 zero-centered `RMSNorm`:
/// `res_out = a + b` (safe when `res_out == a`) and `norm_out = (1 + weight) * res_out / rms`.
///
/// # Errors
/// Returns [`MetalError`] if `dim == 0`, `eps` is invalid, or buffers are undersized/unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_add_rmsnorm_offset_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    a: BufferSlice<'_>,
    b: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    res_out: BufferSlice<'_>,
    norm_out: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    if dim == 0 {
        return Err(MetalError::Shape(
            "add_rmsnorm_offset dim must be non-zero".to_owned(),
        ));
    }
    check_finite_nonneg(eps, "eps")?;
    let mat_bytes = num_rows.saturating_mul(dim).saturating_mul(2);
    let align = if dim.is_multiple_of(4) { 8 } else { 2 };
    check_slice_aligned(a, mat_bytes, align, "a")?;
    check_slice_aligned(b, mat_bytes, align, "b")?;
    check_slice_aligned(weight, dim.saturating_mul(2), align, "weight")?;
    check_slice_aligned(res_out, mat_bytes, align, "res_out")?;
    check_slice_aligned(norm_out, mat_bytes, align, "norm_out")?;

    let pso = ctx.pipeline("add_rmsnorm_offset_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(dim, "dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, a);
    batch.set_slice(1, b);
    batch.set_slice(2, weight);
    batch.set_slice(3, res_out);
    batch.set_slice(4, norm_out);
    batch.set_bytes(5, &r_u32);
    batch.set_bytes(6, &d_u32);
    batch.set_bytes(7, &eps);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

/// Dispatches fused `SwiGLU` on a stacked `[rows, 2 * inter]` gate+up projection buffer.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_swiglu_split_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    gate_up: BufferSlice<'_>,
    out: BufferSlice<'_>,
    rows: usize,
    inter: usize,
) -> MetalResult<()> {
    ctx.shared_bf16()
        .swiglu_split_bf16(batch, gate_up, out, rows, inter)?;
    Ok(())
}

/// Dispatches fused `SwiGLU` `silu(gate) * up`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_swiglu_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    gate: BufferSlice<'_>,
    up: BufferSlice<'_>,
    out: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    ctx.shared_bf16().swiglu_bf16(batch, gate, up, out, count)?;
    Ok(())
}

/// Dispatches BF16 elementwise addition `out = a + b` (safe in-place).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_add_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    a: BufferSlice<'_>,
    b: BufferSlice<'_>,
    out: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    if count == 0 {
        return Ok(());
    }
    let bytes = count.saturating_mul(2);
    check_slice_aligned(a, bytes, 2, "a")?;
    check_slice_aligned(b, bytes, 2, "b")?;
    check_slice_aligned(out, bytes, 2, "out")?;

    let pso = ctx.pipeline("add_bf16")?;
    let c_u32 = checked_u32(count, "count")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, a);
    batch.set_slice(1, b);
    batch.set_slice(2, out);
    batch.set_bytes(3, &c_u32);
    batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    Ok(())
}

/// Dispatches per-column FP32 scaling `out[r, d] = bfloat(float(input[r, d]) * scale[d])`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_scale_rows_bf16_by_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    scale_f32: BufferSlice<'_>,
    out: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
) -> MetalResult<()> {
    if num_rows == 0 || dim == 0 {
        return Ok(());
    }
    let mat_bytes = num_rows.saturating_mul(dim).saturating_mul(2);
    check_slice_aligned(input, mat_bytes, 2, "input")?;
    check_slice_aligned(scale_f32, dim.saturating_mul(4), 4, "scale_f32")?;
    check_slice_aligned(out, mat_bytes, 2, "out")?;

    let pso = ctx.pipeline("scale_rows_bf16_by_f32")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(dim, "dim")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, scale_f32);
    batch.set_slice(2, out);
    batch.set_bytes(3, &r_u32);
    batch.set_bytes(4, &d_u32);
    batch.dispatch_threads((dim, num_rows, 1), (dim.min(256), 1, 1));
    Ok(())
}

/// Dispatches elementwise BF16 -> FP32 conversion.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_bf16_to_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    dst: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    ctx.shared_bf16().bf16_to_f32(batch, src, dst, count)?;
    Ok(())
}

/// Dispatches elementwise FP32 -> BF16 conversion.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_f32_to_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    dst: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    ctx.shared_bf16().f32_to_bf16(batch, src, dst, count)?;
    Ok(())
}

/// Dispatches Looped Qwen3.5 boundary orthogonal injection (`clade:RES-186`).
///
/// # Errors
/// Returns [`MetalError`] if `dim == 0`, `ortho_eps` is invalid, or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_loop_ortho_inject_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    state: BufferSlice<'_>,
    write_buf: BufferSlice<'_>,
    decay_f32: BufferSlice<'_>,
    out: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    ortho_eps: Option<f32>,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    if dim == 0 {
        return Err(MetalError::Shape(
            "loop_ortho_inject dim must be non-zero".to_owned(),
        ));
    }
    if let Some(e) = ortho_eps
        && (!e.is_finite() || e <= 0.0)
    {
        return Err(MetalError::Shape(format!(
            "ortho_eps must be finite and > 0.0, got {e}"
        )));
    }
    let mat_bytes = num_rows.saturating_mul(dim).saturating_mul(2);
    check_slice_aligned(state, mat_bytes, 2, "state")?;
    check_slice_aligned(write_buf, mat_bytes, 2, "write_buf")?;
    check_slice_aligned(decay_f32, dim.saturating_mul(4), 4, "decay_f32")?;
    check_slice_aligned(out, mat_bytes, 2, "out")?;

    let pso = ctx.pipeline("loop_ortho_inject_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(dim, "dim")?;
    let (use_ortho, eps): (u32, f32) = match ortho_eps {
        Some(e) => (1, e),
        None => (0, 1e-6),
    };

    batch.set_pipeline(&pso);
    batch.set_slice(0, state);
    batch.set_slice(1, write_buf);
    batch.set_slice(2, decay_f32);
    batch.set_slice(3, out);
    batch.set_bytes(4, &r_u32);
    batch.set_bytes(5, &d_u32);
    batch.set_bytes(6, &eps);
    batch.set_bytes(7, &use_ortho);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

/// Graph-invariant Looped Qwen3.5 boundary orthogonal injection reading `pos_offset` from device
/// buffer `pos_dev[0]` so `state_table` stays at constant base offset 0 across decode steps.
///
/// # Errors
/// Returns [`MetalError`] if `dim == 0`, `ortho_eps` is invalid, or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_loop_ortho_inject_devpos_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    state_table: BufferSlice<'_>,
    write_buf: BufferSlice<'_>,
    decay_f32: BufferSlice<'_>,
    out: BufferSlice<'_>,
    pos_dev: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    ortho_eps: Option<f32>,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    if dim == 0 {
        return Err(MetalError::Shape(
            "loop_ortho_inject_devpos dim must be non-zero".to_owned(),
        ));
    }
    if let Some(e) = ortho_eps
        && (!e.is_finite() || e <= 0.0)
    {
        return Err(MetalError::Shape(format!(
            "ortho_eps must be finite and > 0.0, got {e}"
        )));
    }
    let mat_bytes = num_rows.saturating_mul(dim).saturating_mul(2);
    check_slice_aligned(state_table, dim.saturating_mul(2), 2, "state_table")?;
    check_slice_aligned(write_buf, mat_bytes, 2, "write_buf")?;
    check_slice_aligned(decay_f32, dim.saturating_mul(4), 4, "decay_f32")?;
    check_slice_aligned(out, mat_bytes, 2, "out")?;
    check_slice_aligned(pos_dev, 4, 4, "pos_dev")?;

    let pso = ctx.pipeline("loop_ortho_inject_devpos_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(dim, "dim")?;
    let (use_ortho, eps): (u32, f32) = match ortho_eps {
        Some(e) => (1, e),
        None => (0, 1e-6),
    };

    batch.set_pipeline(&pso);
    batch.set_slice(0, state_table);
    batch.set_slice(1, write_buf);
    batch.set_slice(2, decay_f32);
    batch.set_slice(3, out);
    batch.set_slice(4, pos_dev);
    batch.set_bytes(5, &r_u32);
    batch.set_bytes(6, &d_u32);
    batch.set_bytes(7, &eps);
    batch.set_bytes(8, &use_ortho);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::similar_names,
    clippy::too_many_lines
)]
mod tests {
    use half::bf16;
    use rstest::rstest;

    use super::*;
    use crate::metal_runtime::{
        context::ScratchArena,
        loader::{quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32},
    };

    fn make_ctx(force_metal3: bool) -> MetalResult<MetalContext> {
        if force_metal3 {
            MetalContext::new_metal3()
        } else {
            MetalContext::new()
        }
    }

    fn max_abs_diff(a: &[bf16], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, &y)| (f64::from(x.to_f32()) - y).abs())
            .fold(0.0f64, f64::max)
    }

    #[rstest]
    #[case(false)]
    #[case(true)]
    fn test_should_match_cpu_reference_for_bf16_gemv_and_gemm(#[case] force_m3: bool) {
        let ctx = make_ctx(force_m3);
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            // Test M=1 (GEMV), M=37 (NAX 32 / Metal 3), and M=67, N=70 (NAX 64 / Metal 3)
            for (m, k, n) in [
                (1usize, 128usize, 96usize),
                (37usize, 128usize, 96usize),
                (67usize, 128usize, 70usize),
            ] {
                let x_vals: Vec<bf16> = (0..m * k)
                    .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05))
                    .collect();
                let w_vals: Vec<bf16> = (0..n * k)
                    .map(|i| bf16::from_f32((((i * 7) % 17) as f32 - 8.0) * 0.04))
                    .collect();
                let b_vals: Vec<bf16> = (0..n)
                    .map(|i| bf16::from_f32((i as f32 - 40.0) * 0.01))
                    .collect();

                let mut expected = vec![0.0f64; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = f64::from(b_vals[c].to_f32());
                        for kk in 0..k {
                            acc += f64::from(x_vals[r * k + kk].to_f32())
                                * f64::from(w_vals[c * k + kk].to_f32());
                        }
                        expected[r * n + c] = acc;
                    }
                }

                let x_buf = ctx.buffer_from_slice(&x_vals);
                let w_buf = ctx.buffer_from_slice(&w_vals);
                let b_buf = ctx.buffer_from_slice(&b_vals);
                let arena = ScratchArena::new(&ctx, 1024 * 1024);
                assert!(x_buf.is_ok() && w_buf.is_ok() && b_buf.is_ok() && arena.is_ok());
                if let (Ok(x_buf), Ok(w_buf), Ok(b_buf), Ok(arena)) = (x_buf, w_buf, b_buf, arena) {
                    let y_slice = arena.alloc_elems::<bf16>(m * n);
                    let batch = ctx.begin_batch();
                    assert!(y_slice.is_ok() && batch.is_ok());
                    if let (Ok(y_slice), Ok(batch)) = (y_slice, batch) {
                        let enc = encode_linear_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            w_buf.as_slice(),
                            Some(b_buf.as_slice()),
                            y_slice,
                            m,
                            k,
                            n,
                        );
                        assert!(enc.is_ok());
                        assert!(batch.commit_and_wait().is_ok());
                        let got = y_slice.read_vec::<bf16>(m * n);
                        assert!(got.is_ok());
                        if let Ok(got) = got {
                            let err = max_abs_diff(&got, &expected);
                            assert!(err < 1.5e-2, "m={m} force_m3={force_m3} max_abs_diff={err}");
                        }
                    }
                }
            }
        }
    }

    #[rstest]
    #[case(false)]
    #[case(true)]
    fn test_should_match_cpu_reference_for_int8_and_int4_g32_linear_with_bias(
        #[case] force_m3: bool,
    ) {
        let ctx = make_ctx(force_m3);
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            // Exercise M=1 (parallel-group QMV), M=3 (fallback QMM), and M=37 (NAX / Metal 3 tiled
            // QMM)
            for (m, k, n) in [
                (1usize, 128usize, 64usize),
                (3usize, 128usize, 64usize),
                (37usize, 128usize, 70usize),
            ] {
                let x_vals: Vec<bf16> = (0..m * k)
                    .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.08))
                    .collect();
                let w_vals: Vec<bf16> = (0..n * k)
                    .map(|i| bf16::from_f32((((i * 5) % 15) as f32 - 7.0) * 0.05))
                    .collect();
                let b_vals: Vec<bf16> = (0..n)
                    .map(|i| bf16::from_f32((i as f32 - 32.0) * 0.02))
                    .collect();

                let mut expected = vec![0.0f64; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = f64::from(b_vals[c].to_f32());
                        for kk in 0..k {
                            acc += f64::from(x_vals[r * k + kk].to_f32())
                                * f64::from(w_vals[c * k + kk].to_f32());
                        }
                        expected[r * n + c] = acc;
                    }
                }

                let x_buf = ctx.buffer_from_slice(&x_vals);
                let b1 = ctx.buffer_from_slice(&b_vals);
                let b2 = ctx.buffer_from_slice(&b_vals);
                if let (Ok(x_buf), Ok(b1), Ok(b2)) = (x_buf, b1, b2) {
                    let w_q8 = quantize_bf16_to_int8_g32(&ctx, &w_vals, n, k, Some(b1));
                    let w_q4 = quantize_bf16_to_int4_g32(&ctx, &w_vals, n, k, Some(b2));
                    let y_q8 = ctx.alloc_buffer(m * n * 2);
                    let y_q4 = ctx.alloc_buffer(m * n * 2);
                    if let (Ok(w_q8), Ok(w_q4), Ok(y_q8), Ok(y_q4)) = (w_q8, w_q4, y_q8, y_q4) {
                        if let Ok(batch) = ctx.begin_batch() {
                            assert!(
                                encode_linear(
                                    &ctx,
                                    &batch,
                                    x_buf.as_slice(),
                                    &w_q8,
                                    y_q8.as_slice(),
                                    m
                                )
                                .is_ok()
                            );
                            assert!(
                                encode_linear(
                                    &ctx,
                                    &batch,
                                    x_buf.as_slice(),
                                    &w_q4,
                                    y_q4.as_slice(),
                                    m
                                )
                                .is_ok()
                            );
                            assert!(batch.commit_and_wait().is_ok());
                        }
                        if let (Ok(got8), Ok(got4)) = (
                            y_q8.read_vec::<bf16>(0, m * n),
                            y_q4.read_vec::<bf16>(0, m * n),
                        ) {
                            let e8 = max_abs_diff(&got8, &expected);
                            let e4 = max_abs_diff(&got4, &expected);
                            assert!(e8 < 0.03, "m={m} force_m3={force_m3} q8 err={e8}");
                            assert!(e4 < 0.25, "m={m} force_m3={force_m3} q4 err={e4}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_match_single_row_qmv_for_all_multi_row_qmv_m2_through_m8() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let k = 128usize;
            let n = 41usize;
            let w_vals: Vec<bf16> = (0..n * k)
                .map(|i| bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.03))
                .collect();
            let b_vals: Vec<bf16> = (0..n)
                .map(|i| bf16::from_f32((i as f32 - 20.0) * 0.01))
                .collect();
            let x_all: Vec<bf16> = (0..8 * k)
                .map(|i| bf16::from_f32((((i * 11) % 23) as f32 - 11.0) * 0.05))
                .collect();

            if let (Ok(b1), Ok(b2), Ok(x_buf)) = (
                ctx.buffer_from_slice(&b_vals),
                ctx.buffer_from_slice(&b_vals),
                ctx.buffer_from_slice(&x_all),
            ) && let (Ok(w_q8), Ok(w_q4)) = (
                quantize_bf16_to_int8_g32(&ctx, &w_vals, n, k, Some(b1)),
                quantize_bf16_to_int4_g32(&ctx, &w_vals, n, k, Some(b2)),
            ) {
                // Compute M=1 reference for each of the 8 rows
                let mut ref8 = Vec::with_capacity(8 * n);
                let mut ref4 = Vec::with_capacity(8 * n);
                for r in 0..8usize {
                    if let (Ok(xr), Ok(y8), Ok(y4), Ok(batch)) = (
                        x_buf.subslice(r * k * 2, k * 2),
                        ctx.alloc_buffer(n * 2),
                        ctx.alloc_buffer(n * 2),
                        ctx.begin_batch(),
                    ) {
                        assert!(encode_linear(&ctx, &batch, xr, &w_q8, y8.as_slice(), 1).is_ok());
                        assert!(encode_linear(&ctx, &batch, xr, &w_q4, y4.as_slice(), 1).is_ok());
                        assert!(batch.commit_and_wait().is_ok());
                        ref8.extend(y8.read_vec::<bf16>(0, n).unwrap_or_default());
                        ref4.extend(y4.read_vec::<bf16>(0, n).unwrap_or_default());
                    }
                }

                // Every M in 2..=8 must match M=1 tightly across all rows and odd N=41
                for m in 2..=8usize {
                    if let (Ok(xm), Ok(y8), Ok(y4), Ok(batch)) = (
                        x_buf.subslice(0, m * k * 2),
                        ctx.alloc_buffer(m * n * 2),
                        ctx.alloc_buffer(m * n * 2),
                        ctx.begin_batch(),
                    ) {
                        assert!(encode_linear(&ctx, &batch, xm, &w_q8, y8.as_slice(), m).is_ok());
                        assert!(encode_linear(&ctx, &batch, xm, &w_q4, y4.as_slice(), m).is_ok());
                        assert!(batch.commit_and_wait().is_ok());
                        let got8 = y8.read_vec::<bf16>(0, m * n).unwrap_or_default();
                        let got4 = y4.read_vec::<bf16>(0, m * n).unwrap_or_default();
                        let d8 = got8
                            .iter()
                            .zip(ref8.iter().take(m * n))
                            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                            .fold(0.0f32, f32::max);
                        let d4 = got4
                            .iter()
                            .zip(ref4.iter().take(m * n))
                            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                            .fold(0.0f32, f32::max);
                        assert!(d8 <= 1e-2, "qmv_m{m}_int8 drifted from m=1: {d8}");
                        assert!(d4 <= 1e-2, "qmv_m{m}_int4 drifted from m=1: {d4}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_match_separate_ops_for_fused_add_rmsnorm_offset() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let rows = 5usize;
            let dim = 256usize;
            let eps = 1e-6f32;
            let a_vals: Vec<bf16> = (0..rows * dim)
                .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.08))
                .collect();
            let b_vals: Vec<bf16> = (0..rows * dim)
                .map(|i| bf16::from_f32((((i * 3) % 13) as f32 - 6.0) * 0.06))
                .collect();
            let w_vals: Vec<bf16> = (0..dim)
                .map(|i| bf16::from_f32((i as f32 / dim as f32) * 0.3 - 0.15))
                .collect();

            if let (Ok(a_ref), Ok(a_fused), Ok(b_buf), Ok(w_buf), Ok(n_ref), Ok(n_fused)) = (
                ctx.buffer_from_slice(&a_vals),
                ctx.buffer_from_slice(&a_vals),
                ctx.buffer_from_slice(&b_vals),
                ctx.buffer_from_slice(&w_vals),
                ctx.alloc_buffer(rows * dim * 2),
                ctx.alloc_buffer(rows * dim * 2),
            ) {
                if let Ok(batch) = ctx.begin_batch() {
                    assert!(
                        encode_add_bf16(
                            &ctx,
                            &batch,
                            a_ref.as_slice(),
                            b_buf.as_slice(),
                            a_ref.as_slice(),
                            rows * dim,
                        )
                        .is_ok()
                    );
                    assert!(
                        encode_rmsnorm_offset_bf16(
                            &ctx,
                            &batch,
                            a_ref.as_slice(),
                            w_buf.as_slice(),
                            n_ref.as_slice(),
                            rows,
                            dim,
                            eps,
                        )
                        .is_ok()
                    );
                    assert!(
                        encode_add_rmsnorm_offset_bf16(
                            &ctx,
                            &batch,
                            a_fused.as_slice(),
                            b_buf.as_slice(),
                            w_buf.as_slice(),
                            a_fused.as_slice(),
                            n_fused.as_slice(),
                            rows,
                            dim,
                            eps,
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let (Ok(r1), Ok(r2), Ok(y1), Ok(y2)) = (
                    a_ref.read_vec::<bf16>(0, rows * dim),
                    a_fused.read_vec::<bf16>(0, rows * dim),
                    n_ref.read_vec::<bf16>(0, rows * dim),
                    n_fused.read_vec::<bf16>(0, rows * dim),
                ) {
                    assert_eq!(r1, r2, "in-place residual add must match bit-for-bit");
                    let max_err = y1
                        .iter()
                        .zip(y2.iter())
                        .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
                        .fold(0.0f32, f32::max);
                    assert!(max_err < 1e-2, "fused add+rmsnorm err={max_err}");
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_reference_for_norms_and_loop_ortho_inject() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let rows = 2usize;
            let dim = 256usize;
            let eps = 1e-6f32;
            let x_vals: Vec<bf16> = (0..rows * dim)
                .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.1))
                .collect();
            let w_vals: Vec<bf16> = (0..dim)
                .map(|i| bf16::from_f32((i as f32 / dim as f32) * 0.2 - 0.1))
                .collect();
            let write_vals: Vec<bf16> = (0..rows * dim)
                .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.07))
                .collect();
            let decay_vals: Vec<f32> = (0..dim)
                .map(|i| 0.5 + 0.4 * (i as f32 / dim as f32))
                .collect();

            let mut expected_norm = vec![0.0f64; rows * dim];
            let mut expected_loop = vec![0.0f64; rows * dim];
            let mut expected_add = vec![0.0f64; rows * dim];
            for r in 0..rows {
                let mut sum_sq = 0.0f64;
                let mut rw = 0.0f64;
                let mut ww = 0.0f64;
                for d in 0..dim {
                    let v = f64::from(x_vals[r * dim + d].to_f32());
                    sum_sq += v * v;
                    let rv = v * f64::from(decay_vals[d]);
                    let wv = f64::from(write_vals[r * dim + d].to_f32());
                    rw += rv * wv;
                    ww += wv * wv;
                }
                let inv = 1.0 / (sum_sq / dim as f64 + f64::from(eps)).sqrt();
                let alpha = rw / (ww + f64::from(eps));
                for d in 0..dim {
                    let v = f64::from(x_vals[r * dim + d].to_f32());
                    let rv = v * f64::from(decay_vals[d]);
                    let wv = f64::from(write_vals[r * dim + d].to_f32());
                    expected_norm[r * dim + d] = v * inv * (1.0 + f64::from(w_vals[d].to_f32()));
                    expected_loop[r * dim + d] = (rv - alpha * wv) + wv;
                    expected_add[r * dim + d] = rv + wv;
                }
            }

            if let (
                Ok(x_buf),
                Ok(w_buf),
                Ok(wr_buf),
                Ok(dec_buf),
                Ok(out_norm),
                Ok(out_loop),
                Ok(out_add),
            ) = (
                ctx.buffer_from_slice(&x_vals),
                ctx.buffer_from_slice(&w_vals),
                ctx.buffer_from_slice(&write_vals),
                ctx.buffer_from_slice(&decay_vals),
                ctx.alloc_buffer(rows * dim * 2),
                ctx.alloc_buffer(rows * dim * 2),
                ctx.alloc_buffer(rows * dim * 2),
            ) {
                if let Ok(batch) = ctx.begin_batch() {
                    assert!(
                        encode_rmsnorm_offset_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            w_buf.as_slice(),
                            out_norm.as_slice(),
                            rows,
                            dim,
                            eps,
                        )
                        .is_ok()
                    );
                    assert!(
                        encode_loop_ortho_inject_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            wr_buf.as_slice(),
                            dec_buf.as_slice(),
                            out_loop.as_slice(),
                            rows,
                            dim,
                            Some(eps),
                        )
                        .is_ok()
                    );
                    assert!(
                        encode_loop_ortho_inject_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            wr_buf.as_slice(),
                            dec_buf.as_slice(),
                            out_add.as_slice(),
                            rows,
                            dim,
                            None,
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let (Ok(got_n), Ok(got_l), Ok(got_a)) = (
                    out_norm.read_vec::<bf16>(0, rows * dim),
                    out_loop.read_vec::<bf16>(0, rows * dim),
                    out_add.read_vec::<bf16>(0, rows * dim),
                ) {
                    assert!(max_abs_diff(&got_n, &expected_norm) < 2e-2);
                    assert!(max_abs_diff(&got_l, &expected_loop) < 2e-2);
                    assert!(max_abs_diff(&got_a, &expected_add) < 2e-2);
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_reference_for_gated_rmsnorm_and_elementwise_ops() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let rows = 4usize;
            let head_dim = 128usize;
            let eps = 1e-6f32;
            let x_vals: Vec<f32> = (0..rows * head_dim)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.15)
                .collect();
            // Include extreme negative BF16 value (-120.0) to prove safe_silu avoids NaN under
            // -fno-fast-math
            let mut z_vals: Vec<bf16> = (0..rows * head_dim)
                .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.2))
                .collect();
            z_vals[0] = bf16::from_f32(-120.0);
            let w_vals: Vec<bf16> = (0..head_dim)
                .map(|i| bf16::from_f32(0.8 + 0.4 * (i as f32 / head_dim as f32)))
                .collect();

            let mut expected = vec![0.0f64; rows * head_dim];
            for r in 0..rows {
                let mut sum_sq = 0.0f64;
                for d in 0..head_dim {
                    let v = f64::from(x_vals[r * head_dim + d]);
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / head_dim as f64 + f64::from(eps)).sqrt();
                for d in 0..head_dim {
                    let xv = f64::from(x_vals[r * head_dim + d]);
                    let zv = f64::from(z_vals[r * head_dim + d].to_f32());
                    let silu_z = if zv < -80.0 {
                        0.0
                    } else {
                        zv / (1.0 + (-zv).exp())
                    };
                    expected[r * head_dim + d] = xv * inv * f64::from(w_vals[d].to_f32()) * silu_z;
                }
            }

            if let (Ok(x_buf), Ok(z_buf), Ok(w_buf), Ok(out), Ok(f32_rt), Ok(bf16_rt)) = (
                ctx.buffer_from_slice(&x_vals),
                ctx.buffer_from_slice(&z_vals),
                ctx.buffer_from_slice(&w_vals),
                ctx.alloc_buffer(rows * head_dim * 2),
                ctx.alloc_buffer(rows * head_dim * 4),
                ctx.alloc_buffer(rows * head_dim * 2),
            ) {
                if let Ok(batch) = ctx.begin_batch() {
                    assert!(
                        encode_rmsnorm_gated_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            z_buf.as_slice(),
                            w_buf.as_slice(),
                            out.as_slice(),
                            rows,
                            head_dim,
                            eps,
                        )
                        .is_ok()
                    );
                    batch.memory_barrier();
                    assert!(
                        encode_bf16_to_f32(
                            &ctx,
                            &batch,
                            out.as_slice(),
                            f32_rt.as_slice(),
                            rows * head_dim,
                        )
                        .is_ok()
                    );
                    batch.memory_barrier();
                    assert!(
                        encode_f32_to_bf16(
                            &ctx,
                            &batch,
                            f32_rt.as_slice(),
                            bf16_rt.as_slice(),
                            rows * head_dim,
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let (Ok(got), Ok(rt)) = (
                    out.read_vec::<bf16>(0, rows * head_dim),
                    bf16_rt.read_vec::<bf16>(0, rows * head_dim),
                ) {
                    assert!(got[0].to_f32().is_finite() && got[0].to_f32() == 0.0);
                    assert!(max_abs_diff(&got, &expected) < 2e-2);
                    assert_eq!(got, rt);
                }
            }

            // Verify ScratchArena failed alloc does not poison the cursor
            if let Ok(arena) = ScratchArena::new(&ctx, 512) {
                assert!(arena.alloc(256).is_ok());
                assert!(arena.alloc(1024).is_err());
                assert!(arena.alloc(256).is_ok());
            }
        }
    }
}

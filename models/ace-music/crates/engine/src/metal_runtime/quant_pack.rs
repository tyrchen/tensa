//! Group-32 INT8/INT4 on-load weight quantization packers and cache integration for
//! `ACE-Music-V1-Flash` (`clade:DES-438`).

use half::bf16;
use rayon::prelude::*;

use crate::metal_runtime::{
    MetalError, MetalResult,
    context::{MetalBuffer, MetalContext},
    loader::LinearWeight,
    quant_cache::QuantCache,
};

/// Fixed quantization group size matching upstream `ACE-Music-V1-Flash` checkpoints.
pub const QUANT_GROUP_SIZE: usize = 32;

pub(crate) fn with_bias(weight: LinearWeight, bias: Option<MetalBuffer>) -> LinearWeight {
    match weight {
        LinearWeight::Bf16 {
            weight,
            in_features,
            out_features,
            ..
        } => LinearWeight::Bf16 {
            weight,
            bias,
            in_features,
            out_features,
        },
        LinearWeight::Int8G32 {
            weight,
            scales,
            q_biases,
            in_features,
            out_features,
            ..
        } => LinearWeight::Int8G32 {
            weight,
            scales,
            q_biases,
            bias,
            in_features,
            out_features,
        },
        LinearWeight::Int4G32 {
            packed,
            scales,
            q_biases,
            in_features,
            out_features,
            ..
        } => LinearWeight::Int4G32 {
            packed,
            scales,
            q_biases,
            bias,
            in_features,
            out_features,
        },
    }
}

pub(crate) fn bytes_to_bf16_vec(bytes: &[u8]) -> MetalResult<Vec<bf16>> {
    let (chunks, rem) = bytes.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(MetalError::Safetensors(
            "BF16 tensor byte length must be even".to_owned(),
        ));
    }
    Ok(chunks.iter().copied().map(bf16::from_le_bytes).collect())
}

fn validate_quant_inputs(
    weights: &[bf16],
    out_features: usize,
    in_features: usize,
    bias: Option<&MetalBuffer>,
) -> MetalResult<()> {
    if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(MetalError::Shape(format!(
            "in_features={in_features} must be a multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    if weights.len() != out_features.saturating_mul(in_features) {
        return Err(MetalError::Shape(format!(
            "weight len {} != {out_features} * {in_features}",
            weights.len()
        )));
    }
    if let Some(b) = bias
        && b.byte_len() < out_features.saturating_mul(2)
    {
        return Err(MetalError::Shape(format!(
            "bias buffer too small: {}B < {}B",
            b.byte_len(),
            out_features.saturating_mul(2)
        )));
    }
    Ok(())
}

/// Quantizes a row-major BF16 weight matrix `[out_features, in_features]` into group-32 affine
/// 8-bit (`LinearWeight::Int8G32`, `w = float(q) * scale + q_bias`, `q in 0..=255`) in parallel
/// across rows via `rayon`.
///
/// # Errors
/// Returns [`MetalError::Shape`] if `in_features` is not a multiple of 32 or slice length
/// mismatches.
pub fn quantize_bf16_to_int8_g32(
    ctx: &MetalContext,
    weights: &[bf16],
    out_features: usize,
    in_features: usize,
    bias: Option<MetalBuffer>,
) -> MetalResult<LinearWeight> {
    quantize_bf16_to_int8_g32_cached(ctx, weights, out_features, in_features, bias, None, "")
}

pub(crate) fn quantize_bf16_to_int8_g32_cached(
    ctx: &MetalContext,
    weights: &[bf16],
    out_features: usize,
    in_features: usize,
    bias: Option<MetalBuffer>,
    cache: Option<&QuantCache>,
    cache_key: &str,
) -> MetalResult<LinearWeight> {
    validate_quant_inputs(weights, out_features, in_features, bias.as_ref())?;
    let groups_per_row = in_features / QUANT_GROUP_SIZE;
    let mut q_weights = vec![0u8; weights.len()];
    let mut scales = vec![bf16::ZERO; out_features.saturating_mul(groups_per_row)];
    let mut q_biases = vec![bf16::ZERO; out_features.saturating_mul(groups_per_row)];

    q_weights
        .par_chunks_exact_mut(in_features)
        .zip(scales.par_chunks_exact_mut(groups_per_row))
        .zip(q_biases.par_chunks_exact_mut(groups_per_row))
        .zip(weights.par_chunks_exact(in_features))
        .try_for_each(|(((q_row, s_row), b_row), w_row)| -> MetalResult<()> {
            for (g, (src_g, dst_g)) in w_row
                .as_chunks::<QUANT_GROUP_SIZE>()
                .0
                .iter()
                .zip(q_row.as_chunks_mut::<QUANT_GROUP_SIZE>().0.iter_mut())
                .enumerate()
            {
                let mut max_abs = 0.0f32;
                for &v in src_g {
                    let f = v.to_f32();
                    if !f.is_finite() {
                        return Err(MetalError::Safetensors(
                            "non-finite BF16 weight encountered during INT8 quantization"
                                .to_owned(),
                        ));
                    }
                    max_abs = max_abs.max(f.abs());
                }
                // Encode symmetric signed `i8` (`-127..=127`) bit-exactly into MLX unsigned
                // affine 8-bit (`u8` in `1..=255`) using `bias = -128.0 * scale` (exact exponent
                // shift in BF16 with zero mantissa rounding so `q = 128` decodes to exact `0.0`).
                let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                let scale_bf16 = bf16::from_f32(scale);
                let eff_scale = scale_bf16.to_f32();
                let bias_bf16 = bf16::from_f32(-128.0 * eff_scale);
                let inv = if max_abs > 0.0 && eff_scale > 0.0 {
                    1.0 / eff_scale
                } else {
                    0.0
                };
                if let Some(slot) = s_row.get_mut(g) {
                    *slot = scale_bf16;
                }
                if let Some(slot) = b_row.get_mut(g) {
                    *slot = bias_bf16;
                }
                for (&v, dst) in src_g.iter().zip(dst_g.iter_mut()) {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        let q_signed = (v.to_f32() * inv).round().clamp(-127.0, 127.0) as i32;
                        *dst = (q_signed + 128) as u8;
                    }
                }
            }
            Ok(())
        })?;

    let weight_buf = ctx.buffer_from_slice(&q_weights)?;
    let scales_buf = ctx.buffer_from_slice(&scales)?;
    let biases_buf = ctx.buffer_from_slice(&q_biases)?;
    if let Some(c) = cache
        && !c.is_hit()
        && !cache_key.is_empty()
    {
        let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = q_biases.iter().flat_map(|v| v.to_le_bytes()).collect();
        c.stage_int8(
            cache_key,
            q_weights,
            s_bytes,
            b_bytes,
            out_features,
            in_features,
        );
    }
    Ok(LinearWeight::Int8G32 {
        weight: weight_buf,
        scales: scales_buf,
        q_biases: biases_buf,
        bias,
        in_features,
        out_features,
    })
}

/// Quantizes a row-major BF16 weight matrix `[out_features, in_features]` into group-32 affine
/// INT4 (`LinearWeight::Int4G32`, `w = float(q) * scale + q_bias`, 8 unsigned nibbles per `u32`)
/// in parallel across rows via `rayon`.
///
/// # Errors
/// Returns [`MetalError::Shape`] if `in_features` is not a multiple of 32 or slice length
/// mismatches.
pub fn quantize_bf16_to_int4_g32(
    ctx: &MetalContext,
    weights: &[bf16],
    out_features: usize,
    in_features: usize,
    bias: Option<MetalBuffer>,
) -> MetalResult<LinearWeight> {
    quantize_bf16_to_int4_g32_cached(ctx, weights, out_features, in_features, bias, None, "")
}

pub(crate) fn quantize_bf16_to_int4_g32_cached(
    ctx: &MetalContext,
    weights: &[bf16],
    out_features: usize,
    in_features: usize,
    bias: Option<MetalBuffer>,
    cache: Option<&QuantCache>,
    cache_key: &str,
) -> MetalResult<LinearWeight> {
    validate_quant_inputs(weights, out_features, in_features, bias.as_ref())?;
    let groups_per_row = in_features / QUANT_GROUP_SIZE;
    let words_per_row = in_features / 8;
    let mut packed = vec![0u32; out_features.saturating_mul(words_per_row)];
    let mut scales = vec![bf16::ZERO; out_features.saturating_mul(groups_per_row)];
    let mut q_biases = vec![bf16::ZERO; out_features.saturating_mul(groups_per_row)];

    packed
        .par_chunks_exact_mut(words_per_row)
        .zip(scales.par_chunks_exact_mut(groups_per_row))
        .zip(q_biases.par_chunks_exact_mut(groups_per_row))
        .zip(weights.par_chunks_exact(in_features))
        .try_for_each(|(((p_row, s_row), b_row), w_row)| -> MetalResult<()> {
            for (g, (src_g, dst_words)) in w_row
                .as_chunks::<QUANT_GROUP_SIZE>()
                .0
                .iter()
                .zip(p_row.as_chunks_mut::<4>().0.iter_mut())
                .enumerate()
            {
                let mut min_v = f32::INFINITY;
                let mut max_v = f32::NEG_INFINITY;
                for &v in src_g {
                    let f = v.to_f32();
                    if !f.is_finite() {
                        return Err(MetalError::Safetensors(
                            "non-finite BF16 weight encountered during INT4 quantization"
                                .to_owned(),
                        ));
                    }
                    min_v = min_v.min(f);
                    max_v = max_v.max(f);
                }
                let span = max_v - min_v;
                let scale_bf16 = bf16::from_f32(if span > 0.0 { span / 15.0 } else { 1.0 });
                let bias_bf16 = bf16::from_f32(min_v);
                let eff_scale = scale_bf16.to_f32();
                let eff_bias = bias_bf16.to_f32();
                let inv = if span > 0.0 && eff_scale > 0.0 {
                    1.0 / eff_scale
                } else {
                    0.0
                };
                if let Some(slot) = s_row.get_mut(g) {
                    *slot = scale_bf16;
                }
                if let Some(slot) = b_row.get_mut(g) {
                    *slot = bias_bf16;
                }
                for (chunk, dst_word) in src_g.as_chunks::<8>().0.iter().zip(dst_words.iter_mut()) {
                    let mut word = 0u32;
                    for (nib, &val) in chunk.iter().enumerate() {
                        let q = ((val.to_f32() - eff_bias) * inv).round().clamp(0.0, 15.0);
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let q_u32 = q as u32;
                        word |= (q_u32 & 0xF) << (nib * 4);
                    }
                    *dst_word = word;
                }
            }
            Ok(())
        })?;

    let packed_buf = ctx.buffer_from_slice(&packed)?;
    let scales_buf = ctx.buffer_from_slice(&scales)?;
    let biases_buf = ctx.buffer_from_slice(&q_biases)?;
    if let Some(c) = cache
        && !c.is_hit()
        && !cache_key.is_empty()
    {
        let p_bytes: Vec<u8> = packed.iter().flat_map(|v| v.to_le_bytes()).collect();
        let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = q_biases.iter().flat_map(|v| v.to_le_bytes()).collect();
        c.stage_int4(
            cache_key,
            p_bytes,
            s_bytes,
            b_bytes,
            out_features,
            in_features,
        );
    }
    Ok(LinearWeight::Int4G32 {
        packed: packed_buf,
        scales: scales_buf,
        q_biases: biases_buf,
        bias,
        in_features,
        out_features,
    })
}

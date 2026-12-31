use tensa_qwen4_backend::{
    Backend, DFlashTopKEntry, DeviceBuffer, MxfpFormat, MxfpWeight, QuantWeight, quantize_mxfp4_cpu,
};

use super::{DFLASH2_MAX_BLOCK, DFlash2WeightFormat, config::DraftLinear};
use crate::engine::error::{EngineError, Result};

pub(super) fn select_unary(
    drafts: usize,
    k: usize,
    topk: &[DFlashTopKEntry],
    probs: &mut [f32; DFLASH2_MAX_BLOCK],
) -> Vec<u32> {
    let mut out = Vec::with_capacity(drafts);
    for p in 0..drafts {
        let best = topk[p * k];
        let mut denom = 0.0_f32;
        for c in 0..k {
            let v = topk[p * k + c].val;
            if v.is_finite() {
                denom += (v - best.val).exp();
            }
        }
        probs[p] = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        out.push(best.id);
    }
    out
}

pub(super) fn select_bpe_prefix_tier(
    seen_max_regular: u32,
    tail_start: u32,
    vocab: u32,
) -> (u32, u32) {
    let tail_len = vocab.saturating_sub(tail_start);
    for tier in [32_768_u32, 49_152, 65_536, 81_920, 98_304, 147_456, 151_680] {
        if seen_max_regular < tier && tier.saturating_add(tail_len).saturating_add(256) <= vocab {
            return (tier, tail_start);
        }
    }
    (0, 0)
}

pub(super) fn slice_quant_rows_range<B: Backend>(
    q: &QuantWeight<B>,
    start_row: u32,
    num_rows: u32,
) -> Result<tensa_qwen4_backend::QuantView<'_, B>> {
    let w_row_bytes = (q.in_dim as usize) * (q.bits as usize) / 8;
    let sb_row_bytes = ((q.in_dim / q.group_size) as usize) * 2;
    let w_off = (start_row as usize) * w_row_bytes;
    let sb_off = (start_row as usize) * sb_row_bytes;
    Ok(tensa_qwen4_backend::QuantView {
        w_q: q.w_q.slice(w_off, (num_rows as usize) * w_row_bytes)?,
        scales: q.scales.slice(sb_off, (num_rows as usize) * sb_row_bytes)?,
        biases: q.biases.slice(sb_off, (num_rows as usize) * sb_row_bytes)?,
        out_dim: num_rows,
        in_dim: q.in_dim,
        bits: q.bits,
        group_size: q.group_size,
    })
}

#[inline]
pub(super) fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16)
}

#[inline]
pub(super) fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7fff);
    (bits.wrapping_add(round) >> 16) as u16
}

pub(super) fn quantize_codebook_sym_i8<B: Backend>(
    ctx: &B,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(B::Buffer, B::Buffer)> {
    let mut q_vals = vec![0_i8; rows * cols];
    let mut scales = vec![0.0_f32; rows];
    let row_bytes = cols * 2;
    for r in 0..rows {
        let src_row = &bf16_bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut amax = 0.0_f32;
        for c in 0..cols {
            let v = bf16_le_to_f32(src_row[2 * c], src_row[2 * c + 1]).abs();
            if v > amax {
                amax = v;
            }
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        scales[r] = sc;
        let dst_row = &mut q_vals[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let v = bf16_le_to_f32(src_row[2 * c], src_row[2 * c + 1]);
            dst_row[c] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    Ok((
        ctx.buffer_from_slice(&q_vals)?,
        ctx.buffer_from_slice(&scales)?,
    ))
}

pub(super) fn build_draft_linear<B: Backend>(
    ctx: &B,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    format: DFlash2WeightFormat,
) -> Result<DraftLinear<B>> {
    let rows_u32 = u32::try_from(rows)
        .map_err(|_| EngineError::InvalidConfig("DFlash2 matrix rows exceed u32".to_owned()))?;
    let cols_u32 = u32::try_from(cols)
        .map_err(|_| EngineError::InvalidConfig("DFlash2 matrix cols exceed u32".to_owned()))?;

    match format {
        DFlash2WeightFormat::Bf16 => Ok(DraftLinear::Bf16 {
            w: ctx.buffer_from_slice(bf16_bytes)?,
            rows: rows_u32,
            cols: cols_u32,
        }),
        DFlash2WeightFormat::Mxfp4 if cols.is_multiple_of(64) && rows >= 8 => {
            let mut f32_vals = Vec::with_capacity(rows * cols);
            let (chunks, _) = bf16_bytes.as_chunks::<2>();
            for &[lo, hi] in chunks {
                f32_vals.push(bf16_le_to_f32(lo, hi));
            }
            let (packed, scales) = quantize_mxfp4_cpu(&f32_vals, rows, cols)?;
            Ok(DraftLinear::Mxfp(MxfpWeight {
                w_q: ctx.buffer_from_slice(&packed)?,
                scales: ctx.buffer_from_slice(&scales)?,
                out_dim: rows_u32,
                in_dim: cols_u32,
                format: MxfpFormat::Mxfp4,
            }))
        }
        DFlash2WeightFormat::Q4Affine | DFlash2WeightFormat::Q8Affine
            if cols.is_multiple_of(64) && rows >= 8 =>
        {
            let bits: u32 = if format == DFlash2WeightFormat::Q4Affine {
                4
            } else {
                8
            };
            let q = quantize_bf16_affine_g64(ctx, bf16_bytes, rows, cols, bits)?;
            Ok(DraftLinear::Affine(q))
        }
        _ => Ok(DraftLinear::Bf16 {
            w: ctx.buffer_from_slice(bf16_bytes)?,
            rows: rows_u32,
            cols: cols_u32,
        }),
    }
}

pub(super) fn quantize_bf16_affine_g64<B: Backend>(
    ctx: &B,
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    bits: u32,
) -> Result<QuantWeight<B>> {
    let g = 64_usize;
    let groups = cols / g;
    let words_per_row = (cols * (bits as usize)) / 32;
    let max_q = ((1_u32 << bits) - 1) as f32;
    let mut w_q = vec![0_u32; rows * words_per_row];
    let mut scales = vec![0_u16; rows * groups];
    let mut biases = vec![0_u16; rows * groups];
    let mut vals = [0.0_f32; 64];

    for r in 0..rows {
        let src_row = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        for gr in 0..groups {
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (i, slot) in vals.iter_mut().enumerate().take(g) {
                let b = (gr * g + i) * 2;
                let v = bf16_le_to_f32(src_row[b], src_row[b + 1]);
                *slot = v;
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
            let b_u16 = f32_to_bf16_bits(min_v);
            let b_f = f32::from_bits(u32::from(b_u16) << 16);
            let span = (max_v - b_f).max(0.0);
            let s_u16 = if span == 0.0 {
                0_u16
            } else {
                f32_to_bf16_bits(span / max_q)
            };
            let s_f = f32::from_bits(u32::from(s_u16) << 16);
            let inv = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
            scales[r * groups + gr] = s_u16;
            biases[r * groups + gr] = b_u16;
            for (i, &v) in vals.iter().enumerate() {
                let c = gr * g + i;
                let qv = ((v - b_f) * inv).round().clamp(0.0, max_q) as u32;
                if bits == 4 {
                    w_q[r * words_per_row + (c / 8)] |= qv << ((c % 8) * 4);
                } else {
                    w_q[r * words_per_row + (c / 4)] |= qv << ((c % 4) * 8);
                }
            }
        }
    }

    Ok(QuantWeight {
        w_q: ctx.buffer_from_slice(&w_q)?,
        scales: ctx.buffer_from_slice(&scales)?,
        biases: ctx.buffer_from_slice(&biases)?,
        out_dim: rows as u32,
        in_dim: cols as u32,
        bits,
        group_size: g as u32,
    })
}

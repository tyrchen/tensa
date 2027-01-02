//! Pre-packed 4-row interleaved Q4 panels, single-vector pre-quantized Q4/Q8 SDOT MatVec,
//! native `pulp` host SIMD quantization kernels, and row-sharded Q4 batch GEMM (`clade:DES-605`).

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_mul, f32x4_splat, i8x16_splat,
    i8x16_sub, i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_extend_high_i16x8,
    i32x4_extend_low_i16x8,
};
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use core::arch::wasm32::{i32x4_relaxed_dot_i8x16_i7x16_add, i32x4_splat};

#[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
use pulp::{Arch, Simd, WithSimd};

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use crate::quant::quantize_activations_group_i8;
use crate::quant::{QuantizedActivationsI8, linear_q4_group_batch, linear_q4_group_vec};
pub use crate::quant_packed_batch::{
    dequant_row_q4_packed, linear_q4_packed_batch, linear_q4_packed_batch_prequant,
    linear_q4_packed_batch_prequant_row_range,
};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::quant_sdot::unpack_q4_u4x16;
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use crate::quant_sdot::{hsum_i32x4, load_i8x16, load_u8x16};

/// 4-row interleaved Q4 weight panel layout `[ceil(out_dim / 4), groups, chunks_per_group, 4, 8]`.
///
/// Turns 4 independent row pointer streams into a **single sequential byte stream** during LLM
/// single-token MatVec (`lm_head [50257, 768]`, `Q/K/V/O/FFN`), maximizing hardware prefetch and
/// L1/L2 cache line utilization.
#[derive(Debug, Clone)]
pub struct PackedQ4Rhs {
    /// Output feature dimension (`out_dim`).
    pub out_dim: usize,
    /// Input feature dimension (`in_dim`, multiple of `group_size`).
    pub in_dim: usize,
    /// Quantization group size (multiple of `16`).
    pub group_size: usize,
    /// Interleaved packed nibbles `[ceil(out_dim / 4) * (in_dim / 2) * 4]`.
    pub packed: Vec<u8>,
    /// Interleaved group scales `[ceil(out_dim / 4) * (in_dim / group_size) * 4]`.
    pub scales: Vec<f32>,
}

/// Packs row-major Q4 weights `w_packed[out_dim, in_dim / 2]` and `scales[out_dim, groups]`
/// into 4-row interleaved panels for sequential cache-friendly MatVec ([`linear_q4_packed_vec`]).
///
/// Requires `in_dim > 0`, `group_size > 0`, `in_dim % group_size == 0`, and `group_size % 16 == 0`.
#[must_use]
pub fn pack_q4_rhs_4row(
    w_packed: &[u8],
    scales: &[f32],
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> PackedQ4Rhs {
    if out_dim == 0
        || in_dim == 0
        || group_size == 0
        || !in_dim.is_multiple_of(group_size)
        || !group_size.is_multiple_of(16)
    {
        return PackedQ4Rhs {
            out_dim: 0,
            in_dim: 0,
            group_size: 0,
            packed: Vec::new(),
            scales: Vec::new(),
        };
    }
    let blocks = out_dim.div_ceil(4);
    let groups = in_dim / group_size;
    let chunks_per_group = group_size / 16;
    let bytes_per_row = in_dim / 2;

    let mut packed = vec![0x88u8; blocks * bytes_per_row * 4];
    let mut packed_scales = vec![0.0f32; blocks * groups * 4];

    for b in 0..blocks {
        let r0 = b * 4;
        let nr = (out_dim - r0).min(4);
        let p_off = b * bytes_per_row * 4;
        let s_off = b * groups * 4;

        for g in 0..groups {
            for lane in 0..nr {
                packed_scales[s_off + g * 4 + lane] = scales[(r0 + lane) * groups + g];
            }
            for dc in 0..chunks_per_group {
                let ci = g * chunks_per_group + dc;
                let dst_chunk = p_off + ci * 32;
                for lane in 0..nr {
                    let src_off = (r0 + lane) * bytes_per_row + ci * 8;
                    packed[dst_chunk + lane * 8..dst_chunk + (lane + 1) * 8]
                        .copy_from_slice(&w_packed[src_off..src_off + 8]);
                }
            }
        }
    }

    PackedQ4Rhs {
        out_dim,
        in_dim,
        group_size,
        packed,
        scales: packed_scales,
    }
}

/// Single-vector MatVec over pre-packed 4-row interleaved Q4 weights (`PackedQ4Rhs`).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn linear_q4_packed_vec(x: &[f32], rhs: &PackedQ4Rhs, bias: Option<&[f32]>, out: &mut [f32]) {
    if rhs.out_dim == 0 || rhs.in_dim == 0 || rhs.group_size == 0 {
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    {
        let groups = rhs.in_dim / rhs.group_size;
        if rhs.in_dim <= 4096 && groups <= 256 {
            let mut x_q = [0i8; 4096];
            let mut x_sc = [0.0f32; 256];
            let mut x_sm = [0i32; 256];
            crate::quant_sdot::quantize_row_group_i8_into(
                &x[..rhs.in_dim],
                rhs.group_size,
                &mut x_q[..rhs.in_dim],
                &mut x_sc[..groups],
                &mut x_sm[..groups],
            );
            linear_q4_packed_vec_sdot_slices(
                &x_q[..rhs.in_dim],
                &x_sc[..groups],
                &x_sm[..groups],
                rhs,
                bias,
                out,
            );
            return;
        }
        let mut xq = QuantizedActivationsI8::default();
        quantize_activations_group_i8(x, rhs.in_dim, 1, rhs.in_dim, rhs.group_size, &mut xq);
        linear_q4_packed_vec_sdot_slices(&xq.data, &xq.scales, &xq.sums8, rhs, bias, out);
    }

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(target_feature = "relaxed-simd")
    ))]
    {
        linear_q4_packed_vec_simd128(x, rhs, bias, out);
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        linear_q4_packed_vec_host(x, rhs, bias, out);
    }
}

/// Single-vector MatVec over pre-packed 4-row Q4 weights reusing pre-quantized `xq` (`t_len == 1`)
/// from [`crate::quant::prepare_q4_activations_i8`] / [`quantize_activations_group_i8`] (zero
/// redundant activation quantization across `Q`, `K`, `V` during autoregressive LLM decoding).
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn linear_q4_packed_vec_prequant(
    x: &[f32],
    xq: &QuantizedActivationsI8,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if rhs.out_dim == 0 || rhs.in_dim == 0 || rhs.group_size == 0 {
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if xq.t_len >= 1
        && xq.in_dim == rhs.in_dim
        && xq.group_size == rhs.group_size
        && xq.data.len() >= rhs.in_dim
    {
        let groups = rhs.in_dim / rhs.group_size;
        linear_q4_packed_vec_sdot_slices(
            &xq.data[..rhs.in_dim],
            &xq.scales[..groups],
            &xq.sums8[..groups],
            rhs,
            bias,
            out,
        );
        return;
    }
    let _ = xq;
    linear_q4_packed_vec(x, rhs, bias, out);
}

/// Single-vector row-major Q4 MatVec reusing pre-quantized `xq` (`t_len == 1`) so `Q`/`K`/`V`
/// single-token LLM decode quantizes `x_norm` only once per layer.
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_group_vec_prequant(
    x: &[f32],
    xq: &QuantizedActivationsI8,
    w_packed: &[u8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if xq.in_dim == 0 || xq.group_size == 0 || out_dim == 0 {
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if xq.t_len >= 1
        && xq.in_dim.is_multiple_of(xq.group_size)
        && xq.group_size.is_multiple_of(16)
        && xq.data.len() >= xq.in_dim
    {
        let groups = xq.in_dim / xq.group_size;
        crate::quant_sdot::linear_q4_group_vec_sdot_inner(
            &xq.data[..xq.in_dim],
            &xq.scales[..groups],
            &xq.sums8[..groups],
            xq.in_dim,
            w_packed,
            scales,
            xq.group_size,
            out_dim,
            bias,
            out,
        );
        return;
    }
    linear_q4_group_vec(
        x,
        xq.in_dim,
        w_packed,
        scales,
        xq.group_size,
        out_dim,
        bias,
        out,
    );
}

/// Row-sharded batch Q4 linear projection operating on output rows `[row_start..row_end)`,
/// enabling lock-free multithreading across `rayon` or WASM Worker threads without duplicating
/// SDOT or tiled-GEMM kernels.
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_group_batch_prequant_row_range(
    x: &[f32],
    x_stride: usize,
    xq: &QuantizedActivationsI8,
    w_packed: &[u8],
    scales: &[f32],
    out_dim: usize,
    row_start: usize,
    row_end: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
    accumulate: bool,
    scratch: &mut Vec<f32>,
) {
    let r_end = row_end.min(out_dim);
    if xq.t_len == 0
        || xq.in_dim == 0
        || xq.group_size == 0
        || row_start >= r_end
        || !xq.in_dim.is_multiple_of(2)
        || !xq.group_size.is_multiple_of(2)
    {
        return;
    }
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if xq.t_len >= 4
        && xq.in_dim.is_multiple_of(xq.group_size)
        && xq.group_size.is_multiple_of(16)
        && xq.data.len() >= xq.t_len * xq.in_dim
    {
        crate::quant_sdot::linear_q4_group_batch_sdot_prequant_range(
            xq, w_packed, scales, out_dim, row_start, r_end, bias, out, accumulate,
        );
        return;
    }

    if row_start == 0 && r_end == out_dim {
        linear_q4_group_batch(
            x,
            x_stride,
            xq.t_len,
            xq.in_dim,
            w_packed,
            scales,
            xq.group_size,
            out_dim,
            bias,
            out,
            accumulate,
            scratch,
        );
        return;
    }

    let sub_rows = r_end - row_start;
    let bytes_per_row = xq.in_dim / 2;
    let groups_per_row = xq.in_dim.div_ceil(xq.group_size);
    let mut sub_out = vec![0.0f32; xq.t_len * sub_rows];
    linear_q4_group_batch(
        x,
        x_stride,
        xq.t_len,
        xq.in_dim,
        &w_packed[row_start * bytes_per_row..r_end * bytes_per_row],
        &scales[row_start * groups_per_row..r_end * groups_per_row],
        xq.group_size,
        sub_rows,
        bias.map(|b| &b[row_start..r_end]),
        &mut sub_out,
        false,
        scratch,
    );
    for t in 0..xq.t_len {
        let src = &sub_out[t * sub_rows..(t + 1) * sub_rows];
        let dst = &mut out[t * out_dim + row_start..t * out_dim + r_end];
        if accumulate {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
fn linear_q4_packed_vec_sdot_slices(
    x_q: &[i8],
    x_scales: &[f32],
    x_sums8: &[i32],
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let groups = rhs.in_dim / rhs.group_size;
    let chunks_per_group = rhs.group_size / 16;
    let blocks = rhs.out_dim.div_ceil(4);
    let block_chunks = groups * chunks_per_group;
    let (x_chunks, _) = x_q.as_chunks::<16>();
    let (w_all_32, _) = rhs.packed.as_chunks::<32>();
    let zero_v = i32x4_splat(0);

    for b in 0..blocks {
        let r0 = b * 4;
        let nr = (rhs.out_dim - r0).min(4);
        let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
        let s_block = &rhs.scales[b * groups * 4..(b + 1) * groups * 4];
        let mut f0 = bias.map_or(0.0, |bs| bs[r0]);
        let mut f1 = if nr > 1 {
            bias.map_or(0.0, |bs| bs[r0 + 1])
        } else {
            0.0
        };
        let mut f2 = if nr > 2 {
            bias.map_or(0.0, |bs| bs[r0 + 2])
        } else {
            0.0
        };
        let mut f3 = if nr > 3 {
            bias.map_or(0.0, |bs| bs[r0 + 3])
        } else {
            0.0
        };

        for g in 0..groups {
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            let (mut a0, mut a1, mut a2, mut a3) = (zero_v, zero_v, zero_v, zero_v);
            for (cx, w32) in x_chunks[c0..c1].iter().zip(&w_block[c0..c1]) {
                let vx = load_i8x16(cx);
                let (w01, w23) = w32.split_at(16);
                let (b0, b1) = w01.split_at(8);
                let (b2, b3) = w23.split_at(8);
                if let (Ok(p0), Ok(p1), Ok(p2), Ok(p3)) = (
                    <&[u8; 8]>::try_from(b0),
                    <&[u8; 8]>::try_from(b1),
                    <&[u8; 8]>::try_from(b2),
                    <&[u8; 8]>::try_from(b3),
                ) {
                    a0 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(p0), a0);
                    a1 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(p1), a1);
                    a2 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(p2), a2);
                    a3 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, unpack_q4_u4x16(p3), a3);
                }
            }
            let xsc = x_scales[g];
            let xs8 = x_sums8[g];
            let gs = &s_block[g * 4..g * 4 + 4];
            f0 = ((hsum_i32x4(a0) - xs8) as f32).mul_add(xsc * gs[0], f0);
            f1 = ((hsum_i32x4(a1) - xs8) as f32).mul_add(xsc * gs[1], f1);
            f2 = ((hsum_i32x4(a2) - xs8) as f32).mul_add(xsc * gs[2], f2);
            f3 = ((hsum_i32x4(a3) - xs8) as f32).mul_add(xsc * gs[3], f3);
        }

        let vals = [f0, f1, f2, f3];
        out[r0..r0 + nr].copy_from_slice(&vals[..nr]);
    }
}

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
fn linear_q4_packed_vec_simd128(
    x: &[f32],
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let groups = rhs.in_dim / rhs.group_size;
    let chunks_per_group = rhs.group_size / 16;
    let blocks = rhs.out_dim.div_ceil(4);
    let block_chunks = groups * chunks_per_group;
    let (x16, _) = x[..rhs.in_dim].as_chunks::<16>();
    let (w_all_32, _) = rhs.packed.as_chunks::<32>();
    let eight = i8x16_splat(8);
    let zero = f32x4_splat(0.0);

    for b in 0..blocks {
        let r0 = b * 4;
        let nr = (rhs.out_dim - r0).min(4);
        let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
        let s_block = &rhs.scales[b * groups * 4..(b + 1) * groups * 4];
        let mut tot = [0.0f32; 4];
        if let Some(bs) = bias {
            tot[..nr].copy_from_slice(&bs[r0..r0 + nr]);
        }
        for g in 0..groups {
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            let mut acc = [zero; 4];
            for (xc, w32) in x16[c0..c1].iter().zip(&w_block[c0..c1]) {
                let xv0 = f32x4(xc[0], xc[1], xc[2], xc[3]);
                let xv1 = f32x4(xc[4], xc[5], xc[6], xc[7]);
                let xv2 = f32x4(xc[8], xc[9], xc[10], xc[11]);
                let xv3 = f32x4(xc[12], xc[13], xc[14], xc[15]);
                for lane in 0..4 {
                    if let Ok(p8) = <&[u8; 8]>::try_from(&w32[lane * 8..(lane + 1) * 8]) {
                        let q = i8x16_sub(unpack_q4_u4x16(p8), eight);
                        let l = i16x8_extend_low_i8x16(q);
                        let h = i16x8_extend_high_i8x16(q);
                        let mut a = acc[lane];
                        a = f32x4_add(
                            a,
                            f32x4_mul(xv0, f32x4_convert_i32x4(i32x4_extend_low_i16x8(l))),
                        );
                        a = f32x4_add(
                            a,
                            f32x4_mul(xv1, f32x4_convert_i32x4(i32x4_extend_high_i16x8(l))),
                        );
                        a = f32x4_add(
                            a,
                            f32x4_mul(xv2, f32x4_convert_i32x4(i32x4_extend_low_i16x8(h))),
                        );
                        a = f32x4_add(
                            a,
                            f32x4_mul(xv3, f32x4_convert_i32x4(i32x4_extend_high_i16x8(h))),
                        );
                        acc[lane] = a;
                    }
                }
            }
            let gs = &s_block[g * 4..g * 4 + 4];
            for lane in 0..nr {
                let s = f32x4_extract_lane::<0>(acc[lane])
                    + f32x4_extract_lane::<1>(acc[lane])
                    + f32x4_extract_lane::<2>(acc[lane])
                    + f32x4_extract_lane::<3>(acc[lane]);
                tot[lane] = s.mul_add(gs[lane], tot[lane]);
            }
        }
        out[r0..r0 + nr].copy_from_slice(&tot[..nr]);
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn linear_q4_packed_vec_host(x: &[f32], rhs: &PackedQ4Rhs, bias: Option<&[f32]>, out: &mut [f32]) {
    let groups = rhs.in_dim / rhs.group_size;
    let chunks_per_group = rhs.group_size / 16;
    let blocks = rhs.out_dim.div_ceil(4);
    let block_chunks = groups * chunks_per_group;
    let (x16, _) = x[..rhs.in_dim].as_chunks::<16>();
    let (w_all_32, _) = rhs.packed.as_chunks::<32>();

    for b in 0..blocks {
        let r0 = b * 4;
        let nr = (rhs.out_dim - r0).min(4);
        let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
        let s_block = &rhs.scales[b * groups * 4..(b + 1) * groups * 4];
        let mut tot = [0.0f32; 4];
        if let Some(bs) = bias {
            tot[..nr].copy_from_slice(&bs[r0..r0 + nr]);
        }
        for g in 0..groups {
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            let mut g_acc = [0.0f32; 4];
            for (xc, w32) in x16[c0..c1].iter().zip(&w_block[c0..c1]) {
                for lane in 0..nr {
                    let w8 = &w32[lane * 8..(lane + 1) * 8];
                    let mut a = g_acc[lane];
                    for (bi, &byte) in w8.iter().enumerate() {
                        let q0 = ((byte & 0x0f) as i32 - 8) as f32;
                        let q1 = ((byte >> 4) as i32 - 8) as f32;
                        a = xc[bi * 2].mul_add(q0, a);
                        a = xc[bi * 2 + 1].mul_add(q1, a);
                    }
                    g_acc[lane] = a;
                }
            }
            let gs = &s_block[g * 4..g * 4 + 4];
            for lane in 0..nr {
                tot[lane] = g_acc[lane].mul_add(gs[lane], tot[lane]);
            }
        }
        out[r0..r0 + nr].copy_from_slice(&tot[..nr]);
    }
}

/// Relaxed-SIMD `SDOT`/`VNNI` 4-row unrolled single-vector per-channel INT8 MatVec (`t_len = 1`).
/// Uses stack buffer for `in_dim <= 4096` (zero heap allocations).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q8_per_channel_vec_sdot(
    x: &[f32],
    in_dim: usize,
    w_i8: &[i8],
    scales: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in &x[..in_dim] {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    let range = mx - mn;
    let x_sc = if range > 1e-30 {
        range * (1.0 / 127.0)
    } else {
        0.0
    };
    let inv = if range > 1e-30 { 127.0 / range } else { 0.0 };

    let mut stack_buf = [0u8; 4096];
    let mut heap_buf = Vec::new();
    let x_u7: &mut [u8] = if in_dim <= 4096 {
        &mut stack_buf[..in_dim]
    } else {
        heap_buf.resize(in_dim, 0);
        &mut heap_buf[..in_dim]
    };
    if range > 1e-30 {
        for (d, &v) in x_u7.iter_mut().zip(&x[..in_dim]) {
            *d = ((v - mn) * inv).round_ties_even().clamp(0.0, 127.0) as u8;
        }
    }

    let (xc, xr) = x_u7.as_chunks::<16>();
    let zero_v = i32x4_splat(0);
    let mut r = 0usize;
    while r + 4 <= out_dim {
        let w0 = &w_i8[r * in_dim..(r + 1) * in_dim];
        let w1 = &w_i8[(r + 1) * in_dim..(r + 2) * in_dim];
        let w2 = &w_i8[(r + 2) * in_dim..(r + 3) * in_dim];
        let w3 = &w_i8[(r + 3) * in_dim..(r + 4) * in_dim];
        let (ws0, ws1, ws2, ws3) = (scales[r], scales[r + 1], scales[r + 2], scales[r + 3]);
        let (b0, b1, b2, b3) = match bias {
            Some(bs) => (bs[r], bs[r + 1], bs[r + 2], bs[r + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        let wsum0 = (w0.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws0;
        let wsum1 = (w1.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws1;
        let wsum2 = (w2.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws2;
        let wsum3 = (w3.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws3;
        let (wc0, wr0) = w0.as_chunks::<16>();
        let (wc1, wr1) = w1.as_chunks::<16>();
        let (wc2, wr2) = w2.as_chunks::<16>();
        let (wc3, wr3) = w3.as_chunks::<16>();

        let (mut a0, mut a1, mut a2, mut a3) = (zero_v, zero_v, zero_v, zero_v);
        for (cx, (((cw0, cw1), cw2), cw3)) in xc.iter().zip(wc0.iter().zip(wc1).zip(wc2).zip(wc3)) {
            let vx = load_u8x16(cx);
            a0 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw0), vx, a0);
            a1 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw1), vx, a1);
            a2 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw2), vx, a2);
            a3 = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw3), vx, a3);
        }
        let mut s = [
            hsum_i32x4(a0),
            hsum_i32x4(a1),
            hsum_i32x4(a2),
            hsum_i32x4(a3),
        ];
        for i in 0..wr0.len() {
            let xi = i32::from(xr[i]);
            s[0] += i32::from(wr0[i]) * xi;
            s[1] += i32::from(wr1[i]) * xi;
            s[2] += i32::from(wr2[i]) * xi;
            s[3] += i32::from(wr3[i]) * xi;
        }
        out[r] = (s[0] as f32).mul_add(x_sc * ws0, mn.mul_add(wsum0, b0));
        out[r + 1] = (s[1] as f32).mul_add(x_sc * ws1, mn.mul_add(wsum1, b1));
        out[r + 2] = (s[2] as f32).mul_add(x_sc * ws2, mn.mul_add(wsum2, b2));
        out[r + 3] = (s[3] as f32).mul_add(x_sc * ws3, mn.mul_add(wsum3, b3));
        r += 4;
    }
    while r < out_dim {
        let w_row = &w_i8[r * in_dim..(r + 1) * in_dim];
        let ws = scales[r];
        let b_val = bias.map_or(0.0, |bs| bs[r]);
        let w_sum_f = (w_row.iter().map(|&q| i32::from(q)).sum::<i32>() as f32) * ws;
        let (wc, wr) = w_row.as_chunks::<16>();
        let mut at = zero_v;
        for (cw, cx) in wc.iter().zip(xc.iter()) {
            at = i32x4_relaxed_dot_i8x16_i7x16_add(load_i8x16(cw), load_u8x16(cx), at);
        }
        let mut st = hsum_i32x4(at);
        for (&wi, &xi) in wr.iter().zip(xr.iter()) {
            st += i32::from(wi) * i32::from(xi);
        }
        out[r] = (st as f32).mul_add(x_sc * ws, mn.mul_add(w_sum_f, b_val));
        r += 1;
    }
}

/// Native `pulp` runtime SIMD (AVX2+FMA / NEON) `dot(x, w_i8)`.
#[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
#[inline]
pub(crate) fn dot_f32_i8_pulp(x: &[f32], w: &[i8]) -> f32 {
    struct DotI8<'a>(&'a [f32], &'a [i8]);
    impl WithSimd for DotI8<'_> {
        type Output = f32;

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> f32 {
            let n = self.0.len().min(self.1.len());
            let mut buf = [0.0f32; 64];
            let mut acc = simd.splat_f32s(0.0);
            let mut tail = 0.0f32;
            let mut i = 0usize;
            while i + 64 <= n {
                for j in 0..64 {
                    buf[j] = f32::from(self.1[i + j]);
                }
                let (xs, xt) = S::as_simd_f32s(&self.0[i..i + 64]);
                let (ws, wt) = S::as_simd_f32s(&buf);
                for (&xv, &wv) in xs.iter().zip(ws.iter()) {
                    acc = simd.mul_add_f32s(xv, wv, acc);
                }
                for (&xv, &wv) in xt.iter().zip(wt.iter()) {
                    tail = xv.mul_add(wv, tail);
                }
                i += 64;
            }
            let mut sum = simd.reduce_sum_f32s(acc) + tail;
            for j in i..n {
                sum = self.0[j].mul_add(f32::from(self.1[j]), sum);
            }
            sum
        }
    }
    Arch::new().dispatch(DotI8(x, w))
}

/// Native `pulp` runtime SIMD (AVX2+FMA / NEON) single-vector Q4 group MatVec.
#[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q4_group_vec_pulp(
    x: &[f32],
    in_dim: usize,
    w_packed: &[u8],
    scales: &[f32],
    group_size: usize,
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    struct Q4VecPulp<'a> {
        x: &'a [f32],
        in_dim: usize,
        w_packed: &'a [u8],
        scales: &'a [f32],
        group_size: usize,
        out_dim: usize,
        bias: Option<&'a [f32]>,
        out: &'a mut [f32],
    }
    impl WithSimd for Q4VecPulp<'_> {
        type Output = ();

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) {
            let bytes_per_row = self.in_dim / 2;
            let groups_per_row = self.in_dim.div_ceil(self.group_size);
            let mut buf = [0.0f32; 64];
            for r in 0..self.out_dim {
                let row = &self.w_packed[r * bytes_per_row..(r + 1) * bytes_per_row];
                let s_row = &self.scales[r * groups_per_row..(r + 1) * groups_per_row];
                let mut total = self.bias.map_or(0.0, |bs| bs[r]);
                for (g, &sc) in s_row.iter().enumerate() {
                    let k0 = g * self.group_size;
                    let k1 = (k0 + self.group_size).min(self.in_dim);
                    let mut acc = simd.splat_f32s(0.0);
                    let mut tail = 0.0f32;
                    let mut k = k0;
                    while k + 64 <= k1 {
                        let b_off = k >> 1;
                        for bi in 0..32 {
                            let byte = row[b_off + bi];
                            buf[bi * 2] = ((byte & 0x0f) as i32 - 8) as f32;
                            buf[bi * 2 + 1] = ((byte >> 4) as i32 - 8) as f32;
                        }
                        let (xs, xt) = S::as_simd_f32s(&self.x[k..k + 64]);
                        let (ws, wt) = S::as_simd_f32s(&buf);
                        for (&xv, &wv) in xs.iter().zip(ws.iter()) {
                            acc = simd.mul_add_f32s(xv, wv, acc);
                        }
                        for (&xv, &wv) in xt.iter().zip(wt.iter()) {
                            tail = xv.mul_add(wv, tail);
                        }
                        k += 64;
                    }
                    let mut g_acc = simd.reduce_sum_f32s(acc) + tail;
                    while k + 1 < k1 {
                        let byte = row[k >> 1];
                        g_acc = self.x[k].mul_add(((byte & 0x0f) as i32 - 8) as f32, g_acc);
                        g_acc = self.x[k + 1].mul_add(((byte >> 4) as i32 - 8) as f32, g_acc);
                        k += 2;
                    }
                    total = g_acc.mul_add(sc, total);
                }
                self.out[r] = total;
            }
        }
    }
    Arch::new().dispatch(Q4VecPulp {
        x,
        in_dim,
        w_packed,
        scales,
        group_size,
        out_dim,
        bias,
        out,
    });
}

/// Baseline WASM32 SIMD128 2-row unrolled 16-nibble vectorized single-vector Q4 MatVec (`t_len =
/// 1`) with bounds-check-free zipped slices and single-instruction `v128.load64_zero` unpacks.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_q4_group_vec_simd128(
    x: &[f32],
    in_dim: usize,
    w_packed: &[u8],
    scales: &[f32],
    group_size: usize,
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let groups_per_row = in_dim / group_size;
    let bytes_per_row = in_dim / 2;
    let chunks_per_group = group_size / 16;
    let eight = i8x16_splat(8);
    let zero = f32x4_splat(0.0);
    let (x16, _) = x[..in_dim].as_chunks::<16>();

    let mut r = 0usize;
    while r + 2 <= out_dim {
        let (w0, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let (w1, _) = w_packed[(r + 1) * bytes_per_row..(r + 2) * bytes_per_row].as_chunks::<8>();
        let s0 = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let s1 = &scales[(r + 1) * groups_per_row..(r + 2) * groups_per_row];
        let mut t0 = bias.map_or(0.0, |bs| bs[r]);
        let mut t1 = bias.map_or(0.0, |bs| bs[r + 1]);
        for g in 0..groups_per_row {
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            let (mut a00, mut a01, mut a10, mut a11) = (zero, zero, zero, zero);
            for (xc, (cw0, cw1)) in x16[c0..c1].iter().zip(w0[c0..c1].iter().zip(&w1[c0..c1])) {
                let xv0 = f32x4(xc[0], xc[1], xc[2], xc[3]);
                let xv1 = f32x4(xc[4], xc[5], xc[6], xc[7]);
                let xv2 = f32x4(xc[8], xc[9], xc[10], xc[11]);
                let xv3 = f32x4(xc[12], xc[13], xc[14], xc[15]);
                let q0 = i8x16_sub(unpack_q4_u4x16(cw0), eight);
                let (l0, h0) = (i16x8_extend_low_i8x16(q0), i16x8_extend_high_i8x16(q0));
                a00 = f32x4_add(
                    a00,
                    f32x4_mul(xv0, f32x4_convert_i32x4(i32x4_extend_low_i16x8(l0))),
                );
                a01 = f32x4_add(
                    a01,
                    f32x4_mul(xv1, f32x4_convert_i32x4(i32x4_extend_high_i16x8(l0))),
                );
                a00 = f32x4_add(
                    a00,
                    f32x4_mul(xv2, f32x4_convert_i32x4(i32x4_extend_low_i16x8(h0))),
                );
                a01 = f32x4_add(
                    a01,
                    f32x4_mul(xv3, f32x4_convert_i32x4(i32x4_extend_high_i16x8(h0))),
                );
                let q1 = i8x16_sub(unpack_q4_u4x16(cw1), eight);
                let (l1, h1) = (i16x8_extend_low_i8x16(q1), i16x8_extend_high_i8x16(q1));
                a10 = f32x4_add(
                    a10,
                    f32x4_mul(xv0, f32x4_convert_i32x4(i32x4_extend_low_i16x8(l1))),
                );
                a11 = f32x4_add(
                    a11,
                    f32x4_mul(xv1, f32x4_convert_i32x4(i32x4_extend_high_i16x8(l1))),
                );
                a10 = f32x4_add(
                    a10,
                    f32x4_mul(xv2, f32x4_convert_i32x4(i32x4_extend_low_i16x8(h1))),
                );
                a11 = f32x4_add(
                    a11,
                    f32x4_mul(xv3, f32x4_convert_i32x4(i32x4_extend_high_i16x8(h1))),
                );
            }
            let (sv0, sv1) = (f32x4_add(a00, a01), f32x4_add(a10, a11));
            let g0 = f32x4_extract_lane::<0>(sv0)
                + f32x4_extract_lane::<1>(sv0)
                + f32x4_extract_lane::<2>(sv0)
                + f32x4_extract_lane::<3>(sv0);
            let g1 = f32x4_extract_lane::<0>(sv1)
                + f32x4_extract_lane::<1>(sv1)
                + f32x4_extract_lane::<2>(sv1)
                + f32x4_extract_lane::<3>(sv1);
            t0 = g0.mul_add(s0[g], t0);
            t1 = g1.mul_add(s1[g], t1);
        }
        out[r] = t0;
        out[r + 1] = t1;
        r += 2;
    }
    while r < out_dim {
        let (w_c, _) = w_packed[r * bytes_per_row..(r + 1) * bytes_per_row].as_chunks::<8>();
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let mut total = bias.map_or(0.0, |bs| bs[r]);
        for (g, &sc) in s_row.iter().enumerate() {
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            let (mut acc0, mut acc1) = (zero, zero);
            for (xc, cw) in x16[c0..c1].iter().zip(&w_c[c0..c1]) {
                let q = i8x16_sub(unpack_q4_u4x16(cw), eight);
                let (lo16, hi16) = (i16x8_extend_low_i8x16(q), i16x8_extend_high_i8x16(q));
                let xv0 = f32x4(xc[0], xc[1], xc[2], xc[3]);
                let xv1 = f32x4(xc[4], xc[5], xc[6], xc[7]);
                let xv2 = f32x4(xc[8], xc[9], xc[10], xc[11]);
                let xv3 = f32x4(xc[12], xc[13], xc[14], xc[15]);
                acc0 = f32x4_add(
                    acc0,
                    f32x4_mul(xv0, f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo16))),
                );
                acc1 = f32x4_add(
                    acc1,
                    f32x4_mul(xv1, f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo16))),
                );
                acc0 = f32x4_add(
                    acc0,
                    f32x4_mul(xv2, f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi16))),
                );
                acc1 = f32x4_add(
                    acc1,
                    f32x4_mul(xv3, f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi16))),
                );
            }
            let sv = f32x4_add(acc0, acc1);
            let gs = f32x4_extract_lane::<0>(sv)
                + f32x4_extract_lane::<1>(sv)
                + f32x4_extract_lane::<2>(sv)
                + f32x4_extract_lane::<3>(sv);
            total = gs.mul_add(sc, total);
        }
        out[r] = total;
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{
        linear_q4_group_batch, prepare_q4_activations_i8, quantize_activations_group_i8,
    };

    #[test]
    fn packed_q4_4row_and_row_range_match_reference() {
        let (out_dim, in_dim, group_size) = (11usize, 64usize, 32usize);
        let groups = in_dim / group_size;
        let w_packed: Vec<u8> = (0..out_dim * (in_dim / 2))
            .map(|i| (((i * 7 + 3) & 0x0f) | (((i * 11 + 5) & 0x0f) << 4)) as u8)
            .collect();
        let scales: Vec<f32> = (0..out_dim * groups)
            .map(|i| 0.02 + (i % 7) as f32 * 0.01)
            .collect();
        let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.05 - 0.2).collect();
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();

        let mut ref_vec = vec![0.0f32; out_dim];
        linear_q4_group_vec(
            &x,
            in_dim,
            &w_packed,
            &scales,
            group_size,
            out_dim,
            Some(&bias),
            &mut ref_vec,
        );

        let packed = pack_q4_rhs_4row(&w_packed, &scales, out_dim, in_dim, group_size);
        let mut got_packed = vec![0.0f32; out_dim];
        linear_q4_packed_vec(&x, &packed, Some(&bias), &mut got_packed);

        let mut xq = QuantizedActivationsI8::default();
        quantize_activations_group_i8(&x, in_dim, 1, in_dim, group_size, &mut xq);
        let mut got_preq = vec![0.0f32; out_dim];
        linear_q4_packed_vec_prequant(&x, &xq, &packed, Some(&bias), &mut got_preq);
        let mut got_vec_preq = vec![0.0f32; out_dim];
        linear_q4_group_vec_prequant(
            &x,
            &xq,
            &w_packed,
            &scales,
            out_dim,
            Some(&bias),
            &mut got_vec_preq,
        );

        for i in 0..out_dim {
            assert!((got_packed[i] - ref_vec[i]).abs() < 1e-4, "packed[{i}]");
            assert!((got_preq[i] - ref_vec[i]).abs() < 1e-4, "preq[{i}]");
            assert!((got_vec_preq[i] - ref_vec[i]).abs() < 1e-4, "vpreq[{i}]");
        }

        // Verify row-range sharding matches full batch
        let t_len = 6usize;
        let x_batch: Vec<f32> = (0..t_len * in_dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.15)
            .collect();
        let mut ref_batch = vec![0.0f32; t_len * out_dim];
        let mut scratch = Vec::new();
        linear_q4_group_batch(
            &x_batch,
            in_dim,
            t_len,
            in_dim,
            &w_packed,
            &scales,
            group_size,
            out_dim,
            Some(&bias),
            &mut ref_batch,
            false,
            &mut scratch,
        );
        let mut xq_b = QuantizedActivationsI8::default();
        prepare_q4_activations_i8(&x_batch, in_dim, t_len, in_dim, group_size, &mut xq_b);
        let mut sharded = vec![0.0f32; t_len * out_dim];
        linear_q4_group_batch_prequant_row_range(
            &x_batch,
            in_dim,
            &xq_b,
            &w_packed,
            &scales,
            out_dim,
            0,
            4,
            Some(&bias),
            &mut sharded,
            false,
            &mut scratch,
        );
        linear_q4_group_batch_prequant_row_range(
            &x_batch,
            in_dim,
            &xq_b,
            &w_packed,
            &scales,
            out_dim,
            4,
            out_dim,
            Some(&bias),
            &mut sharded,
            false,
            &mut scratch,
        );
        for (i, (&g, &r)) in sharded.iter().zip(&ref_batch).enumerate() {
            assert!((g - r).abs() < 1e-4, "sharded[{i}]: {g} vs {r}");
        }
    }
}

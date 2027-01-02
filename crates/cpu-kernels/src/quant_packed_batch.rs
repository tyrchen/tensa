//! Pre-packed 4-row interleaved Q4 single-row dequantization and register-tiled 4-row × 4-token
//! batched GEMM microkernels (`clade:DES-605`).
//!
//! Enables models with tied embeddings / output heads or batched prefill (`SmolLM2`, `ViT`,
//! `BERT`, `Depth-Anything`, `MobileSAM`, `TinyCLIP`) to store only a single [`PackedQ4Rhs`]
//! weight buffer (zero duplicate row-major `q_data`) while amortizing 4-bit nibble unpacking 4×
//! across token tiles on `wasm32+relaxed-simd`, baseline `wasm32+simd128`, and native host CPUs.

#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use core::arch::wasm32::i32x4_relaxed_dot_i8x16_i7x16_add;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_mul, f32x4_splat, i8x16_splat, i8x16_sub,
    i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_add, i32x4_extend_high_i16x8,
    i32x4_extend_low_i16x8, i32x4_shuffle, i32x4_splat, i32x4_sub, u8x16_shr, u8x16_shuffle,
    u8x16_splat, u64x2, v128, v128_and,
};
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
use core::arch::wasm32::{
    i16x8_add, i16x8_extmul_high_i8x16, i16x8_extmul_low_i8x16, i16x8_splat,
    i32x4_extadd_pairwise_i16x8,
};

#[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
use pulp::{Arch, Simd, WithSimd};

#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(feature = "pulp", not(target_arch = "wasm32"))
)))]
use crate::quant_i8::dot_i8_chunk16;
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
use crate::quant_packed::linear_q4_packed_vec_prequant;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::{
    quant_i8::load_i8x16_unaligned,
    quant_sdot::unpack_q4_u4x16,
    simd::{fma_x4, store_v4},
};
use crate::{
    quant_packed::{PackedQ4Rhs, linear_q4_packed_vec},
    quant_sdot::{QuantizedActivationsI8, quantize_activations_group_i8},
};

/// L1D-friendly token tile width (multiple of 4) so quantized activations stay cache-resident
/// while streaming `PackedQ4Rhs` panels sequentially through L2.
const T_TILE: usize = 64;

/// Maximum `i16x8` chunk count per flush (`8 * 2 * 128 * 15 = 30,720 <= i16::MAX`), guaranteeing
/// overflow-free `i16x8_extmul` accumulation on baseline `wasm32+simd128`.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
const MAX_I16_CHUNKS: usize = 8;

/// Dequantizes a single row `row` of `f32` weights directly from a 4-row interleaved
/// [`PackedQ4Rhs`] into `dst[..rhs.in_dim]`.
///
/// Produces bit-for-bit identical output to [`crate::quant::dequant_row_q4_group`] across all
/// rows (including tail rows when `rhs.out_dim % 4 != 0`), allowing tied embedding and output
/// head layers to share a single `PackedQ4Rhs` without storing duplicate row-major `q_data`.
///
/// # Examples
///
/// ```
/// use tensa_cpu_kernels::quant::{
///     dequant_row_q4_group, dequant_row_q4_packed, pack_q4_rhs_4row,
/// };
///
/// let w_packed = vec![0x97u8; 5 * 16];
/// let scales = vec![0.25f32; 5 * 2];
/// let rhs = pack_q4_rhs_4row(&w_packed, &scales, 5, 32, 16);
/// let mut got = [0.0f32; 32];
/// let mut expected = [0.0f32; 32];
/// dequant_row_q4_packed(&rhs, 4, &mut got);
/// dequant_row_q4_group(&w_packed[4 * 16..5 * 16], &scales[4 * 2..5 * 2], 32, 16, &mut expected);
/// assert_eq!(got, expected);
/// ```
pub fn dequant_row_q4_packed(rhs: &PackedQ4Rhs, row: usize, dst: &mut [f32]) {
    if rhs.out_dim == 0
        || rhs.in_dim == 0
        || rhs.group_size == 0
        || row >= rhs.out_dim
        || dst.len() < rhs.in_dim
        || !rhs.in_dim.is_multiple_of(rhs.group_size)
        || !rhs.group_size.is_multiple_of(16)
    {
        return;
    }
    let blocks = rhs.out_dim.div_ceil(4);
    let groups = rhs.in_dim / rhs.group_size;
    let chunks_per_group = rhs.group_size / 16;
    let bytes_per_row = rhs.in_dim / 2;
    let block_chunks = groups * chunks_per_group;
    if rhs.packed.len() < blocks * bytes_per_row * 4 || rhs.scales.len() < blocks * groups * 4 {
        return;
    }

    let b = row / 4;
    let lane = row % 4;
    let lane_off = lane * 8;
    let (w_all_32, _) = rhs.packed.as_chunks::<32>();
    let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
    let s_block = &rhs.scales[b * groups * 4..(b + 1) * groups * 4];
    let (dst16, _) = dst[..rhs.in_dim].as_chunks_mut::<16>();

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let eight = i8x16_splat(8);
        for g in 0..groups {
            let vsc = f32x4_splat(s_block[g * 4 + lane]);
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            for (d16, w32) in dst16[c0..c1].iter_mut().zip(&w_block[c0..c1]) {
                if let Ok(p8) = <&[u8; 8]>::try_from(&w32[lane_off..lane_off + 8]) {
                    let q = i8x16_sub(unpack_q4_u4x16(p8), eight);
                    let lo16 = i16x8_extend_low_i8x16(q);
                    let hi16 = i16x8_extend_high_i8x16(q);
                    let f0 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo16)), vsc);
                    let f1 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo16)), vsc);
                    let f2 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi16)), vsc);
                    let f3 = f32x4_mul(f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi16)), vsc);
                    let (d4, _) = d16.as_chunks_mut::<4>();
                    store_v4(&mut d4[0], f0);
                    store_v4(&mut d4[1], f1);
                    store_v4(&mut d4[2], f2);
                    store_v4(&mut d4[3], f3);
                }
            }
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for g in 0..groups {
            let sc = s_block[g * 4 + lane];
            let c0 = g * chunks_per_group;
            let c1 = c0 + chunks_per_group;
            for (d16, w32) in dst16[c0..c1].iter_mut().zip(&w_block[c0..c1]) {
                let p8 = &w32[lane_off..lane_off + 8];
                for (bi, &byte) in p8.iter().enumerate() {
                    d16[bi * 2] = ((byte & 0x0f) as i32 - 8) as f32 * sc;
                    d16[bi * 2 + 1] = ((byte >> 4) as i32 - 8) as f32 * sc;
                }
            }
        }
    }
}

/// Batched Q4 linear projection directly over pre-packed 4-row interleaved weights
/// ([`PackedQ4Rhs`]), quantizing `x[seq_len, rhs.in_dim]` into `xq_scratch` and writing
/// `out[seq_len, rhs.out_dim]`.
///
/// Fast-paths `seq_len == 1` directly into [`linear_q4_packed_vec`] without touching `xq_scratch`.
///
/// # Examples
///
/// ```
/// use tensa_cpu_kernels::quant::{
///     QuantizedActivationsI8, linear_q4_packed_batch, pack_q4_rhs_4row,
/// };
///
/// let w_packed = vec![0x97u8; 4 * 16];
/// let scales = vec![0.1f32; 4 * 2];
/// let rhs = pack_q4_rhs_4row(&w_packed, &scales, 4, 32, 16);
/// let x = vec![0.5f32; 4 * 32];
/// let mut out = vec![0.0f32; 4 * 4];
/// let mut xq = QuantizedActivationsI8::default();
/// linear_q4_packed_batch(&x, 4, &rhs, None, &mut out, &mut xq);
/// assert!(out.iter().all(|v| v.is_finite()));
/// ```
pub fn linear_q4_packed_batch(
    x: &[f32],
    seq_len: usize,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
    xq_scratch: &mut QuantizedActivationsI8,
) {
    if seq_len == 0
        || rhs.out_dim == 0
        || rhs.in_dim == 0
        || rhs.group_size == 0
        || x.len() < seq_len * rhs.in_dim
        || out.len() < seq_len * rhs.out_dim
    {
        return;
    }
    if seq_len == 1 {
        linear_q4_packed_vec(&x[..rhs.in_dim], rhs, bias, &mut out[..rhs.out_dim]);
        return;
    }
    quantize_activations_group_i8(
        x,
        rhs.in_dim,
        seq_len,
        rhs.in_dim,
        rhs.group_size,
        xq_scratch,
    );
    linear_q4_packed_batch_prequant(xq_scratch, rhs, bias, out);
}

/// Batched Q4 linear projection directly over pre-packed 4-row interleaved weights
/// ([`PackedQ4Rhs`]) reusing pre-quantized INT8 activations `xq` populated by
/// [`quantize_activations_group_i8`].
///
/// Unpacks each 4-row weight panel once per 4-token tile on `wasm32+relaxed-simd`, baseline
/// `wasm32+simd128`, and native host CPUs.
///
/// # Examples
///
/// ```
/// use tensa_cpu_kernels::quant::{
///     QuantizedActivationsI8, linear_q4_packed_batch_prequant, pack_q4_rhs_4row,
///     quantize_activations_group_i8,
/// };
///
/// let w_packed = vec![0x97u8; 4 * 16];
/// let scales = vec![0.1f32; 4 * 2];
/// let rhs = pack_q4_rhs_4row(&w_packed, &scales, 4, 32, 16);
/// let x = vec![0.5f32; 4 * 32];
/// let mut xq = QuantizedActivationsI8::default();
/// quantize_activations_group_i8(&x, 32, 4, 32, 16, &mut xq);
/// let mut out = vec![0.0f32; 4 * 4];
/// linear_q4_packed_batch_prequant(&xq, &rhs, None, &mut out);
/// assert!(out.iter().all(|v| v.is_finite()));
/// ```
#[inline]
pub fn linear_q4_packed_batch_prequant(
    xq: &QuantizedActivationsI8,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    if xq.t_len == 1
        && rhs.out_dim > 0
        && rhs.in_dim > 0
        && rhs.group_size > 0
        && xq.in_dim == rhs.in_dim
        && xq.group_size == rhs.group_size
        && xq.data.len() >= rhs.in_dim
        && xq.scales.len() >= rhs.in_dim / rhs.group_size
        && xq.sums8.len() >= rhs.in_dim / rhs.group_size
        && out.len() >= rhs.out_dim
    {
        linear_q4_packed_vec_prequant(&[], xq, rhs, bias, &mut out[..rhs.out_dim]);
        return;
    }
    linear_q4_packed_batch_prequant_row_range(xq, rhs, bias, out, 0, rhs.out_dim);
}

/// Lock-free row-sharded batched Q4 linear projection directly over [`PackedQ4Rhs`], computing
/// output rows `[row_start..row_end.min(rhs.out_dim))` into `out[t * rhs.out_dim + r]`.
///
/// Requires `xq` to have been quantized with [`quantize_activations_group_i8`]. Arbitrary
/// non-multiple-of-4 `row_start` and `row_end` boundaries are supported without writing outside
/// `[row_start..row_end)`, enabling race-free sharding across `rayon` or WebAssembly Workers.
///
/// # Examples
///
/// ```
/// use tensa_cpu_kernels::quant::{
///     QuantizedActivationsI8, linear_q4_packed_batch_prequant,
///     linear_q4_packed_batch_prequant_row_range, pack_q4_rhs_4row, quantize_activations_group_i8,
/// };
///
/// let w_packed = vec![0x97u8; 7 * 16];
/// let scales = vec![0.1f32; 7 * 2];
/// let rhs = pack_q4_rhs_4row(&w_packed, &scales, 7, 32, 16);
/// let x = vec![0.5f32; 5 * 32];
/// let mut xq = QuantizedActivationsI8::default();
/// quantize_activations_group_i8(&x, 32, 5, 32, 16, &mut xq);
/// let mut full = vec![0.0f32; 5 * 7];
/// let mut sharded = vec![0.0f32; 5 * 7];
/// linear_q4_packed_batch_prequant(&xq, &rhs, None, &mut full);
/// linear_q4_packed_batch_prequant_row_range(&xq, &rhs, None, &mut sharded, 0, 3);
/// linear_q4_packed_batch_prequant_row_range(&xq, &rhs, None, &mut sharded, 3, 7);
/// assert_eq!(full, sharded);
/// ```
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub fn linear_q4_packed_batch_prequant_row_range(
    xq: &QuantizedActivationsI8,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
    row_start: usize,
    row_end: usize,
) {
    let seq_len = xq.t_len;
    let out_dim = rhs.out_dim;
    let in_dim = rhs.in_dim;
    let group_size = rhs.group_size;
    let r_end = row_end.min(out_dim);
    if seq_len == 0
        || out_dim == 0
        || in_dim == 0
        || group_size == 0
        || row_start >= r_end
        || xq.in_dim != in_dim
        || xq.group_size != group_size
        || !in_dim.is_multiple_of(group_size)
        || !group_size.is_multiple_of(16)
    {
        return;
    }
    let groups = in_dim / group_size;
    let blocks = out_dim.div_ceil(4);
    let bytes_per_row = in_dim / 2;
    if xq.data.len() < seq_len * in_dim
        || xq.scales.len() < seq_len * groups
        || xq.sums8.len() < seq_len * groups
        || rhs.packed.len() < blocks * bytes_per_row * 4
        || rhs.scales.len() < blocks * groups * 4
        || out.len() < seq_len * out_dim
        || bias.is_some_and(|bs| bs.len() < r_end)
    {
        return;
    }

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))]
    {
        linear_q4_packed_batch_sdot_range(xq, rhs, bias, out, row_start, r_end);
    }

    #[cfg(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        not(target_feature = "relaxed-simd")
    ))]
    {
        linear_q4_packed_batch_simd128_range(xq, rhs, bias, out, row_start, r_end);
    }

    #[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
    {
        linear_q4_packed_batch_pulp_range(xq, rhs, bias, out, row_start, r_end);
    }

    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(feature = "pulp", not(target_arch = "wasm32"))
    )))]
    {
        linear_q4_packed_batch_scalar_range(xq, rhs, bias, out, row_start, r_end);
    }
}

#[inline(always)]
fn next_t_tile_end(t_base: usize, seq_len: usize) -> usize {
    if t_base + T_TILE + 8 >= seq_len {
        seq_len
    } else {
        t_base + T_TILE
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_u8x16_w32_lo(w32: &[u8; 32]) -> v128 {
    let lo = u64::from_le_bytes([
        w32[0], w32[1], w32[2], w32[3], w32[4], w32[5], w32[6], w32[7],
    ]);
    let hi = u64::from_le_bytes([
        w32[8], w32[9], w32[10], w32[11], w32[12], w32[13], w32[14], w32[15],
    ]);
    u64x2(lo, hi)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_u8x16_w32_hi(w32: &[u8; 32]) -> v128 {
    let lo = u64::from_le_bytes([
        w32[16], w32[17], w32[18], w32[19], w32[20], w32[21], w32[22], w32[23],
    ]);
    let hi = u64::from_le_bytes([
        w32[24], w32[25], w32[26], w32[27], w32[28], w32[29], w32[30], w32[31],
    ]);
    u64x2(lo, hi)
}

/// Unpacks 16 packed bytes holding two 8-byte (16-nibble) rows into two `v128` vectors of
/// unsigned 4-bit nibbles `[0..15]` using 1 `v128.and` + 1 `u8x16.shr` + 2 shuffles.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn unpack_q4_pair_u4x16(w16: v128, mask0f: v128) -> (v128, v128) {
    let lo = v128_and(w16, mask0f);
    let hi = u8x16_shr(w16, 4);
    let r0 = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
    let r1 = u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(lo, hi);
    (r0, r1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_f32x4_bits(s: &[f32; 4]) -> v128 {
    let lo = u64::from(s[0].to_bits()) | (u64::from(s[1].to_bits()) << 32);
    let hi = u64::from(s[2].to_bits()) | (u64::from(s[3].to_bits()) << 32);
    u64x2(lo, hi)
}

/// Horizontally sums 4 `i32x4` accumulators into `[hsum(a0), hsum(a1), hsum(a2), hsum(a3)]`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn hsum4_i32x4(a0: v128, a1: v128, a2: v128, a3: v128) -> v128 {
    let s01 = i32x4_add(
        i32x4_shuffle::<0, 1, 4, 5>(a0, a1),
        i32x4_shuffle::<2, 3, 6, 7>(a0, a1),
    );
    let s23 = i32x4_add(
        i32x4_shuffle::<0, 1, 4, 5>(a2, a3),
        i32x4_shuffle::<2, 3, 6, 7>(a2, a3),
    );
    i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s01, s23),
        i32x4_shuffle::<1, 3, 5, 7>(s01, s23),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_bias_v4(bias: Option<&[f32]>, r0: usize, lane_start: usize, lane_end: usize) -> v128 {
    match bias {
        Some(bs) => {
            if lane_start == 0 && lane_end == 4 {
                f32x4(bs[r0], bs[r0 + 1], bs[r0 + 2], bs[r0 + 3])
            } else {
                let mut arr = [0.0f32; 4];
                arr[lane_start..lane_end].copy_from_slice(&bs[r0 + lane_start..r0 + lane_end]);
                f32x4(arr[0], arr[1], arr[2], arr[3])
            }
        }
        None => f32x4_splat(0.0),
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn store_block_lanes(out: &mut [f32], idx: usize, vf: v128, lane_start: usize, lane_end: usize) {
    if lane_start == 0 && lane_end == 4 {
        if let Ok(dst4) = <&mut [f32; 4]>::try_from(&mut out[idx..idx + 4]) {
            store_v4(dst4, vf);
        }
    } else {
        let vals = [
            f32x4_extract_lane::<0>(vf),
            f32x4_extract_lane::<1>(vf),
            f32x4_extract_lane::<2>(vf),
            f32x4_extract_lane::<3>(vf),
        ];
        out[idx + lane_start..idx + lane_end].copy_from_slice(&vals[lane_start..lane_end]);
    }
}

/// Relaxed-SIMD (`SDOT` / `VNNI`) 4-row × 4-token tiled GEMM over `PackedQ4Rhs`.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    target_feature = "relaxed-simd"
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn linear_q4_packed_batch_sdot_range(
    xq: &QuantizedActivationsI8,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
    row_start: usize,
    r_end: usize,
) {
    let seq_len = xq.t_len;
    let out_dim = rhs.out_dim;
    let in_dim = rhs.in_dim;
    let groups = in_dim / rhs.group_size;
    let chunks_per_group = rhs.group_size / 16;
    let block_chunks = groups * chunks_per_group;
    let b_start = row_start / 4;
    let b_end = r_end.div_ceil(4);

    let (w_all_32, _) = rhs.packed.as_chunks::<32>();
    let (s_all_4, _) = rhs.scales.as_chunks::<4>();
    let (x_all_16, _) = xq.data.as_chunks::<16>();
    let x_scales = &xq.scales;
    let x_sums8 = &xq.sums8;
    let zero_v = i32x4_splat(0);
    let mask0f = u8x16_splat(0x0f);

    let mut t_base = 0usize;
    while t_base < seq_len {
        let t_end = next_t_tile_end(t_base, seq_len);
        for b in b_start..b_end {
            let r0 = b * 4;
            let lane_start = row_start.saturating_sub(r0);
            let lane_end = (r_end - r0).min(4);
            let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
            let s_block = &s_all_4[b * groups..(b + 1) * groups];
            let b_vec = load_bias_v4(bias, r0, lane_start, lane_end);

            let mut t = t_base;
            while t + 4 <= t_end {
                let xq0 = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let xq1 = &x_all_16[(t + 1) * block_chunks..(t + 2) * block_chunks];
                let xq2 = &x_all_16[(t + 2) * block_chunks..(t + 3) * block_chunks];
                let xq3 = &x_all_16[(t + 3) * block_chunks..(t + 4) * block_chunks];
                let (mut vf0, mut vf1, mut vf2, mut vf3) = (b_vec, b_vec, b_vec, b_vec);

                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let (mut a00, mut a01, mut a02, mut a03) = (zero_v, zero_v, zero_v, zero_v);
                    let (mut a10, mut a11, mut a12, mut a13) = (zero_v, zero_v, zero_v, zero_v);
                    let (mut a20, mut a21, mut a22, mut a23) = (zero_v, zero_v, zero_v, zero_v);
                    let (mut a30, mut a31, mut a32, mut a33) = (zero_v, zero_v, zero_v, zero_v);

                    let xg = xq0[c0..c1]
                        .iter()
                        .zip(&xq1[c0..c1])
                        .zip(&xq2[c0..c1])
                        .zip(&xq3[c0..c1]);
                    for ((((cx0, cx1), cx2), cx3), w32) in xg.zip(&w_block[c0..c1]) {
                        let vx0 = load_i8x16_unaligned(cx0);
                        let vx1 = load_i8x16_unaligned(cx1);
                        let vx2 = load_i8x16_unaligned(cx2);
                        let vx3 = load_i8x16_unaligned(cx3);

                        let (wu0, wu1) = unpack_q4_pair_u4x16(load_u8x16_w32_lo(w32), mask0f);
                        a00 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu0, a00);
                        a01 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu0, a01);
                        a02 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu0, a02);
                        a03 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu0, a03);
                        a10 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu1, a10);
                        a11 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu1, a11);
                        a12 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu1, a12);
                        a13 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu1, a13);

                        let (wu2, wu3) = unpack_q4_pair_u4x16(load_u8x16_w32_hi(w32), mask0f);
                        a20 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu2, a20);
                        a21 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu2, a21);
                        a22 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu2, a22);
                        a23 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu2, a23);
                        a30 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu3, a30);
                        a31 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu3, a31);
                        a32 = i32x4_relaxed_dot_i8x16_i7x16_add(vx2, wu3, a32);
                        a33 = i32x4_relaxed_dot_i8x16_i7x16_add(vx3, wu3, a33);
                    }

                    let vws = load_f32x4_bits(s4);
                    let g0 = t * groups + g;
                    let g1 = (t + 1) * groups + g;
                    let g2 = (t + 2) * groups + g;
                    let g3 = (t + 3) * groups + g;

                    let d0 = i32x4_sub(hsum4_i32x4(a00, a10, a20, a30), i32x4_splat(x_sums8[g0]));
                    let d1 = i32x4_sub(hsum4_i32x4(a01, a11, a21, a31), i32x4_splat(x_sums8[g1]));
                    let d2 = i32x4_sub(hsum4_i32x4(a02, a12, a22, a32), i32x4_splat(x_sums8[g2]));
                    let d3 = i32x4_sub(hsum4_i32x4(a03, a13, a23, a33), i32x4_splat(x_sums8[g3]));

                    vf0 = fma_x4(
                        f32x4_convert_i32x4(d0),
                        f32x4_mul(vws, f32x4_splat(x_scales[g0])),
                        vf0,
                    );
                    vf1 = fma_x4(
                        f32x4_convert_i32x4(d1),
                        f32x4_mul(vws, f32x4_splat(x_scales[g1])),
                        vf1,
                    );
                    vf2 = fma_x4(
                        f32x4_convert_i32x4(d2),
                        f32x4_mul(vws, f32x4_splat(x_scales[g2])),
                        vf2,
                    );
                    vf3 = fma_x4(
                        f32x4_convert_i32x4(d3),
                        f32x4_mul(vws, f32x4_splat(x_scales[g3])),
                        vf3,
                    );
                }

                store_block_lanes(out, t * out_dim + r0, vf0, lane_start, lane_end);
                store_block_lanes(out, (t + 1) * out_dim + r0, vf1, lane_start, lane_end);
                store_block_lanes(out, (t + 2) * out_dim + r0, vf2, lane_start, lane_end);
                store_block_lanes(out, (t + 3) * out_dim + r0, vf3, lane_start, lane_end);
                t += 4;
            }

            if t + 2 <= t_end {
                let xq0 = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let xq1 = &x_all_16[(t + 1) * block_chunks..(t + 2) * block_chunks];
                let (mut vf0, mut vf1) = (b_vec, b_vec);
                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let (mut a00, mut a01, mut a10, mut a11) = (zero_v, zero_v, zero_v, zero_v);
                    let (mut a20, mut a21, mut a30, mut a31) = (zero_v, zero_v, zero_v, zero_v);
                    for ((cx0, cx1), w32) in
                        xq0[c0..c1].iter().zip(&xq1[c0..c1]).zip(&w_block[c0..c1])
                    {
                        let vx0 = load_i8x16_unaligned(cx0);
                        let vx1 = load_i8x16_unaligned(cx1);
                        let (wu0, wu1) = unpack_q4_pair_u4x16(load_u8x16_w32_lo(w32), mask0f);
                        a00 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu0, a00);
                        a01 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu0, a01);
                        a10 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu1, a10);
                        a11 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu1, a11);
                        let (wu2, wu3) = unpack_q4_pair_u4x16(load_u8x16_w32_hi(w32), mask0f);
                        a20 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu2, a20);
                        a21 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu2, a21);
                        a30 = i32x4_relaxed_dot_i8x16_i7x16_add(vx0, wu3, a30);
                        a31 = i32x4_relaxed_dot_i8x16_i7x16_add(vx1, wu3, a31);
                    }
                    let vws = load_f32x4_bits(s4);
                    let g0 = t * groups + g;
                    let g1 = (t + 1) * groups + g;
                    let d0 = i32x4_sub(hsum4_i32x4(a00, a10, a20, a30), i32x4_splat(x_sums8[g0]));
                    let d1 = i32x4_sub(hsum4_i32x4(a01, a11, a21, a31), i32x4_splat(x_sums8[g1]));
                    vf0 = fma_x4(
                        f32x4_convert_i32x4(d0),
                        f32x4_mul(vws, f32x4_splat(x_scales[g0])),
                        vf0,
                    );
                    vf1 = fma_x4(
                        f32x4_convert_i32x4(d1),
                        f32x4_mul(vws, f32x4_splat(x_scales[g1])),
                        vf1,
                    );
                }
                store_block_lanes(out, t * out_dim + r0, vf0, lane_start, lane_end);
                store_block_lanes(out, (t + 1) * out_dim + r0, vf1, lane_start, lane_end);
                t += 2;
            }

            if t < t_end {
                let xqt = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let mut vf = b_vec;
                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let (mut a0, mut a1, mut a2, mut a3) = (zero_v, zero_v, zero_v, zero_v);
                    for (cx, w32) in xqt[c0..c1].iter().zip(&w_block[c0..c1]) {
                        let vx = load_i8x16_unaligned(cx);
                        let (wu0, wu1) = unpack_q4_pair_u4x16(load_u8x16_w32_lo(w32), mask0f);
                        a0 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, wu0, a0);
                        a1 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, wu1, a1);
                        let (wu2, wu3) = unpack_q4_pair_u4x16(load_u8x16_w32_hi(w32), mask0f);
                        a2 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, wu2, a2);
                        a3 = i32x4_relaxed_dot_i8x16_i7x16_add(vx, wu3, a3);
                    }
                    let vws = load_f32x4_bits(s4);
                    let gi = t * groups + g;
                    let d = i32x4_sub(hsum4_i32x4(a0, a1, a2, a3), i32x4_splat(x_sums8[gi]));
                    vf = fma_x4(
                        f32x4_convert_i32x4(d),
                        f32x4_mul(vws, f32x4_splat(x_scales[gi])),
                        vf,
                    );
                }
                store_block_lanes(out, t * out_dim + r0, vf, lane_start, lane_end);
            }
        }
        t_base = t_end;
    }
}

/// Baseline `wasm32+simd128` 16-wide `i8 × u4 -> i16` dot-accumulate helper.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[inline(always)]
fn dot_i8x16_u4_i16_acc(acc16: v128, vx: v128, wu: v128) -> v128 {
    let p_lo = i16x8_extmul_low_i8x16(vx, wu);
    let p_hi = i16x8_extmul_high_i8x16(vx, wu);
    i16x8_add(acc16, i16x8_add(p_lo, p_hi))
}

/// Accumulates one overflow-safe sub-block (`<= 8` chunks = 128 elements) of 4 rows × 4 tokens
/// into 16 `i32x4` partial sums via `i16x8_extmul` + `i32x4_extadd_pairwise_i16x8`.
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[inline(always)]
fn dot_4x4_simd128_subblock(
    xq0: &[[i8; 16]],
    xq1: &[[i8; 16]],
    xq2: &[[i8; 16]],
    xq3: &[[i8; 16]],
    w_sub: &[[u8; 32]],
    mask0f: v128,
) -> [v128; 16] {
    let zero16 = i16x8_splat(0);
    let (mut p00, mut p01, mut p02, mut p03) = (zero16, zero16, zero16, zero16);
    let (mut p10, mut p11, mut p12, mut p13) = (zero16, zero16, zero16, zero16);
    let (mut p20, mut p21, mut p22, mut p23) = (zero16, zero16, zero16, zero16);
    let (mut p30, mut p31, mut p32, mut p33) = (zero16, zero16, zero16, zero16);
    let xg = xq0.iter().zip(xq1).zip(xq2).zip(xq3);
    for ((((cx0, cx1), cx2), cx3), w32) in xg.zip(w_sub) {
        let vx0 = load_i8x16_unaligned(cx0);
        let vx1 = load_i8x16_unaligned(cx1);
        let vx2 = load_i8x16_unaligned(cx2);
        let vx3 = load_i8x16_unaligned(cx3);

        let (wu0, wu1) = unpack_q4_pair_u4x16(load_u8x16_w32_lo(w32), mask0f);
        p00 = dot_i8x16_u4_i16_acc(p00, vx0, wu0);
        p01 = dot_i8x16_u4_i16_acc(p01, vx1, wu0);
        p02 = dot_i8x16_u4_i16_acc(p02, vx2, wu0);
        p03 = dot_i8x16_u4_i16_acc(p03, vx3, wu0);
        p10 = dot_i8x16_u4_i16_acc(p10, vx0, wu1);
        p11 = dot_i8x16_u4_i16_acc(p11, vx1, wu1);
        p12 = dot_i8x16_u4_i16_acc(p12, vx2, wu1);
        p13 = dot_i8x16_u4_i16_acc(p13, vx3, wu1);

        let (wu2, wu3) = unpack_q4_pair_u4x16(load_u8x16_w32_hi(w32), mask0f);
        p20 = dot_i8x16_u4_i16_acc(p20, vx0, wu2);
        p21 = dot_i8x16_u4_i16_acc(p21, vx1, wu2);
        p22 = dot_i8x16_u4_i16_acc(p22, vx2, wu2);
        p23 = dot_i8x16_u4_i16_acc(p23, vx3, wu2);
        p30 = dot_i8x16_u4_i16_acc(p30, vx0, wu3);
        p31 = dot_i8x16_u4_i16_acc(p31, vx1, wu3);
        p32 = dot_i8x16_u4_i16_acc(p32, vx2, wu3);
        p33 = dot_i8x16_u4_i16_acc(p33, vx3, wu3);
    }
    [
        i32x4_extadd_pairwise_i16x8(p00),
        i32x4_extadd_pairwise_i16x8(p01),
        i32x4_extadd_pairwise_i16x8(p02),
        i32x4_extadd_pairwise_i16x8(p03),
        i32x4_extadd_pairwise_i16x8(p10),
        i32x4_extadd_pairwise_i16x8(p11),
        i32x4_extadd_pairwise_i16x8(p12),
        i32x4_extadd_pairwise_i16x8(p13),
        i32x4_extadd_pairwise_i16x8(p20),
        i32x4_extadd_pairwise_i16x8(p21),
        i32x4_extadd_pairwise_i16x8(p22),
        i32x4_extadd_pairwise_i16x8(p23),
        i32x4_extadd_pairwise_i16x8(p30),
        i32x4_extadd_pairwise_i16x8(p31),
        i32x4_extadd_pairwise_i16x8(p32),
        i32x4_extadd_pairwise_i16x8(p33),
    ]
}

/// Baseline `wasm32+simd128` 4-row × 4-token `i16x8_extmul` GEMM over `PackedQ4Rhs`
/// (fast on WebKit/Safari without requiring `relaxed-simd`).
#[cfg(all(
    target_arch = "wasm32",
    target_feature = "simd128",
    not(target_feature = "relaxed-simd")
))]
#[cfg_attr(target_arch = "wasm32", inline(never))]
fn linear_q4_packed_batch_simd128_range(
    xq: &QuantizedActivationsI8,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
    row_start: usize,
    r_end: usize,
) {
    let seq_len = xq.t_len;
    let out_dim = rhs.out_dim;
    let in_dim = rhs.in_dim;
    let groups = in_dim / rhs.group_size;
    let chunks_per_group = rhs.group_size / 16;
    let block_chunks = groups * chunks_per_group;
    let b_start = row_start / 4;
    let b_end = r_end.div_ceil(4);

    let (w_all_32, _) = rhs.packed.as_chunks::<32>();
    let (s_all_4, _) = rhs.scales.as_chunks::<4>();
    let (x_all_16, _) = xq.data.as_chunks::<16>();
    let x_scales = &xq.scales;
    let x_sums8 = &xq.sums8;
    let zero16 = i16x8_splat(0);
    let zero32 = i32x4_splat(0);
    let mask0f = u8x16_splat(0x0f);

    let mut t_base = 0usize;
    while t_base < seq_len {
        let t_end = next_t_tile_end(t_base, seq_len);
        for b in b_start..b_end {
            let r0 = b * 4;
            let lane_start = row_start.saturating_sub(r0);
            let lane_end = (r_end - r0).min(4);
            let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
            let s_block = &s_all_4[b * groups..(b + 1) * groups];
            let b_vec = load_bias_v4(bias, r0, lane_start, lane_end);

            let mut t = t_base;
            while t + 4 <= t_end {
                let xq0 = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let xq1 = &x_all_16[(t + 1) * block_chunks..(t + 2) * block_chunks];
                let xq2 = &x_all_16[(t + 2) * block_chunks..(t + 3) * block_chunks];
                let xq3 = &x_all_16[(t + 3) * block_chunks..(t + 4) * block_chunks];
                let (mut vf0, mut vf1, mut vf2, mut vf3) = (b_vec, b_vec, b_vec, b_vec);

                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let a = if chunks_per_group <= MAX_I16_CHUNKS {
                        dot_4x4_simd128_subblock(
                            &xq0[c0..c1],
                            &xq1[c0..c1],
                            &xq2[c0..c1],
                            &xq3[c0..c1],
                            &w_block[c0..c1],
                            mask0f,
                        )
                    } else {
                        let mut acc = [zero32; 16];
                        let mut sub = c0;
                        while sub < c1 {
                            let se = (sub + MAX_I16_CHUNKS).min(c1);
                            let part = dot_4x4_simd128_subblock(
                                &xq0[sub..se],
                                &xq1[sub..se],
                                &xq2[sub..se],
                                &xq3[sub..se],
                                &w_block[sub..se],
                                mask0f,
                            );
                            for (dst, src) in acc.iter_mut().zip(part) {
                                *dst = i32x4_add(*dst, src);
                            }
                            sub = se;
                        }
                        acc
                    };

                    let vws = load_f32x4_bits(s4);
                    let g0 = t * groups + g;
                    let g1 = (t + 1) * groups + g;
                    let g2 = (t + 2) * groups + g;
                    let g3 = (t + 3) * groups + g;

                    let d0 = i32x4_sub(
                        hsum4_i32x4(a[0], a[4], a[8], a[12]),
                        i32x4_splat(x_sums8[g0]),
                    );
                    let d1 = i32x4_sub(
                        hsum4_i32x4(a[1], a[5], a[9], a[13]),
                        i32x4_splat(x_sums8[g1]),
                    );
                    let d2 = i32x4_sub(
                        hsum4_i32x4(a[2], a[6], a[10], a[14]),
                        i32x4_splat(x_sums8[g2]),
                    );
                    let d3 = i32x4_sub(
                        hsum4_i32x4(a[3], a[7], a[11], a[15]),
                        i32x4_splat(x_sums8[g3]),
                    );

                    vf0 = fma_x4(
                        f32x4_convert_i32x4(d0),
                        f32x4_mul(vws, f32x4_splat(x_scales[g0])),
                        vf0,
                    );
                    vf1 = fma_x4(
                        f32x4_convert_i32x4(d1),
                        f32x4_mul(vws, f32x4_splat(x_scales[g1])),
                        vf1,
                    );
                    vf2 = fma_x4(
                        f32x4_convert_i32x4(d2),
                        f32x4_mul(vws, f32x4_splat(x_scales[g2])),
                        vf2,
                    );
                    vf3 = fma_x4(
                        f32x4_convert_i32x4(d3),
                        f32x4_mul(vws, f32x4_splat(x_scales[g3])),
                        vf3,
                    );
                }

                store_block_lanes(out, t * out_dim + r0, vf0, lane_start, lane_end);
                store_block_lanes(out, (t + 1) * out_dim + r0, vf1, lane_start, lane_end);
                store_block_lanes(out, (t + 2) * out_dim + r0, vf2, lane_start, lane_end);
                store_block_lanes(out, (t + 3) * out_dim + r0, vf3, lane_start, lane_end);
                t += 4;
            }

            if t + 2 <= t_end {
                let xq0 = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let xq1 = &x_all_16[(t + 1) * block_chunks..(t + 2) * block_chunks];
                let (mut vf0, mut vf1) = (b_vec, b_vec);
                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let (mut q00, mut q01, mut q10, mut q11) = (zero32, zero32, zero32, zero32);
                    let (mut q20, mut q21, mut q30, mut q31) = (zero32, zero32, zero32, zero32);
                    let mut sub = c0;
                    while sub < c1 {
                        let se = (sub + MAX_I16_CHUNKS).min(c1);
                        let (mut p00, mut p01, mut p10, mut p11) = (zero16, zero16, zero16, zero16);
                        let (mut p20, mut p21, mut p30, mut p31) = (zero16, zero16, zero16, zero16);
                        for ((cx0, cx1), w32) in xq0[sub..se]
                            .iter()
                            .zip(&xq1[sub..se])
                            .zip(&w_block[sub..se])
                        {
                            let vx0 = load_i8x16_unaligned(cx0);
                            let vx1 = load_i8x16_unaligned(cx1);
                            let (wu0, wu1) = unpack_q4_pair_u4x16(load_u8x16_w32_lo(w32), mask0f);
                            p00 = dot_i8x16_u4_i16_acc(p00, vx0, wu0);
                            p01 = dot_i8x16_u4_i16_acc(p01, vx1, wu0);
                            p10 = dot_i8x16_u4_i16_acc(p10, vx0, wu1);
                            p11 = dot_i8x16_u4_i16_acc(p11, vx1, wu1);
                            let (wu2, wu3) = unpack_q4_pair_u4x16(load_u8x16_w32_hi(w32), mask0f);
                            p20 = dot_i8x16_u4_i16_acc(p20, vx0, wu2);
                            p21 = dot_i8x16_u4_i16_acc(p21, vx1, wu2);
                            p30 = dot_i8x16_u4_i16_acc(p30, vx0, wu3);
                            p31 = dot_i8x16_u4_i16_acc(p31, vx1, wu3);
                        }
                        q00 = i32x4_add(q00, i32x4_extadd_pairwise_i16x8(p00));
                        q01 = i32x4_add(q01, i32x4_extadd_pairwise_i16x8(p01));
                        q10 = i32x4_add(q10, i32x4_extadd_pairwise_i16x8(p10));
                        q11 = i32x4_add(q11, i32x4_extadd_pairwise_i16x8(p11));
                        q20 = i32x4_add(q20, i32x4_extadd_pairwise_i16x8(p20));
                        q21 = i32x4_add(q21, i32x4_extadd_pairwise_i16x8(p21));
                        q30 = i32x4_add(q30, i32x4_extadd_pairwise_i16x8(p30));
                        q31 = i32x4_add(q31, i32x4_extadd_pairwise_i16x8(p31));
                        sub = se;
                    }
                    let vws = load_f32x4_bits(s4);
                    let g0 = t * groups + g;
                    let g1 = (t + 1) * groups + g;
                    let d0 = i32x4_sub(hsum4_i32x4(q00, q10, q20, q30), i32x4_splat(x_sums8[g0]));
                    let d1 = i32x4_sub(hsum4_i32x4(q01, q11, q21, q31), i32x4_splat(x_sums8[g1]));
                    vf0 = fma_x4(
                        f32x4_convert_i32x4(d0),
                        f32x4_mul(vws, f32x4_splat(x_scales[g0])),
                        vf0,
                    );
                    vf1 = fma_x4(
                        f32x4_convert_i32x4(d1),
                        f32x4_mul(vws, f32x4_splat(x_scales[g1])),
                        vf1,
                    );
                }
                store_block_lanes(out, t * out_dim + r0, vf0, lane_start, lane_end);
                store_block_lanes(out, (t + 1) * out_dim + r0, vf1, lane_start, lane_end);
                t += 2;
            }

            if t < t_end {
                let xqt = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let mut vf = b_vec;
                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let (mut q0, mut q1, mut q2, mut q3) = (zero32, zero32, zero32, zero32);
                    let mut sub = c0;
                    while sub < c1 {
                        let se = (sub + MAX_I16_CHUNKS).min(c1);
                        let (mut p0, mut p1, mut p2, mut p3) = (zero16, zero16, zero16, zero16);
                        for (cx, w32) in xqt[sub..se].iter().zip(&w_block[sub..se]) {
                            let vx = load_i8x16_unaligned(cx);
                            let (wu0, wu1) = unpack_q4_pair_u4x16(load_u8x16_w32_lo(w32), mask0f);
                            p0 = dot_i8x16_u4_i16_acc(p0, vx, wu0);
                            p1 = dot_i8x16_u4_i16_acc(p1, vx, wu1);
                            let (wu2, wu3) = unpack_q4_pair_u4x16(load_u8x16_w32_hi(w32), mask0f);
                            p2 = dot_i8x16_u4_i16_acc(p2, vx, wu2);
                            p3 = dot_i8x16_u4_i16_acc(p3, vx, wu3);
                        }
                        q0 = i32x4_add(q0, i32x4_extadd_pairwise_i16x8(p0));
                        q1 = i32x4_add(q1, i32x4_extadd_pairwise_i16x8(p1));
                        q2 = i32x4_add(q2, i32x4_extadd_pairwise_i16x8(p2));
                        q3 = i32x4_add(q3, i32x4_extadd_pairwise_i16x8(p3));
                        sub = se;
                    }
                    let vws = load_f32x4_bits(s4);
                    let gi = t * groups + g;
                    let d = i32x4_sub(hsum4_i32x4(q0, q1, q2, q3), i32x4_splat(x_sums8[gi]));
                    vf = fma_x4(
                        f32x4_convert_i32x4(d),
                        f32x4_mul(vws, f32x4_splat(x_scales[gi])),
                        vf,
                    );
                }
                store_block_lanes(out, t * out_dim + r0, vf, lane_start, lane_end);
            }
        }
        t_base = t_end;
    }
}

/// Native `pulp` runtime SIMD (AVX-512 / AVX2+FMA / NEON) 4-row × 4-token tiled Q4 batch GEMM.
#[cfg(all(feature = "pulp", not(target_arch = "wasm32")))]
fn linear_q4_packed_batch_pulp_range(
    xq: &QuantizedActivationsI8,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
    row_start: usize,
    r_end: usize,
) {
    struct PackedQ4BatchPulp<'a> {
        xq: &'a QuantizedActivationsI8,
        rhs: &'a PackedQ4Rhs,
        bias: Option<&'a [f32]>,
        out: &'a mut [f32],
        row_start: usize,
        r_end: usize,
    }
    impl WithSimd for PackedQ4BatchPulp<'_> {
        type Output = ();

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) {
            let seq_len = self.xq.t_len;
            let out_dim = self.rhs.out_dim;
            let in_dim = self.rhs.in_dim;
            let groups = in_dim / self.rhs.group_size;
            let chunks_per_group = self.rhs.group_size / 16;
            let block_chunks = groups * chunks_per_group;
            let b_start = self.row_start / 4;
            let b_end = self.r_end.div_ceil(4);

            let (w_all_32, _) = self.rhs.packed.as_chunks::<32>();
            let (s_all_4, _) = self.rhs.scales.as_chunks::<4>();
            let (x_all_16, _) = self.xq.data.as_chunks::<16>();
            let x_scales = &self.xq.scales;
            let x_sums8 = &self.xq.sums8;
            let zero = simd.splat_f32s(0.0);

            let unpack_w_f32 = |w32: &[u8; 32], dst: &mut [[f32; 16]; 4]| {
                for (lane, dst_lane) in dst.iter_mut().enumerate() {
                    let off = lane * 8;
                    for (bi, &byte) in w32[off..off + 8].iter().enumerate() {
                        dst_lane[bi * 2] = f32::from(byte & 0x0f);
                        dst_lane[bi * 2 + 1] = f32::from(byte >> 4);
                    }
                }
            };
            let unpack_x_f32 = |cx: &[i8; 16], dst: &mut [f32; 16]| {
                for (d, &s) in dst.iter_mut().zip(cx.iter()) {
                    *d = f32::from(s);
                }
            };

            let mut w_buf = [[0.0f32; 16]; 4];
            let mut x_buf = [[0.0f32; 16]; 4];

            let mut t_base = 0usize;
            while t_base < seq_len {
                let t_end = next_t_tile_end(t_base, seq_len);
                for b in b_start..b_end {
                    let r0 = b * 4;
                    let lane_start = self.row_start.saturating_sub(r0);
                    let lane_end = (self.r_end - r0).min(4);
                    let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
                    let s_block = &s_all_4[b * groups..(b + 1) * groups];
                    let mut b_arr = [0.0f32; 4];
                    if let Some(bs) = self.bias {
                        b_arr[lane_start..lane_end]
                            .copy_from_slice(&bs[r0 + lane_start..r0 + lane_end]);
                    }

                    let mut t = t_base;
                    while t + 4 <= t_end {
                        let xq0 = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                        let xq1 = &x_all_16[(t + 1) * block_chunks..(t + 2) * block_chunks];
                        let xq2 = &x_all_16[(t + 2) * block_chunks..(t + 3) * block_chunks];
                        let xq3 = &x_all_16[(t + 3) * block_chunks..(t + 4) * block_chunks];
                        let mut f = [b_arr; 4];

                        for (g, s4) in s_block.iter().enumerate() {
                            let c0 = g * chunks_per_group;
                            let c1 = c0 + chunks_per_group;
                            let mut acc = [[zero; 4]; 4];
                            let mut tail = [[0.0f32; 4]; 4];
                            for ((((cx0, cx1), cx2), cx3), w32) in xq0[c0..c1]
                                .iter()
                                .zip(&xq1[c0..c1])
                                .zip(&xq2[c0..c1])
                                .zip(&xq3[c0..c1])
                                .zip(&w_block[c0..c1])
                            {
                                unpack_w_f32(w32, &mut w_buf);
                                unpack_x_f32(cx0, &mut x_buf[0]);
                                unpack_x_f32(cx1, &mut x_buf[1]);
                                unpack_x_f32(cx2, &mut x_buf[2]);
                                unpack_x_f32(cx3, &mut x_buf[3]);
                                for (lane, w_lane) in w_buf.iter().enumerate() {
                                    let (ws, wt) = S::as_simd_f32s(w_lane);
                                    for dt in 0..4 {
                                        let (xs, xt) = S::as_simd_f32s(&x_buf[dt]);
                                        let mut a = acc[dt][lane];
                                        for (&xv, &wv) in xs.iter().zip(ws.iter()) {
                                            a = simd.mul_add_f32s(xv, wv, a);
                                        }
                                        acc[dt][lane] = a;
                                        let mut tl = tail[dt][lane];
                                        for (&xv, &wv) in xt.iter().zip(wt.iter()) {
                                            tl = xv.mul_add(wv, tl);
                                        }
                                        tail[dt][lane] = tl;
                                    }
                                }
                            }
                            for dt in 0..4 {
                                let gi = (t + dt) * groups + g;
                                let xsc = x_scales[gi];
                                let xs8 = x_sums8[gi] as f32;
                                for lane in 0..4 {
                                    let dot = simd.reduce_sum_f32s(acc[dt][lane]) + tail[dt][lane];
                                    f[dt][lane] = (dot - xs8).mul_add(xsc * s4[lane], f[dt][lane]);
                                }
                            }
                        }

                        for (dt, row_vals) in f.iter().enumerate() {
                            let idx = (t + dt) * out_dim + r0;
                            self.out[idx + lane_start..idx + lane_end]
                                .copy_from_slice(&row_vals[lane_start..lane_end]);
                        }
                        t += 4;
                    }

                    while t < t_end {
                        let xqt = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                        let mut f = b_arr;
                        for (g, s4) in s_block.iter().enumerate() {
                            let c0 = g * chunks_per_group;
                            let c1 = c0 + chunks_per_group;
                            let mut acc = [zero; 4];
                            let mut tail = [0.0f32; 4];
                            for (cx, w32) in xqt[c0..c1].iter().zip(&w_block[c0..c1]) {
                                unpack_w_f32(w32, &mut w_buf);
                                unpack_x_f32(cx, &mut x_buf[0]);
                                let (xs, xt) = S::as_simd_f32s(&x_buf[0]);
                                for (lane, w_lane) in w_buf.iter().enumerate() {
                                    let (ws, wt) = S::as_simd_f32s(w_lane);
                                    let mut a = acc[lane];
                                    for (&xv, &wv) in xs.iter().zip(ws.iter()) {
                                        a = simd.mul_add_f32s(xv, wv, a);
                                    }
                                    acc[lane] = a;
                                    let mut tl = tail[lane];
                                    for (&xv, &wv) in xt.iter().zip(wt.iter()) {
                                        tl = xv.mul_add(wv, tl);
                                    }
                                    tail[lane] = tl;
                                }
                            }
                            let gi = t * groups + g;
                            let xsc = x_scales[gi];
                            let xs8 = x_sums8[gi] as f32;
                            for lane in 0..4 {
                                let dot = simd.reduce_sum_f32s(acc[lane]) + tail[lane];
                                f[lane] = (dot - xs8).mul_add(xsc * s4[lane], f[lane]);
                            }
                        }
                        let idx = t * out_dim + r0;
                        self.out[idx + lane_start..idx + lane_end]
                            .copy_from_slice(&f[lane_start..lane_end]);
                        t += 1;
                    }
                }
                t_base = t_end;
            }
        }
    }
    Arch::new().dispatch(PackedQ4BatchPulp {
        xq,
        rhs,
        bias,
        out,
        row_start,
        r_end,
    });
}

/// Scalar / auto-vectorized 4-row × 4-token integer dot kernel for native hosts without `pulp`.
#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(feature = "pulp", not(target_arch = "wasm32"))
)))]
fn linear_q4_packed_batch_scalar_range(
    xq: &QuantizedActivationsI8,
    rhs: &PackedQ4Rhs,
    bias: Option<&[f32]>,
    out: &mut [f32],
    row_start: usize,
    r_end: usize,
) {
    let seq_len = xq.t_len;
    let out_dim = rhs.out_dim;
    let in_dim = rhs.in_dim;
    let groups = in_dim / rhs.group_size;
    let chunks_per_group = rhs.group_size / 16;
    let block_chunks = groups * chunks_per_group;
    let b_start = row_start / 4;
    let b_end = r_end.div_ceil(4);

    let (w_all_32, _) = rhs.packed.as_chunks::<32>();
    let (s_all_4, _) = rhs.scales.as_chunks::<4>();
    let (x_all_16, _) = xq.data.as_chunks::<16>();
    let x_scales = &xq.scales;
    let x_sums8 = &xq.sums8;

    let unpack_w_i8 = |w32: &[u8; 32]| -> [[i8; 16]; 4] {
        let mut wu = [[0i8; 16]; 4];
        for (lane, wu_lane) in wu.iter_mut().enumerate() {
            let off = lane * 8;
            for (bi, &byte) in w32[off..off + 8].iter().enumerate() {
                wu_lane[bi * 2] = (byte & 0x0f) as i8;
                wu_lane[bi * 2 + 1] = (byte >> 4) as i8;
            }
        }
        wu
    };

    let mut t_base = 0usize;
    while t_base < seq_len {
        let t_end = next_t_tile_end(t_base, seq_len);
        for b in b_start..b_end {
            let r0 = b * 4;
            let lane_start = row_start.saturating_sub(r0);
            let lane_end = (r_end - r0).min(4);
            let w_block = &w_all_32[b * block_chunks..(b + 1) * block_chunks];
            let s_block = &s_all_4[b * groups..(b + 1) * groups];
            let mut b_arr = [0.0f32; 4];
            if let Some(bs) = bias {
                b_arr[lane_start..lane_end].copy_from_slice(&bs[r0 + lane_start..r0 + lane_end]);
            }

            let mut t = t_base;
            while t + 4 <= t_end {
                let xq0 = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let xq1 = &x_all_16[(t + 1) * block_chunks..(t + 2) * block_chunks];
                let xq2 = &x_all_16[(t + 2) * block_chunks..(t + 3) * block_chunks];
                let xq3 = &x_all_16[(t + 3) * block_chunks..(t + 4) * block_chunks];
                let mut f = [b_arr; 4];

                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let mut acc = [[0i32; 4]; 4];
                    for ((((cx0, cx1), cx2), cx3), w32) in xq0[c0..c1]
                        .iter()
                        .zip(&xq1[c0..c1])
                        .zip(&xq2[c0..c1])
                        .zip(&xq3[c0..c1])
                        .zip(&w_block[c0..c1])
                    {
                        let wu = unpack_w_i8(w32);
                        for (lane, w_lane) in wu.iter().enumerate() {
                            acc[0][lane] += dot_i8_chunk16(cx0, w_lane);
                            acc[1][lane] += dot_i8_chunk16(cx1, w_lane);
                            acc[2][lane] += dot_i8_chunk16(cx2, w_lane);
                            acc[3][lane] += dot_i8_chunk16(cx3, w_lane);
                        }
                    }
                    for dt in 0..4 {
                        let gi = (t + dt) * groups + g;
                        let xsc = x_scales[gi];
                        let xs8 = x_sums8[gi];
                        for lane in 0..4 {
                            f[dt][lane] =
                                ((acc[dt][lane] - xs8) as f32).mul_add(xsc * s4[lane], f[dt][lane]);
                        }
                    }
                }

                for (dt, row_vals) in f.iter().enumerate() {
                    let idx = (t + dt) * out_dim + r0;
                    out[idx + lane_start..idx + lane_end]
                        .copy_from_slice(&row_vals[lane_start..lane_end]);
                }
                t += 4;
            }

            while t < t_end {
                let xqt = &x_all_16[t * block_chunks..(t + 1) * block_chunks];
                let mut f = b_arr;
                for (g, s4) in s_block.iter().enumerate() {
                    let c0 = g * chunks_per_group;
                    let c1 = c0 + chunks_per_group;
                    let mut acc = [0i32; 4];
                    for (cx, w32) in xqt[c0..c1].iter().zip(&w_block[c0..c1]) {
                        let wu = unpack_w_i8(w32);
                        for (lane, w_lane) in wu.iter().enumerate() {
                            acc[lane] += dot_i8_chunk16(cx, w_lane);
                        }
                    }
                    let gi = t * groups + g;
                    let xsc = x_scales[gi];
                    let xs8 = x_sums8[gi];
                    for lane in 0..4 {
                        f[lane] = ((acc[lane] - xs8) as f32).mul_add(xsc * s4[lane], f[lane]);
                    }
                }
                let idx = t * out_dim + r0;
                out[idx + lane_start..idx + lane_end].copy_from_slice(&f[lane_start..lane_end]);
                t += 1;
            }
        }
        t_base = t_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{
        dequant_row_q4_group, linear_q4_group_batch_prequant, pack_q4_rhs_4row,
        prepare_q4_activations_i8,
    };

    fn make_synthetic_q4(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
    ) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let groups = in_dim / group_size;
        let w_packed: Vec<u8> = (0..out_dim * (in_dim / 2))
            .map(|i| (((i * 7 + 3) & 0x0f) | (((i * 11 + 5) & 0x0f) << 4)) as u8)
            .collect();
        let scales: Vec<f32> = (0..out_dim * groups)
            .map(|i| 0.015 + ((i * 5 + 1) % 11) as f32 * 0.007)
            .collect();
        let bias: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.03 - 0.4).collect();
        (w_packed, scales, bias)
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    }

    #[test]
    fn test_should_dequant_row_q4_packed_bit_exact_across_all_shapes() {
        for &(out_dim, in_dim, group_size) in &[
            (1usize, 64usize, 32usize),
            (3, 64, 16),
            (4, 128, 32),
            (5, 128, 64),
            (15, 384, 64),
            (64, 128, 128),
            (192, 384, 32),
        ] {
            let (w_packed, scales, _) = make_synthetic_q4(out_dim, in_dim, group_size);
            let rhs = pack_q4_rhs_4row(&w_packed, &scales, out_dim, in_dim, group_size);
            let bytes_per_row = in_dim / 2;
            let groups = in_dim / group_size;

            let mut got = vec![0.0f32; in_dim];
            let mut expected = vec![0.0f32; in_dim];
            for row in 0..out_dim {
                got.fill(f32::NAN);
                expected.fill(f32::NAN);
                dequant_row_q4_packed(&rhs, row, &mut got);
                dequant_row_q4_group(
                    &w_packed[row * bytes_per_row..(row + 1) * bytes_per_row],
                    &scales[row * groups..(row + 1) * groups],
                    in_dim,
                    group_size,
                    &mut expected,
                );
                for c in 0..in_dim {
                    assert_eq!(
                        got[c].to_bits(),
                        expected[c].to_bits(),
                        "bit mismatch at shape=({out_dim},{in_dim},g={group_size}) row={row} \
                         col={c}"
                    );
                }
            }

            // Out-of-range row must be a safe no-op
            let sentinel = vec![42.0f32; in_dim];
            let mut untouched = sentinel.clone();
            dequant_row_q4_packed(&rhs, out_dim, &mut untouched);
            assert_eq!(untouched, sentinel);
        }
    }

    #[test]
    fn test_should_match_linear_q4_group_batch_prequant_across_shapes_and_biases() {
        let seq_lens = [1usize, 2, 3, 4, 5, 7, 8, 17, 65];
        let out_dims = [1usize, 3, 4, 5, 15, 64, 192];
        let in_dims_and_groups = [(64usize, 32usize), (128, 64), (384, 64)];

        let mut scratch = Vec::new();
        let mut xq_ref = QuantizedActivationsI8::default();
        let mut xq_packed = QuantizedActivationsI8::default();
        let mut xq_conv = QuantizedActivationsI8::default();

        for &(in_dim, group_size) in &in_dims_and_groups {
            for &out_dim in &out_dims {
                let (w_packed, scales, bias) = make_synthetic_q4(out_dim, in_dim, group_size);
                let rhs = pack_q4_rhs_4row(&w_packed, &scales, out_dim, in_dim, group_size);

                for &seq_len in &seq_lens {
                    // Keep test runtime crisp while hitting every combination of (in_dim, out_dim,
                    // seq_len)
                    if in_dim == 384
                        && out_dim == 192
                        && seq_len != 1
                        && seq_len != 7
                        && seq_len != 65
                    {
                        continue;
                    }
                    let x: Vec<f32> = (0..seq_len * in_dim)
                        .map(|i| (((i * 17 + 11) % 31) as f32 - 15.0) * 0.13)
                        .collect();

                    prepare_q4_activations_i8(&x, in_dim, seq_len, in_dim, group_size, &mut xq_ref);
                    quantize_activations_group_i8(
                        &x,
                        in_dim,
                        seq_len,
                        in_dim,
                        group_size,
                        &mut xq_packed,
                    );

                    for with_bias in [false, true] {
                        let b_opt = with_bias.then_some(bias.as_slice());

                        let mut ref_out = vec![0.0f32; seq_len * out_dim];
                        linear_q4_group_batch_prequant(
                            &x,
                            in_dim,
                            &xq_ref,
                            &w_packed,
                            &scales,
                            out_dim,
                            b_opt,
                            &mut ref_out,
                            false,
                            &mut scratch,
                        );

                        let mut got_preq = vec![0.0f32; seq_len * out_dim];
                        linear_q4_packed_batch_prequant(&xq_packed, &rhs, b_opt, &mut got_preq);

                        let mut got_conv = vec![0.0f32; seq_len * out_dim];
                        linear_q4_packed_batch(
                            &x,
                            seq_len,
                            &rhs,
                            b_opt,
                            &mut got_conv,
                            &mut xq_conv,
                        );

                        let cos_preq = cosine_sim(&got_preq, &ref_out);
                        let cos_conv = cosine_sim(&got_conv, &ref_out);
                        assert!(
                            cos_preq > 0.998,
                            "prequant parity failed: shape=({seq_len},{in_dim}->{out_dim}) \
                             bias={with_bias} cos={cos_preq}"
                        );
                        assert!(
                            cos_conv > 0.998,
                            "batch parity failed: shape=({seq_len},{in_dim}->{out_dim}) \
                             bias={with_bias} cos={cos_conv}"
                        );

                        // Row-range sharding (including non-multiple-of-4 split!) must match
                        // full linear_q4_packed_batch_prequant bit-for-bit.
                        let split = (out_dim / 2).max(1).min(out_dim);
                        let mut sharded = vec![f32::NAN; seq_len * out_dim];
                        linear_q4_packed_batch_prequant_row_range(
                            &xq_packed,
                            &rhs,
                            b_opt,
                            &mut sharded,
                            0,
                            split,
                        );
                        if split < out_dim {
                            linear_q4_packed_batch_prequant_row_range(
                                &xq_packed,
                                &rhs,
                                b_opt,
                                &mut sharded,
                                split,
                                out_dim,
                            );
                        }
                        assert_eq!(
                            sharded, got_preq,
                            "row_range mismatch at shape=({seq_len},{in_dim}->{out_dim}) \
                             split={split} bias={with_bias}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_handle_large_group_size_and_empty_inputs_safely() {
        // group_size = 256 (> 128 exercises multi-subblock i16 flush on baseline wasm32+simd128)
        let (seq_len, in_dim, out_dim, group_size) = (7usize, 256usize, 9usize, 256usize);
        let (w_packed, scales, bias) = make_synthetic_q4(out_dim, in_dim, group_size);
        let rhs = pack_q4_rhs_4row(&w_packed, &scales, out_dim, in_dim, group_size);
        let x: Vec<f32> = (0..seq_len * in_dim)
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.11)
            .collect();

        let mut xq = QuantizedActivationsI8::default();
        let mut xq_ref = QuantizedActivationsI8::default();
        let mut scratch = Vec::new();
        quantize_activations_group_i8(&x, in_dim, seq_len, in_dim, group_size, &mut xq);
        prepare_q4_activations_i8(&x, in_dim, seq_len, in_dim, group_size, &mut xq_ref);

        let mut ref_out = vec![0.0f32; seq_len * out_dim];
        linear_q4_group_batch_prequant(
            &x,
            in_dim,
            &xq_ref,
            &w_packed,
            &scales,
            out_dim,
            Some(&bias),
            &mut ref_out,
            false,
            &mut scratch,
        );
        let mut got = vec![0.0f32; seq_len * out_dim];
        linear_q4_packed_batch_prequant(&xq, &rhs, Some(&bias), &mut got);
        assert!(cosine_sim(&got, &ref_out) > 0.998);

        // Safe no-ops on empty / inverted row ranges
        let mut sentinel = vec![7.0f32; seq_len * out_dim];
        linear_q4_packed_batch_prequant_row_range(&xq, &rhs, None, &mut sentinel, 5, 5);
        linear_q4_packed_batch_prequant_row_range(&xq, &rhs, None, &mut sentinel, 8, 3);
        assert!(sentinel.iter().all(|&v| v == 7.0));
    }
}

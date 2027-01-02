//! Shuffle-free split-16 4-bit group-64 (`Q4_G64`) quantized microkernels (`clade:DES-605`).
//!
//! # Layout
//!
//! Each 64-weight group is packed into 32 bytes plus one `f32` dequantization scale:
//! - `bytes[0..16]`: low nibbles hold weights `[0..16]`, high nibbles hold weights `[16..32]`.
//! - `bytes[16..32]`: low nibbles hold weights `[32..48]`, high nibbles hold weights `[48..64]`.
//! - Each nibble is offset-binary (`val = (nibble as i8 - 8) * scale`).
//!
//! Because lanes `[0..16]` and `[16..32]` are stored contiguously in low/high halves (matching
//! `llama.cpp` `Q4_0` half-split packing), `wasm32::simd128` unpacks 32 weights with just one
//! `v128_and` and one `u8x16_shr` (zero `u8x16_shuffle`) and applies the zero-bias identity
//! `sum((q - 8) * x) = sum(q * x) - 8 * sum(x)` with exact `i16x8` accumulation.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use core::arch::wasm32::{
    f32x4, f32x4_add, f32x4_convert_i32x4, f32x4_extract_lane, f32x4_mul, f32x4_splat, i16x8_add,
    i16x8_extadd_pairwise_i8x16, i16x8_extmul_high_i8x16, i16x8_extmul_low_i8x16, i32x4,
    i32x4_extadd_pairwise_i16x8, i32x4_splat, i32x4_sub, u8x16_shr, u8x16_splat, u64x2, v128,
    v128_and,
};

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
use crate::quant_i8::dot_i8_chunk16;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use crate::quant_i8::{hsum_i32x4_simd128, load_i8x16_unaligned};

const MAX_STACK_Q4_GROUPS: usize = 128;

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_u8x16_unaligned(c: &[u8; 16]) -> v128 {
    let lo = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
    let hi = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
    u64x2(lo, hi)
}

/// Dequantizes one split-16 `Q4_G64` row (`cols` must be a multiple of 64) using `f32` per-group
/// scales into `out[..cols]`.
pub fn dequant_row_q4_split16_g64(
    w_q4_row: &[u8],
    w_scales_row: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    let groups = (cols / 64)
        .min(w_scales_row.len())
        .min(w_q4_row.len() / 32)
        .min(out.len() / 64);
    for g in 0..groups {
        let scale = w_scales_row[g];
        let wb = &w_q4_row[g * 32..(g + 1) * 32];
        let base = g * 64;
        for k in 0..16 {
            let b0 = wb[k];
            let b1 = wb[16 + k];
            out[base + k] = f32::from((b0 & 0x0F) as i8 - 8) * scale;
            out[base + 16 + k] = f32::from((b0 >> 4) as i8 - 8) * scale;
            out[base + 32 + k] = f32::from((b1 & 0x0F) as i8 - 8) * scale;
            out[base + 48 + k] = f32::from((b1 >> 4) as i8 - 8) * scale;
        }
    }
}

/// Computes `8 * sum(x_q[g*64..(g+1)*64])` per 64-element group for zero-bias offset compensation.
#[inline]
fn compute_group_sums_x8(x_q: &[i8], groups: usize, out_g8: &mut [i32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        for (g, slot) in out_g8.iter_mut().enumerate().take(groups) {
            let (x16, _) = x_q[g * 64..(g + 1) * 64].as_chunks::<16>();
            let s0 = i16x8_extadd_pairwise_i8x16(load_i8x16_unaligned(&x16[0]));
            let s1 = i16x8_extadd_pairwise_i8x16(load_i8x16_unaligned(&x16[1]));
            let s2 = i16x8_extadd_pairwise_i8x16(load_i8x16_unaligned(&x16[2]));
            let s3 = i16x8_extadd_pairwise_i8x16(load_i8x16_unaligned(&x16[3]));
            let sum16 = i16x8_add(i16x8_add(s0, s1), i16x8_add(s2, s3));
            *slot = hsum_i32x4_simd128(i32x4_extadd_pairwise_i16x8(sum16)) << 3;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for (g, slot) in out_g8.iter_mut().enumerate().take(groups) {
            let xb = &x_q[g * 64..(g + 1) * 64];
            let mut s = 0i32;
            for &v in xb {
                s += i32::from(v);
            }
            *slot = s << 3;
        }
    }
}

/// Exact zero-bias 64-element Q4_G64 dot product `sum(q * x)` accumulated in `i16x8` before a
/// single `i32x4_extadd_pairwise_i16x8` (`max |sum| = 4 * 2 * 15 * 127 = 15240 <= i16::MAX`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dot64_q4_u_i8_wasm(
    lo0: v128,
    hi0: v128,
    lo1: v128,
    hi1: v128,
    vx0: v128,
    vx1: v128,
    vx2: v128,
    vx3: v128,
) -> i32 {
    let p0 = i16x8_add(
        i16x8_extmul_low_i8x16(lo0, vx0),
        i16x8_extmul_high_i8x16(lo0, vx0),
    );
    let p1 = i16x8_add(
        i16x8_extmul_low_i8x16(hi0, vx1),
        i16x8_extmul_high_i8x16(hi0, vx1),
    );
    let p2 = i16x8_add(
        i16x8_extmul_low_i8x16(lo1, vx2),
        i16x8_extmul_high_i8x16(lo1, vx2),
    );
    let p3 = i16x8_add(
        i16x8_extmul_low_i8x16(hi1, vx3),
        i16x8_extmul_high_i8x16(hi1, vx3),
    );
    let acc16 = i16x8_add(i16x8_add(p0, p1), i16x8_add(p2, p3));
    hsum_i32x4_simd128(i32x4_extadd_pairwise_i16x8(acc16))
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot64_q4_u_i8_native(wb: &[u8; 32], xb: &[i8; 64]) -> i32 {
    let mut lo0 = [0i8; 16];
    let mut hi0 = [0i8; 16];
    let mut lo1 = [0i8; 16];
    let mut hi1 = [0i8; 16];
    for k in 0..16 {
        let b0 = wb[k];
        let b1 = wb[16 + k];
        lo0[k] = (b0 & 0x0F) as i8;
        hi0[k] = (b0 >> 4) as i8;
        lo1[k] = (b1 & 0x0F) as i8;
        hi1[k] = (b1 >> 4) as i8;
    }
    let (x16, _) = xb.as_chunks::<16>();
    (dot_i8_chunk16(&lo0, &x16[0]) + dot_i8_chunk16(&hi0, &x16[1]))
        + (dot_i8_chunk16(&lo1, &x16[2]) + dot_i8_chunk16(&hi1, &x16[3]))
}

#[inline(always)]
fn dot_q4_split16_with_g8(
    w_q4: &[u8],
    w_scales: &[f32],
    x_q: &[i8],
    x_g8: &[i32],
    groups: usize,
) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mask = u8x16_splat(0x0F);
        let mut total = 0.0f32;
        for g in 0..groups {
            let (w16, _) = w_q4[g * 32..(g + 1) * 32].as_chunks::<16>();
            let (x16, _) = x_q[g * 64..(g + 1) * 64].as_chunks::<16>();
            let b0 = load_u8x16_unaligned(&w16[0]);
            let b1 = load_u8x16_unaligned(&w16[1]);
            let dot_u = dot64_q4_u_i8_wasm(
                v128_and(b0, mask),
                u8x16_shr(b0, 4),
                v128_and(b1, mask),
                u8x16_shr(b1, 4),
                load_i8x16_unaligned(&x16[0]),
                load_i8x16_unaligned(&x16[1]),
                load_i8x16_unaligned(&x16[2]),
                load_i8x16_unaligned(&x16[3]),
            );
            total += ((dot_u - x_g8[g]) as f32) * w_scales[g];
        }
        total
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (wc, _) = w_q4.as_chunks::<32>();
        let (xc, _) = x_q.as_chunks::<64>();
        let mut total = 0.0f32;
        for g in 0..groups {
            let dot_u = dot64_q4_u_i8_native(&wc[g], &xc[g]);
            total += ((dot_u - x_g8[g]) as f32) * w_scales[g];
        }
        total
    }
}

/// Computes `sum_g (dot_i8(w_g, x_g) as f32) * w_scales[g]` for one split-16 `Q4_G64` row
/// against a pre-quantized INT8 vector `x_q` (`cols` must be a multiple of 64).
///
/// The caller multiplies the returned scalar by `x_scale`.
#[inline]
#[must_use]
pub fn dot_q4_split16_g64_i8(w_q4: &[u8], w_scales: &[f32], x_q: &[i8], cols: usize) -> f32 {
    let groups = (cols / 64)
        .min(w_scales.len())
        .min(w_q4.len() / 32)
        .min(x_q.len() / 64);
    let mut g8_stack = [0i32; MAX_STACK_Q4_GROUPS];
    let mut g8_heap = Vec::new();
    let x_g8: &[i32] = if groups <= MAX_STACK_Q4_GROUPS {
        compute_group_sums_x8(x_q, groups, &mut g8_stack[..groups]);
        &g8_stack[..groups]
    } else {
        g8_heap.resize(groups, 0);
        compute_group_sums_x8(x_q, groups, &mut g8_heap);
        &g8_heap
    };
    dot_q4_split16_with_g8(w_q4, w_scales, x_q, x_g8, groups)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dot_q4_row_group_wasm(
    row: &[u8],
    off_b: usize,
    mask: v128,
    vx0: v128,
    vx1: v128,
    vx2: v128,
    vx3: v128,
) -> i32 {
    let (w, _) = row[off_b..off_b + 32].as_chunks::<16>();
    let b0 = load_u8x16_unaligned(&w[0]);
    let b1 = load_u8x16_unaligned(&w[1]);
    dot64_q4_u_i8_wasm(
        v128_and(b0, mask),
        u8x16_shr(b0, 4),
        v128_and(b1, mask),
        u8x16_shr(b1, 4),
        vx0,
        vx1,
        vx2,
        vx3,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dot4_q4_split16_with_g8(
    r0: &[u8],
    s0: &[f32],
    r1: &[u8],
    s1: &[f32],
    r2: &[u8],
    s2: &[f32],
    r3: &[u8],
    s3: &[f32],
    x_q: &[i8],
    x_g8: &[i32],
    groups: usize,
) -> [f32; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mask = u8x16_splat(0x0F);
        let mut vacc = f32x4_splat(0.0);
        for g in 0..groups {
            let off_b = g * 32;
            let (x16, _) = x_q[g * 64..(g + 1) * 64].as_chunks::<16>();
            let vx0 = load_i8x16_unaligned(&x16[0]);
            let vx1 = load_i8x16_unaligned(&x16[1]);
            let vx2 = load_i8x16_unaligned(&x16[2]);
            let vx3 = load_i8x16_unaligned(&x16[3]);
            let d0 = dot_q4_row_group_wasm(r0, off_b, mask, vx0, vx1, vx2, vx3);
            let d1 = dot_q4_row_group_wasm(r1, off_b, mask, vx0, vx1, vx2, vx3);
            let d2 = dot_q4_row_group_wasm(r2, off_b, mask, vx0, vx1, vx2, vx3);
            let d3 = dot_q4_row_group_wasm(r3, off_b, mask, vx0, vx1, vx2, vx3);
            let vd = i32x4_sub(i32x4(d0, d1, d2, d3), i32x4_splat(x_g8[g]));
            let vs = f32x4(s0[g], s1[g], s2[g], s3[g]);
            vacc = f32x4_add(vacc, f32x4_mul(f32x4_convert_i32x4(vd), vs));
        }
        [
            f32x4_extract_lane::<0>(vacc),
            f32x4_extract_lane::<1>(vacc),
            f32x4_extract_lane::<2>(vacc),
            f32x4_extract_lane::<3>(vacc),
        ]
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (w0c, _) = r0.as_chunks::<32>();
        let (w1c, _) = r1.as_chunks::<32>();
        let (w2c, _) = r2.as_chunks::<32>();
        let (w3c, _) = r3.as_chunks::<32>();
        let (xc, _) = x_q.as_chunks::<64>();
        let (mut t0, mut t1, mut t2, mut t3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for g in 0..groups {
            let xg = x_g8[g];
            let xb = &xc[g];
            t0 += ((dot64_q4_u_i8_native(&w0c[g], xb) - xg) as f32) * s0[g];
            t1 += ((dot64_q4_u_i8_native(&w1c[g], xb) - xg) as f32) * s1[g];
            t2 += ((dot64_q4_u_i8_native(&w2c[g], xb) - xg) as f32) * s2[g];
            t3 += ((dot64_q4_u_i8_native(&w3c[g], xb) - xg) as f32) * s3[g];
        }
        [t0, t1, t2, t3]
    }
}

/// 4-row-tiled split-16 `Q4_G64` matrix-vector product with pre-quantized INT8 `(x_q, x_scale)`.
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_split16_g64_vec_prequant(
    w_q4: &[u8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scale: f32,
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let groups = cols / 64;
    let row_bytes = cols / 2;
    if groups == 0 || row_bytes == 0 {
        return;
    }
    let r_lim = rows
        .min(out.len())
        .min(w_q4.len() / row_bytes)
        .min(w_scales.len() / groups);
    let x_slice = &x_q[..cols];
    let mut g8_stack = [0i32; MAX_STACK_Q4_GROUPS];
    let mut g8_heap = Vec::new();
    let x_g8: &[i32] = if groups <= MAX_STACK_Q4_GROUPS {
        compute_group_sums_x8(x_slice, groups, &mut g8_stack[..groups]);
        &g8_stack[..groups]
    } else {
        g8_heap.resize(groups, 0);
        compute_group_sums_x8(x_slice, groups, &mut g8_heap);
        &g8_heap
    };

    let mut r = 0usize;
    while r + 4 <= r_lim {
        let rb = r * row_bytes;
        let sb = r * groups;
        let dots = dot4_q4_split16_with_g8(
            &w_q4[rb..rb + row_bytes],
            &w_scales[sb..sb + groups],
            &w_q4[rb + row_bytes..rb + 2 * row_bytes],
            &w_scales[sb + groups..sb + 2 * groups],
            &w_q4[rb + 2 * row_bytes..rb + 3 * row_bytes],
            &w_scales[sb + 2 * groups..sb + 3 * groups],
            &w_q4[rb + 3 * row_bytes..rb + 4 * row_bytes],
            &w_scales[sb + 3 * groups..sb + 4 * groups],
            x_slice,
            x_g8,
            groups,
        );
        let mut v0 = dots[0] * x_scale;
        let mut v1 = dots[1] * x_scale;
        let mut v2 = dots[2] * x_scale;
        let mut v3 = dots[3] * x_scale;
        if let Some(b) = bias
            && r + 4 <= b.len()
        {
            v0 += b[r];
            v1 += b[r + 1];
            v2 += b[r + 2];
            v3 += b[r + 3];
        }
        out[r] = v0;
        out[r + 1] = v1;
        out[r + 2] = v2;
        out[r + 3] = v3;
        r += 4;
    }
    while r < r_lim {
        let rb = r * row_bytes;
        let sb = r * groups;
        let mut v = dot_q4_split16_with_g8(
            &w_q4[rb..rb + row_bytes],
            &w_scales[sb..sb + groups],
            x_slice,
            x_g8,
            groups,
        ) * x_scale;
        if let Some(b) = bias
            && let Some(&bv) = b.get(r)
        {
            v += bv;
        }
        out[r] = v;
        r += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot2x4_q4_split16_wasm(
    w0: &[u8],
    s0: &[f32],
    w1: &[u8],
    s1: &[f32],
    xs: [&[i8]; 4],
    g8s: [&[i32]; 4],
    groups: usize,
) -> ([f32; 4], [f32; 4]) {
    let mask = u8x16_splat(0x0F);
    let mut vf0 = f32x4_splat(0.0);
    let mut vf1 = f32x4_splat(0.0);
    for g in 0..groups {
        let off_b = g * 32;
        let off_x = g * 64;
        let (w0c, _) = w0[off_b..off_b + 32].as_chunks::<16>();
        let (w1c, _) = w1[off_b..off_b + 32].as_chunks::<16>();
        let b00 = load_u8x16_unaligned(&w0c[0]);
        let b01 = load_u8x16_unaligned(&w0c[1]);
        let (w0_l0, w0_h0, w0_l1, w0_h1) = (
            v128_and(b00, mask),
            u8x16_shr(b00, 4),
            v128_and(b01, mask),
            u8x16_shr(b01, 4),
        );
        let b10 = load_u8x16_unaligned(&w1c[0]);
        let b11 = load_u8x16_unaligned(&w1c[1]);
        let (w1_l0, w1_h0, w1_l1, w1_h1) = (
            v128_and(b10, mask),
            u8x16_shr(b10, 4),
            v128_and(b11, mask),
            u8x16_shr(b11, 4),
        );

        let mut d0 = [0i32; 4];
        let mut d1 = [0i32; 4];
        for j in 0..4 {
            let (xc, _) = xs[j][off_x..off_x + 64].as_chunks::<16>();
            let vx0 = load_i8x16_unaligned(&xc[0]);
            let vx1 = load_i8x16_unaligned(&xc[1]);
            let vx2 = load_i8x16_unaligned(&xc[2]);
            let vx3 = load_i8x16_unaligned(&xc[3]);
            d0[j] = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx0, vx1, vx2, vx3);
            d1[j] = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx0, vx1, vx2, vx3);
        }
        let vg8 = i32x4(g8s[0][g], g8s[1][g], g8s[2][g], g8s[3][g]);
        vf0 = f32x4_add(
            vf0,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d0[0], d0[1], d0[2], d0[3]), vg8)),
                f32x4_splat(s0[g]),
            ),
        );
        vf1 = f32x4_add(
            vf1,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d1[0], d1[1], d1[2], d1[3]), vg8)),
                f32x4_splat(s1[g]),
            ),
        );
    }
    (
        [
            f32x4_extract_lane::<0>(vf0),
            f32x4_extract_lane::<1>(vf0),
            f32x4_extract_lane::<2>(vf0),
            f32x4_extract_lane::<3>(vf0),
        ],
        [
            f32x4_extract_lane::<0>(vf1),
            f32x4_extract_lane::<1>(vf1),
            f32x4_extract_lane::<2>(vf1),
            f32x4_extract_lane::<3>(vf1),
        ],
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn dot2x2_q4_split16_wasm(
    w0: &[u8],
    s0: &[f32],
    w1: &[u8],
    s1: &[f32],
    x0: &[i8],
    x1: &[i8],
    g8_0: &[i32],
    g8_1: &[i32],
    groups: usize,
) -> ([f32; 2], [f32; 2]) {
    let mask = u8x16_splat(0x0F);
    let mut vf = f32x4_splat(0.0);
    for g in 0..groups {
        let off_b = g * 32;
        let off_x = g * 64;
        let (w0c, _) = w0[off_b..off_b + 32].as_chunks::<16>();
        let (w1c, _) = w1[off_b..off_b + 32].as_chunks::<16>();
        let (x0c, _) = x0[off_x..off_x + 64].as_chunks::<16>();
        let (x1c, _) = x1[off_x..off_x + 64].as_chunks::<16>();

        let b00 = load_u8x16_unaligned(&w0c[0]);
        let b01 = load_u8x16_unaligned(&w0c[1]);
        let (w0_l0, w0_h0, w0_l1, w0_h1) = (
            v128_and(b00, mask),
            u8x16_shr(b00, 4),
            v128_and(b01, mask),
            u8x16_shr(b01, 4),
        );
        let b10 = load_u8x16_unaligned(&w1c[0]);
        let b11 = load_u8x16_unaligned(&w1c[1]);
        let (w1_l0, w1_h0, w1_l1, w1_h1) = (
            v128_and(b10, mask),
            u8x16_shr(b10, 4),
            v128_and(b11, mask),
            u8x16_shr(b11, 4),
        );

        let (vx00, vx01, vx02, vx03) = (
            load_i8x16_unaligned(&x0c[0]),
            load_i8x16_unaligned(&x0c[1]),
            load_i8x16_unaligned(&x0c[2]),
            load_i8x16_unaligned(&x0c[3]),
        );
        let d00 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx00, vx01, vx02, vx03);
        let d10 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx00, vx01, vx02, vx03);

        let (vx10, vx11, vx12, vx13) = (
            load_i8x16_unaligned(&x1c[0]),
            load_i8x16_unaligned(&x1c[1]),
            load_i8x16_unaligned(&x1c[2]),
            load_i8x16_unaligned(&x1c[3]),
        );
        let d01 = dot64_q4_u_i8_wasm(w0_l0, w0_h0, w0_l1, w0_h1, vx10, vx11, vx12, vx13);
        let d11 = dot64_q4_u_i8_wasm(w1_l0, w1_h0, w1_l1, w1_h1, vx10, vx11, vx12, vx13);

        let vg8 = i32x4(g8_0[g], g8_1[g], g8_0[g], g8_1[g]);
        let vs = f32x4(s0[g], s0[g], s1[g], s1[g]);
        vf = f32x4_add(
            vf,
            f32x4_mul(
                f32x4_convert_i32x4(i32x4_sub(i32x4(d00, d01, d10, d11), vg8)),
                vs,
            ),
        );
    }
    (
        [f32x4_extract_lane::<0>(vf), f32x4_extract_lane::<1>(vf)],
        [f32x4_extract_lane::<2>(vf), f32x4_extract_lane::<3>(vf)],
    )
}

/// Batched split-16 `Q4_G64` GEMM (`out[t, r] = dot(w[r], x[t])`) with pre-quantized INT8
/// `x_q[seq, cols]`. Amortizes 4-bit nibble unpacking across 4 tokens per tile.
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_split16_g64_batch_prequant(
    w_q4: &[u8],
    w_scales: &[f32],
    x_q: &[i8],
    x_scales: &[f32],
    seq: usize,
    rows: usize,
    cols: usize,
    out: &mut [f32],
) {
    let groups = cols / 64;
    let row_bytes = cols / 2;
    if groups == 0 || row_bytes == 0 || seq == 0 || rows == 0 {
        return;
    }
    if seq == 1 {
        linear_q4_split16_g64_vec_prequant(
            w_q4,
            w_scales,
            &x_q[..cols],
            x_scales[0],
            None,
            rows,
            cols,
            &mut out[..rows],
        );
        return;
    }

    let mut g8_all = vec![0i32; seq * groups];
    for t in 0..seq {
        compute_group_sums_x8(
            &x_q[t * cols..(t + 1) * cols],
            groups,
            &mut g8_all[t * groups..(t + 1) * groups],
        );
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut r = 0usize;
        while r + 2 <= rows {
            let w0 = &w_q4[r * row_bytes..(r + 1) * row_bytes];
            let s0 = &w_scales[r * groups..(r + 1) * groups];
            let w1 = &w_q4[(r + 1) * row_bytes..(r + 2) * row_bytes];
            let s1 = &w_scales[(r + 1) * groups..(r + 2) * groups];

            let mut t = 0usize;
            while t + 4 <= seq {
                let (d0, d1) = dot2x4_q4_split16_wasm(
                    w0,
                    s0,
                    w1,
                    s1,
                    [
                        &x_q[t * cols..(t + 1) * cols],
                        &x_q[(t + 1) * cols..(t + 2) * cols],
                        &x_q[(t + 2) * cols..(t + 3) * cols],
                        &x_q[(t + 3) * cols..(t + 4) * cols],
                    ],
                    [
                        &g8_all[t * groups..(t + 1) * groups],
                        &g8_all[(t + 1) * groups..(t + 2) * groups],
                        &g8_all[(t + 2) * groups..(t + 3) * groups],
                        &g8_all[(t + 3) * groups..(t + 4) * groups],
                    ],
                    groups,
                );
                for j in 0..4 {
                    let xs = x_scales[t + j];
                    let o = (t + j) * rows + r;
                    out[o] = d0[j] * xs;
                    out[o + 1] = d1[j] * xs;
                }
                t += 4;
            }
            while t + 2 <= seq {
                let (d0, d1) = dot2x2_q4_split16_wasm(
                    w0,
                    s0,
                    w1,
                    s1,
                    &x_q[t * cols..(t + 1) * cols],
                    &x_q[(t + 1) * cols..(t + 2) * cols],
                    &g8_all[t * groups..(t + 1) * groups],
                    &g8_all[(t + 1) * groups..(t + 2) * groups],
                    groups,
                );
                for j in 0..2 {
                    let xs = x_scales[t + j];
                    let o = (t + j) * rows + r;
                    out[o] = d0[j] * xs;
                    out[o + 1] = d1[j] * xs;
                }
                t += 2;
            }
            if t < seq {
                let xt = &x_q[t * cols..(t + 1) * cols];
                let gt = &g8_all[t * groups..(t + 1) * groups];
                let xs = x_scales[t];
                let o = t * rows + r;
                out[o] = dot_q4_split16_with_g8(w0, s0, xt, gt, groups) * xs;
                out[o + 1] = dot_q4_split16_with_g8(w1, s1, xt, gt, groups) * xs;
            }
            r += 2;
        }
        if r < rows {
            let w_row = &w_q4[r * row_bytes..(r + 1) * row_bytes];
            let s_row = &w_scales[r * groups..(r + 1) * groups];
            for t in 0..seq {
                let x_row = &x_q[t * cols..(t + 1) * cols];
                out[t * rows + r] = dot_q4_split16_with_g8(
                    w_row,
                    s_row,
                    x_row,
                    &g8_all[t * groups..(t + 1) * groups],
                    groups,
                ) * x_scales[t];
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut t = 0usize;
        while t + 4 <= seq {
            let (x0c, _) = x_q[t * cols..(t + 1) * cols].as_chunks::<64>();
            let (x1c, _) = x_q[(t + 1) * cols..(t + 2) * cols].as_chunks::<64>();
            let (x2c, _) = x_q[(t + 2) * cols..(t + 3) * cols].as_chunks::<64>();
            let (x3c, _) = x_q[(t + 3) * cols..(t + 4) * cols].as_chunks::<64>();
            let g8_0 = &g8_all[t * groups..(t + 1) * groups];
            let g8_1 = &g8_all[(t + 1) * groups..(t + 2) * groups];
            let g8_2 = &g8_all[(t + 2) * groups..(t + 3) * groups];
            let g8_3 = &g8_all[(t + 3) * groups..(t + 4) * groups];
            let xs0 = x_scales[t];
            let xs1 = x_scales[t + 1];
            let xs2 = x_scales[t + 2];
            let xs3 = x_scales[t + 3];
            let o0 = t * rows;
            let o1 = (t + 1) * rows;
            let o2 = (t + 2) * rows;
            let o3 = (t + 3) * rows;

            for r in 0..rows {
                let (wc, _) = w_q4[r * row_bytes..(r + 1) * row_bytes].as_chunks::<32>();
                let s_row = &w_scales[r * groups..(r + 1) * groups];
                let (mut f0, mut f1, mut f2, mut f3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for g in 0..groups {
                    let wb = &wc[g];
                    let mut lo0 = [0i8; 16];
                    let mut hi0 = [0i8; 16];
                    let mut lo1 = [0i8; 16];
                    let mut hi1 = [0i8; 16];
                    for k in 0..16 {
                        let b0 = wb[k];
                        let b1 = wb[16 + k];
                        lo0[k] = (b0 & 0x0F) as i8;
                        hi0[k] = (b0 >> 4) as i8;
                        lo1[k] = (b1 & 0x0F) as i8;
                        hi1[k] = (b1 >> 4) as i8;
                    }
                    let (c0, _) = x0c[g].as_chunks::<16>();
                    let (c1, _) = x1c[g].as_chunks::<16>();
                    let (c2, _) = x2c[g].as_chunks::<16>();
                    let (c3, _) = x3c[g].as_chunks::<16>();
                    let a0 = (dot_i8_chunk16(&lo0, &c0[0]) + dot_i8_chunk16(&hi0, &c0[1]))
                        + (dot_i8_chunk16(&lo1, &c0[2]) + dot_i8_chunk16(&hi1, &c0[3]))
                        - g8_0[g];
                    let a1 = (dot_i8_chunk16(&lo0, &c1[0]) + dot_i8_chunk16(&hi0, &c1[1]))
                        + (dot_i8_chunk16(&lo1, &c1[2]) + dot_i8_chunk16(&hi1, &c1[3]))
                        - g8_1[g];
                    let a2 = (dot_i8_chunk16(&lo0, &c2[0]) + dot_i8_chunk16(&hi0, &c2[1]))
                        + (dot_i8_chunk16(&lo1, &c2[2]) + dot_i8_chunk16(&hi1, &c2[3]))
                        - g8_2[g];
                    let a3 = (dot_i8_chunk16(&lo0, &c3[0]) + dot_i8_chunk16(&hi0, &c3[1]))
                        + (dot_i8_chunk16(&lo1, &c3[2]) + dot_i8_chunk16(&hi1, &c3[3]))
                        - g8_3[g];
                    let ws = s_row[g];
                    f0 += (a0 as f32) * ws;
                    f1 += (a1 as f32) * ws;
                    f2 += (a2 as f32) * ws;
                    f3 += (a3 as f32) * ws;
                }
                out[o0 + r] = f0 * xs0;
                out[o1 + r] = f1 * xs1;
                out[o2 + r] = f2 * xs2;
                out[o3 + r] = f3 * xs3;
            }
            t += 4;
        }
        while t < seq {
            linear_q4_split16_g64_vec_prequant(
                w_q4,
                w_scales,
                &x_q[t * cols..(t + 1) * cols],
                x_scales[t],
                None,
                rows,
                cols,
                &mut out[t * rows..(t + 1) * rows],
            );
            t += 1;
        }
    }
}

/// 4-row-tiled indexed row-subset split-16 `Q4_G64` projection (e.g. lexical shortlist / sparse
/// output head): `out[i] = dot_q4_split16_g64_i8(w[row], x_q) * x_scale + bias[row]`.
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_split16_g64_subset(
    w_q4: &[u8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    x_q: &[i8],
    x_scale: f32,
    cols: usize,
    row_indices: &[u16],
    out: &mut [f32],
) {
    let groups = cols / 64;
    let row_bytes = cols / 2;
    if groups == 0 || row_bytes == 0 {
        return;
    }
    let n = row_indices.len().min(out.len());
    let u_slice = &x_q[..cols];
    let mut g8_stack = [0i32; MAX_STACK_Q4_GROUPS];
    let mut g8_heap = Vec::new();
    let u_g8: &[i32] = if groups <= MAX_STACK_Q4_GROUPS {
        compute_group_sums_x8(u_slice, groups, &mut g8_stack[..groups]);
        &g8_stack[..groups]
    } else {
        g8_heap.resize(groups, 0);
        compute_group_sums_x8(u_slice, groups, &mut g8_heap);
        &g8_heap
    };

    let mut i = 0usize;
    while i + 4 <= n {
        let t0 = usize::from(row_indices[i]);
        let t1 = usize::from(row_indices[i + 1]);
        let t2 = usize::from(row_indices[i + 2]);
        let t3 = usize::from(row_indices[i + 3]);
        let dots = dot4_q4_split16_with_g8(
            &w_q4[t0 * row_bytes..(t0 + 1) * row_bytes],
            &w_scales[t0 * groups..(t0 + 1) * groups],
            &w_q4[t1 * row_bytes..(t1 + 1) * row_bytes],
            &w_scales[t1 * groups..(t1 + 1) * groups],
            &w_q4[t2 * row_bytes..(t2 + 1) * row_bytes],
            &w_scales[t2 * groups..(t2 + 1) * groups],
            &w_q4[t3 * row_bytes..(t3 + 1) * row_bytes],
            &w_scales[t3 * groups..(t3 + 1) * groups],
            u_slice,
            u_g8,
            groups,
        );
        let b0 = bias.map_or(0.0, |b| b[t0]);
        let b1 = bias.map_or(0.0, |b| b[t1]);
        let b2 = bias.map_or(0.0, |b| b[t2]);
        let b3 = bias.map_or(0.0, |b| b[t3]);
        out[i] = dots[0] * x_scale + b0;
        out[i + 1] = dots[1] * x_scale + b1;
        out[i + 2] = dots[2] * x_scale + b2;
        out[i + 3] = dots[3] * x_scale + b3;
        i += 4;
    }
    while i < n {
        let tid = usize::from(row_indices[i]);
        let rb = tid * row_bytes;
        let sb = tid * groups;
        let b = bias.map_or(0.0, |bs| bs[tid]);
        out[i] = dot_q4_split16_with_g8(
            &w_q4[rb..rb + row_bytes],
            &w_scales[sb..sb + groups],
            u_slice,
            u_g8,
            groups,
        ) * x_scale
            + b;
        i += 1;
    }
}

/// Paired 2-query indexed row-subset split-16 `Q4_G64` projection sharing one `row_indices`
/// stream: unpacks each selected Q4 weight row once for both beams.
#[allow(clippy::too_many_arguments)]
pub fn linear_q4_split16_g64_subset_pair(
    w_q4: &[u8],
    w_scales: &[f32],
    bias: Option<&[f32]>,
    x_q0: &[i8],
    x_scale0: f32,
    x_q1: &[i8],
    x_scale1: f32,
    cols: usize,
    row_indices: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let groups = cols / 64;
    let row_bytes = cols / 2;
    if groups == 0 || row_bytes == 0 {
        return;
    }
    let n = row_indices.len().min(out0.len()).min(out1.len());
    let u0 = &x_q0[..cols];
    let u1 = &x_q1[..cols];

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let mut g8_0 = [0i32; MAX_STACK_Q4_GROUPS];
        let mut g8_1 = [0i32; MAX_STACK_Q4_GROUPS];
        let mut g8_0_h = Vec::new();
        let mut g8_1_h = Vec::new();
        let (ug0, ug1): (&[i32], &[i32]) = if groups <= MAX_STACK_Q4_GROUPS {
            compute_group_sums_x8(u0, groups, &mut g8_0[..groups]);
            compute_group_sums_x8(u1, groups, &mut g8_1[..groups]);
            (&g8_0[..groups], &g8_1[..groups])
        } else {
            g8_0_h.resize(groups, 0);
            g8_1_h.resize(groups, 0);
            compute_group_sums_x8(u0, groups, &mut g8_0_h);
            compute_group_sums_x8(u1, groups, &mut g8_1_h);
            (&g8_0_h, &g8_1_h)
        };

        let mut i = 0usize;
        while i + 2 <= n {
            let t0 = usize::from(row_indices[i]);
            let t1 = usize::from(row_indices[i + 1]);
            let (d0, d1) = dot2x2_q4_split16_wasm(
                &w_q4[t0 * row_bytes..(t0 + 1) * row_bytes],
                &w_scales[t0 * groups..(t0 + 1) * groups],
                &w_q4[t1 * row_bytes..(t1 + 1) * row_bytes],
                &w_scales[t1 * groups..(t1 + 1) * groups],
                u0,
                u1,
                ug0,
                ug1,
                groups,
            );
            let b0 = bias.map_or(0.0, |b| b[t0]);
            let b1 = bias.map_or(0.0, |b| b[t1]);
            out0[i] = d0[0] * x_scale0 + b0;
            out1[i] = d0[1] * x_scale1 + b0;
            out0[i + 1] = d1[0] * x_scale0 + b1;
            out1[i + 1] = d1[1] * x_scale1 + b1;
            i += 2;
        }
        if i < n {
            let tid = usize::from(row_indices[i]);
            let rb = tid * row_bytes;
            let sb = tid * groups;
            let b = bias.map_or(0.0, |bs| bs[tid]);
            out0[i] = dot_q4_split16_with_g8(
                &w_q4[rb..rb + row_bytes],
                &w_scales[sb..sb + groups],
                u0,
                ug0,
                groups,
            ) * x_scale0
                + b;
            out1[i] = dot_q4_split16_with_g8(
                &w_q4[rb..rb + row_bytes],
                &w_scales[sb..sb + groups],
                u1,
                ug1,
                groups,
            ) * x_scale1
                + b;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        linear_q4_split16_g64_subset(
            w_q4,
            w_scales,
            bias,
            u0,
            x_scale0,
            cols,
            &row_indices[..n],
            &mut out0[..n],
        );
        linear_q4_split16_g64_subset(
            w_q4,
            w_scales,
            bias,
            u1,
            x_scale1,
            cols,
            &row_indices[..n],
            &mut out1[..n],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_i8::quantize_vec_i8;

    #[test]
    fn test_should_match_dequant_f32_reference_for_q4_split16_g64() {
        let rows = 7;
        let cols = 128;
        let groups = cols / 64;
        let row_bytes = cols / 2;
        let seq = 5;

        let w_q4: Vec<u8> = (0..rows * row_bytes)
            .map(|i| (((i * 7 + 3) % 16) as u8) | ((((i * 11 + 5) % 16) as u8) << 4))
            .collect();
        let w_scales: Vec<f32> = (0..rows * groups)
            .map(|i| 0.02 + (i as f32) * 0.005)
            .collect();
        let bias: Vec<f32> = (0..rows).map(|r| (r as f32) * 0.15 - 0.3).collect();

        // Dequantize full weight matrix for reference
        let mut w_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequant_row_q4_split16_g64(
                &w_q4[r * row_bytes..(r + 1) * row_bytes],
                &w_scales[r * groups..(r + 1) * groups],
                cols,
                &mut w_f32[r * cols..(r + 1) * cols],
            );
        }

        let x_f32: Vec<f32> = (0..seq * cols)
            .map(|i| ((i as f32) * 0.17).cos() * 1.5)
            .collect();
        let mut x_q = vec![0i8; seq * cols];
        let mut x_scales = vec![0.0f32; seq];
        for t in 0..seq {
            x_scales[t] = quantize_vec_i8(
                &x_f32[t * cols..(t + 1) * cols],
                &mut x_q[t * cols..(t + 1) * cols],
            );
        }

        // Single-row dot + vec
        let mut vec_out = vec![0.0f32; rows];
        linear_q4_split16_g64_vec_prequant(
            &w_q4,
            &w_scales,
            &x_q[..cols],
            x_scales[0],
            Some(&bias),
            rows,
            cols,
            &mut vec_out,
        );
        for r in 0..rows {
            let dot_ref: f32 = (0..cols)
                .map(|k| w_f32[r * cols + k] * (f32::from(x_q[k]) * x_scales[0]))
                .sum();
            let d = dot_q4_split16_g64_i8(
                &w_q4[r * row_bytes..(r + 1) * row_bytes],
                &w_scales[r * groups..(r + 1) * groups],
                &x_q[..cols],
                cols,
            ) * x_scales[0];
            assert!((d - dot_ref).abs() < 1e-4);
            assert!((vec_out[r] - (dot_ref + bias[r])).abs() < 1e-4);
        }

        // Batched GEMM
        let mut batch_out = vec![0.0f32; seq * rows];
        linear_q4_split16_g64_batch_prequant(
            &w_q4,
            &w_scales,
            &x_q,
            &x_scales,
            seq,
            rows,
            cols,
            &mut batch_out,
        );
        for t in 0..seq {
            for r in 0..rows {
                let ref_val: f32 = (0..cols)
                    .map(|k| w_f32[r * cols + k] * (f32::from(x_q[t * cols + k]) * x_scales[t]))
                    .sum();
                assert!((batch_out[t * rows + r] - ref_val).abs() < 1e-4);
            }
        }

        // Subset & paired subset
        let indices = [5u16, 2, 6, 0, 3];
        let mut s0 = vec![0.0f32; indices.len()];
        let mut p0 = vec![0.0f32; indices.len()];
        let mut p1 = vec![0.0f32; indices.len()];
        linear_q4_split16_g64_subset(
            &w_q4,
            &w_scales,
            Some(&bias),
            &x_q[..cols],
            x_scales[0],
            cols,
            &indices,
            &mut s0,
        );
        linear_q4_split16_g64_subset_pair(
            &w_q4,
            &w_scales,
            Some(&bias),
            &x_q[..cols],
            x_scales[0],
            &x_q[cols..2 * cols],
            x_scales[1],
            cols,
            &indices,
            &mut p0,
            &mut p1,
        );
        for (i, &row) in indices.iter().enumerate() {
            let r = usize::from(row);
            assert!((s0[i] - vec_out[r]).abs() < 1e-4);
            assert!((p0[i] - s0[i]).abs() < 1e-4);
            let ref1: f32 = (0..cols)
                .map(|k| w_f32[r * cols + k] * (f32::from(x_q[cols + k]) * x_scales[1]))
                .sum::<f32>()
                + bias[r];
            assert!((p1[i] - ref1).abs() < 1e-4);
        }
    }
}

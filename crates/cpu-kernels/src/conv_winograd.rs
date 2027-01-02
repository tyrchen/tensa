//! Winograd `F(2×2, 3×3)` fast 2D convolution microkernel (`2.25×` MAC reduction vs direct 3×3
//! im2col) backed by packed `4×8` outer-product SIMD GEMM (`clade:DES-605`).

use crate::{
    conv::Conv2dParams,
    packed_gemm::{
        EpilogueAct, apply_linear_epilogue_scalar as apply_act, linear_batch_packed, pack_rhs_f32,
        packed_rhs_len,
    },
    simd_act::{gelu_exact_inplace, silu_inplace},
};

/// Transforms a `3×3` filter `[C_out, C_in, 3, 3]` into 16 packed Winograd planes
/// `[16, packed_rhs_len(C_out, C_in)]`.
fn transform_and_pack_filter_3x3(
    weight: &[f32],
    c_out: usize,
    c_in: usize,
    u_plane_tmp: &mut [f32],
    u_packed: &mut [f32],
) {
    let oc_ic = c_out * c_in;
    let p_len = packed_rhs_len(c_out, c_in);

    // First compute all 16 Winograd planes [16, c_out, c_in]
    for oc in 0..c_out {
        for ic in 0..c_in {
            let g = &weight[(oc * c_in + ic) * 9..(oc * c_in + ic) * 9 + 9];
            // T = G * g (4x3)
            let mut t = [[0.0f32; 3]; 4];
            for j in 0..3 {
                let g0 = g[j];
                let g1 = g[3 + j];
                let g2 = g[6 + j];
                t[0][j] = g0;
                t[1][j] = 0.5 * (g0 + g1 + g2);
                t[2][j] = 0.5 * (g0 - g1 + g2);
                t[3][j] = g2;
            }
            // U = T * G^T (4x4)
            let idx = oc * c_in + ic;
            for (i, t_row) in t.iter().enumerate() {
                let t0 = t_row[0];
                let t1 = t_row[1];
                let t2 = t_row[2];
                let u0 = t0;
                let u1 = 0.5 * (t0 + t1 + t2);
                let u2 = 0.5 * (t0 - t1 + t2);
                let u3 = t2;
                let row_p = i * 4;
                u_plane_tmp[row_p * oc_ic + idx] = u0;
                u_plane_tmp[(row_p + 1) * oc_ic + idx] = u1;
                u_plane_tmp[(row_p + 2) * oc_ic + idx] = u2;
                u_plane_tmp[(row_p + 3) * oc_ic + idx] = u3;
            }
        }
    }

    for p in 0..16 {
        pack_rhs_f32(
            &u_plane_tmp[p * oc_ic..(p + 1) * oc_ic],
            c_out,
            c_in,
            &mut u_packed[p * p_len..(p + 1) * p_len],
        );
    }
}

/// Returns the required `f32` buffer length for [`prepack_winograd_3x3_filter`].
#[must_use]
pub const fn winograd_3x3_packed_filter_len(out_channels: usize, in_channels: usize) -> usize {
    16 * packed_rhs_len(out_channels, in_channels)
}

/// Pre-transforms and packs a static `3×3` convolution weight `[C_out, C_in, 3, 3]` into 16
/// Winograd `F(2×2, 3×3)` packed GEMM planes once at model load time so
/// [`conv2d_winograd_3x3_prepacked`] skips all per-inference filter transformation and packing.
pub fn prepack_winograd_3x3_filter(
    weight: &[f32],
    out_channels: usize,
    in_channels: usize,
    dst: &mut [f32],
) {
    let oc_ic = out_channels * in_channels;
    let mut u_plane_tmp = vec![0.0f32; 16 * oc_ic];
    transform_and_pack_filter_3x3(weight, out_channels, in_channels, &mut u_plane_tmp, dst);
}

/// Runs Winograd `F(2×2, 3×3)` (`groups = 1, stride = 1, pad = 1, dilation = 1`) using a
/// pre-transformed filter produced by [`prepack_winograd_3x3_filter`].
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn conv2d_winograd_3x3_prepacked(
    input: &[f32],
    packed_filter: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    h: usize,
    w: usize,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let total_tiles = h.div_ceil(2) * w.div_ceil(2);
    conv2d_winograd_3x3_prepacked_tile_range(
        input,
        packed_filter,
        bias,
        in_channels,
        out_channels,
        h,
        w,
        0,
        total_tiles,
        act,
        out,
        scratch,
    );
}

/// Tile-sharded Winograd `F(2×2, 3×3)` operating on 2×2 output tiles `[tile_start..tile_end)`,
/// enabling lock-free multithreading across `rayon` or WASM Worker threads without duplicating
/// Winograd transforms or packed GEMM kernels.
#[cfg_attr(target_arch = "wasm32", inline(never))]
#[allow(clippy::too_many_arguments)]
pub fn conv2d_winograd_3x3_prepacked_tile_range(
    input: &[f32],
    packed_filter: &[f32],
    bias: Option<&[f32]>,
    in_channels: usize,
    out_channels: usize,
    h: usize,
    w: usize,
    tile_start: usize,
    tile_end: usize,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let total_tiles = h.div_ceil(2) * w.div_ceil(2);
    let t_end = tile_end.min(total_tiles);
    if in_channels == 0 || out_channels == 0 || h == 0 || w == 0 || tile_start >= t_end {
        return;
    }
    const TILE_BATCH: usize = 64;
    let v_buf_len = 16 * TILE_BATCH * in_channels;
    let m_buf_len = 16 * TILE_BATCH * out_channels;
    let needed = v_buf_len + m_buf_len;
    if scratch.len() < needed {
        scratch.resize(needed, 0.0);
    }
    let (v_buf, m_rest) = scratch.split_at_mut(v_buf_len);
    let m_buf = &mut m_rest[..m_buf_len];
    conv2d_winograd_3x3_with_packed_filter(
        input,
        packed_filter,
        bias,
        in_channels,
        out_channels,
        h,
        w,
        tile_start,
        t_end,
        act,
        out,
        v_buf,
        m_buf,
    );
}

/// Runs Winograd `F(2×2, 3×3)` for `groups == 1, kernel == 3×3, stride == 1, pad == 1,
/// dilation == 1` with fused epilogue activation.
#[cfg_attr(target_arch = "wasm32", inline(never))]
pub(crate) fn conv2d_winograd_3x3_s1_p1(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: Conv2dParams,
    act: EpilogueAct,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) {
    let c_in = p.in_channels;
    let c_out = p.out_channels;
    const TILE_BATCH: usize = 64;
    let oc_ic = c_out * c_in;
    let p_len = packed_rhs_len(c_out, c_in);
    let u_tmp_len = 16 * oc_ic;
    let u_pack_len = 16 * p_len;
    let v_buf_len = 16 * TILE_BATCH * c_in;
    let m_buf_len = 16 * TILE_BATCH * c_out;
    let needed = u_tmp_len + u_pack_len + v_buf_len + m_buf_len;
    if scratch.len() < needed {
        scratch.resize(needed, 0.0);
    }

    let (u_plane_tmp, rest) = scratch.split_at_mut(u_tmp_len);
    let (u_packed, rest) = rest.split_at_mut(u_pack_len);
    let (v_buf, m_buf) = rest.split_at_mut(v_buf_len);
    let m_buf = &mut m_buf[..m_buf_len];

    transform_and_pack_filter_3x3(weight, c_out, c_in, u_plane_tmp, u_packed);
    let total_tiles = p.in_h.div_ceil(2) * p.in_w.div_ceil(2);
    conv2d_winograd_3x3_with_packed_filter(
        input,
        u_packed,
        bias,
        c_in,
        c_out,
        p.in_h,
        p.in_w,
        0,
        total_tiles,
        act,
        out,
        v_buf,
        m_buf,
    );
}

#[allow(clippy::too_many_arguments)]
fn conv2d_winograd_3x3_with_packed_filter(
    input: &[f32],
    u_packed: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    range_start: usize,
    range_end: usize,
    act: EpilogueAct,
    out: &mut [f32],
    v_buf: &mut [f32],
    m_buf: &mut [f32],
) {
    let hw = h * w;
    let tw = w.div_ceil(2);
    const TILE_BATCH: usize = 64;
    let p_len = packed_rhs_len(c_out, c_in);

    let mut tile_start = range_start;
    while tile_start < range_end {
        let tb = (range_end - tile_start).min(TILE_BATCH);
        let v_plane_stride = tb * c_in;
        let m_plane_stride = tb * c_out;

        // 1. Input transform V = B^T * d * B for tb tiles -> v_buf[16, tb, c_in]
        // Loop `ic` outer so each channel's 2D spatial plane stays L1-resident across all tiles.
        for ic in 0..c_in {
            let in_c = &input[ic * hw..(ic + 1) * hw];
            for ti in 0..tb {
                let tile_idx = tile_start + ti;
                let ty = tile_idx / tw;
                let tx = tile_idx % tw;
                let y0 = (ty * 2) as isize - 1;
                let x0 = (tx * 2) as isize - 1;
                let is_interior =
                    y0 >= 0 && x0 >= 0 && (y0 as usize + 3) < h && (x0 as usize + 3) < w;

                let mut d = [[0.0f32; 4]; 4];
                if is_interior {
                    let y0u = y0 as usize;
                    let x0u = x0 as usize;
                    for (r, d_row) in d.iter_mut().enumerate() {
                        let row = &in_c[(y0u + r) * w + x0u..(y0u + r) * w + x0u + 4];
                        *d_row = [row[0], row[1], row[2], row[3]];
                    }
                } else {
                    for (r, d_row) in d.iter_mut().enumerate() {
                        let iy = y0 + r as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let row_off = (iy as usize) * w;
                        for (c, cell) in d_row.iter_mut().enumerate() {
                            let ix = x0 + c as isize;
                            if ix >= 0 && ix < w as isize {
                                *cell = in_c[row_off + ix as usize];
                            }
                        }
                    }
                }

                // T = B^T * d (4x4)
                let mut t = [[0.0f32; 4]; 4];
                for j in 0..4 {
                    t[0][j] = d[0][j] - d[2][j];
                    t[1][j] = d[1][j] + d[2][j];
                    t[2][j] = d[2][j] - d[1][j];
                    t[3][j] = d[1][j] - d[3][j];
                }
                // V = T * B (4x4)
                let dst_off = ti * c_in + ic;
                for (i, t_row) in t.iter().enumerate() {
                    let t0 = t_row[0];
                    let t1 = t_row[1];
                    let t2 = t_row[2];
                    let t3 = t_row[3];
                    let row_p = i * 4;
                    v_buf[row_p * v_plane_stride + dst_off] = t0 - t2;
                    v_buf[(row_p + 1) * v_plane_stride + dst_off] = t1 + t2;
                    v_buf[(row_p + 2) * v_plane_stride + dst_off] = t2 - t1;
                    v_buf[(row_p + 3) * v_plane_stride + dst_off] = t1 - t3;
                }
            }
        }

        // 2. 16 batched packed 4x8 outer-product GEMMs: M[p] = V[p] @ U[p]^T
        for plane in 0..16 {
            linear_batch_packed(
                &v_buf[plane * v_plane_stride..(plane + 1) * v_plane_stride],
                c_in,
                tb,
                c_in,
                &u_packed[plane * p_len..(plane + 1) * p_len],
                c_out,
                None,
                &mut m_buf[plane * m_plane_stride..(plane + 1) * m_plane_stride],
                false,
                EpilogueAct::None,
            );
        }

        // 3. Output transform Y = A^T * M * A + bias + fused epilogue -> out[oc, y, x]
        for oc in 0..c_out {
            let b_oc = bias.map_or(0.0, |bs| bs[oc]);
            let out_c = &mut out[oc * hw..(oc + 1) * hw];
            for ti in 0..tb {
                let tile_idx = tile_start + ti;
                let ty = tile_idx / tw;
                let tx = tile_idx % tw;
                let oy = ty * 2;
                let ox = tx * 2;
                let src_off = ti * c_out + oc;

                let mut m = [[0.0f32; 4]; 4];
                for (r, m_row) in m.iter_mut().enumerate() {
                    let rp = r * 4;
                    m_row[0] = m_buf[rp * m_plane_stride + src_off];
                    m_row[1] = m_buf[(rp + 1) * m_plane_stride + src_off];
                    m_row[2] = m_buf[(rp + 2) * m_plane_stride + src_off];
                    m_row[3] = m_buf[(rp + 3) * m_plane_stride + src_off];
                }
                // T = A^T * M (2x4)
                let mut t = [[0.0f32; 4]; 2];
                for j in 0..4 {
                    t[0][j] = m[0][j] + m[1][j] + m[2][j];
                    t[1][j] = m[1][j] - m[2][j] - m[3][j];
                }
                // Y = T * A (2x2)
                let y00 = apply_act(t[0][0] + t[0][1] + t[0][2] + b_oc, act);
                let y01 = apply_act(t[0][1] - t[0][2] - t[0][3] + b_oc, act);
                let y10 = apply_act(t[1][0] + t[1][1] + t[1][2] + b_oc, act);
                let y11 = apply_act(t[1][1] - t[1][2] - t[1][3] + b_oc, act);

                out_c[oy * w + ox] = y00;
                if ox + 1 < w {
                    out_c[oy * w + ox + 1] = y01;
                }
                if oy + 1 < h {
                    out_c[(oy + 1) * w + ox] = y10;
                    if ox + 1 < w {
                        out_c[(oy + 1) * w + ox + 1] = y11;
                    }
                }
            }
        }

        tile_start += tb;
    }

    let full_range = range_start == 0 && range_end == h.div_ceil(2) * tw;
    if matches!(act, EpilogueAct::Silu | EpilogueAct::GeluExact) {
        if full_range {
            match act {
                EpilogueAct::Silu => silu_inplace(&mut out[..c_out * hw]),
                EpilogueAct::GeluExact => gelu_exact_inplace(&mut out[..c_out * hw]),
                _ => {}
            }
        } else {
            for oc in 0..c_out {
                let out_c = &mut out[oc * hw..(oc + 1) * hw];
                for tile_idx in range_start..range_end {
                    let oy = (tile_idx / tw) * 2;
                    let ox = (tile_idx % tw) * 2;
                    let apply_nl = |v: f32| match act {
                        EpilogueAct::Silu => crate::math::silu(v),
                        EpilogueAct::GeluExact => crate::math::gelu_exact(v),
                        _ => v,
                    };
                    out_c[oy * w + ox] = apply_nl(out_c[oy * w + ox]);
                    if ox + 1 < w {
                        out_c[oy * w + ox + 1] = apply_nl(out_c[oy * w + ox + 1]);
                    }
                    if oy + 1 < h {
                        out_c[(oy + 1) * w + ox] = apply_nl(out_c[(oy + 1) * w + ox]);
                        if ox + 1 < w {
                            out_c[(oy + 1) * w + ox + 1] = apply_nl(out_c[(oy + 1) * w + ox + 1]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conv::{Conv2dParams, conv2d_f32_fused};

    #[test]
    fn prepacked_winograd_matches_conv2d() {
        let (c_in, c_out, h, w) = (16usize, 24usize, 7usize, 9usize);
        let x: Vec<f32> = (0..c_in * h * w)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.08)
            .collect();
        let weight: Vec<f32> = (0..c_out * c_in * 9)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let bias: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.03 - 0.2).collect();
        let p = Conv2dParams {
            in_channels: c_in,
            out_channels: c_out,
            in_h: h,
            in_w: w,
            kernel_h: 3,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 1,
            pad_w: 1,
            dilation_h: 1,
            dilation_w: 1,
            groups: 1,
        };
        let mut expected = vec![0.0f32; c_out * h * w];
        let mut got = vec![0.0f32; c_out * h * w];
        let mut scratch = Vec::new();
        conv2d_f32_fused(
            &x,
            &weight,
            Some(&bias),
            p,
            EpilogueAct::Relu,
            &mut expected,
            &mut scratch,
        );
        let mut packed = vec![0.0f32; winograd_3x3_packed_filter_len(c_out, c_in)];
        prepack_winograd_3x3_filter(&weight, c_out, c_in, &mut packed);
        conv2d_winograd_3x3_prepacked(
            &x,
            &packed,
            Some(&bias),
            c_in,
            c_out,
            h,
            w,
            EpilogueAct::Relu,
            &mut got,
            &mut scratch,
        );
        for (i, (&e, &g)) in expected.iter().zip(got.iter()).enumerate() {
            assert!((e - g).abs() < 1e-5, "idx {i}: {e} vs {g}");
        }
    }
}

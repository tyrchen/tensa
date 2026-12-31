//! CPU dense/quantized GEMM, normalization, activation, RoPE, embedding, and row utility kernels.
#![forbid(unsafe_code)]

use half::bf16;
use rayon::prelude::*;
use tensa_core::Result;
use tensa_cpu::{
    CpuDispatchArgs, CpuLibraryBuilder, bf16_gemm_nn, bf16_gemm_nt, bf16_gemm_tn_f32, sgemm_f32,
    simd::{bf16_to_f32_slice, dot_f32, f32_to_bf16_slice},
};

use super::{bf16_f32, gelu_tanh_val_and_grad, silu_val_and_grad};
use crate::train::{
    BiasBwdParams, CopyRowsParams, EmbedBwdParams, GatedSplitBwdParams, GemmTrainParams,
    QuantTrainParams, RmsNormBwdParams, RopeBwdParams,
};

#[allow(clippy::too_many_arguments)]
fn dequant_row_mlx_affine(
    w_q: &[u32],
    scales: &[bf16],
    biases: &[bf16],
    row: usize,
    k: usize,
    bits: u32,
    group_size: usize,
    dst: &mut [f32],
) {
    let groups_per_row = k / group_size;
    let sb_base = row * groups_per_row;
    if bits == 4 {
        let words_per_row = k / 8;
        let w_row = &w_q[row * words_per_row..(row + 1) * words_per_row];
        let words_per_group = group_size / 8;
        for g in 0..groups_per_row {
            let sc = bf16_f32(scales[sb_base + g]);
            let bi = bf16_f32(biases[sb_base + g]);
            let w_off = g * words_per_group;
            let k_off = g * group_size;
            for wi in 0..words_per_group {
                let word = w_row[w_off + wi];
                let base = k_off + wi * 8;
                for j in 0..8 {
                    let q = ((word >> (j * 4)) & 0xF) as f32;
                    dst[base + j] = q.mul_add(sc, bi);
                }
            }
        }
    } else {
        let words_per_row = k / 4;
        let w_row = &w_q[row * words_per_row..(row + 1) * words_per_row];
        let words_per_group = group_size / 4;
        for g in 0..groups_per_row {
            let sc = bf16_f32(scales[sb_base + g]);
            let bi = bf16_f32(biases[sb_base + g]);
            let w_off = g * words_per_group;
            let k_off = g * group_size;
            for wi in 0..words_per_group {
                let word = w_row[w_off + wi];
                let base = k_off + wi * 4;
                for j in 0..4 {
                    let q = ((word >> (j * 8)) & 0xFF) as f32;
                    dst[base + j] = q.mul_add(sc, bi);
                }
            }
        }
    }
}

fn run_qmm_nt(args: &CpuDispatchArgs<'_>, bits: u32) -> Result<()> {
    let p: QuantTrainParams = args.bytes_as(5)?;
    let m = p.m as usize;
    let n = p.n as usize;
    let k = p.k as usize;
    let gs = p.group_size as usize;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let words_per_row = (k * bits as usize) / 32;
    let groups_per_row = k / gs;

    let x_bf16 = args.buffer_slice::<bf16>(0, m * k)?;
    let w_q = args.buffer_slice::<u32>(1, n * words_per_row)?;
    let scales = args.buffer_slice::<bf16>(2, n * groups_per_row)?;
    let biases = args.buffer_slice::<bf16>(3, n * groups_per_row)?;
    let y_bf16 = args.buffer_mut_slice::<bf16>(4, m * n)?;

    let mut x_f32 = vec![0.0_f32; m * k];
    bf16_to_f32_slice(x_bf16, &mut x_f32);

    if m == 1 {
        let row_out = &mut y_bf16[..n];
        row_out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let mut w_row = vec![0.0_f32; k];
            dequant_row_mlx_affine(w_q, scales, biases, r, k, bits, gs, &mut w_row);
            let acc = p.alpha * dot_f32(&x_f32, &w_row);
            let val = if p.beta != 0.0 {
                p.beta.mul_add(bf16_f32(*dst), acc)
            } else {
                acc
            };
            *dst = bf16::from_f32(val);
        });
        return Ok(());
    }

    // Tile along N (256 rows per tile) to keep dequantized weight tile hot in L2 cache while
    // executing full-speed AMX / faer GEMM.
    const TILE_N: usize = 256;
    let mut y_f32 = vec![0.0_f32; m * n];
    if p.beta != 0.0 {
        bf16_to_f32_slice(y_bf16, &mut y_f32);
    }
    let mut w_tile = vec![0.0_f32; TILE_N.min(n) * k];
    let mut c_tile = vec![0.0_f32; m * TILE_N.min(n)];

    let mut n0 = 0;
    while n0 < n {
        let bn = (n - n0).min(TILE_N);
        w_tile[..bn * k]
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(i, dst)| {
                dequant_row_mlx_affine(w_q, scales, biases, n0 + i, k, bits, gs, dst);
            });
        sgemm_f32(
            false,
            true,
            m,
            bn,
            k,
            p.alpha,
            &x_f32,
            &w_tile[..bn * k],
            0.0,
            &mut c_tile[..m * bn],
        );
        for row in 0..m {
            let y_row = &mut y_f32[row * n + n0..row * n + n0 + bn];
            let c_row = &c_tile[row * bn..(row + 1) * bn];
            if p.beta != 0.0 {
                for j in 0..bn {
                    y_row[j] = p.beta.mul_add(y_row[j], c_row[j]);
                }
            } else {
                y_row.copy_from_slice(c_row);
            }
        }
        n0 += bn;
    }
    f32_to_bf16_slice(&y_f32, y_bf16);
    Ok(())
}

fn run_qmm_nn(args: &CpuDispatchArgs<'_>, bits: u32) -> Result<()> {
    let p: QuantTrainParams = args.bytes_as(5)?;
    let m = p.m as usize;
    let n = p.n as usize;
    let k = p.k as usize;
    let gs = p.group_size as usize;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let words_per_row = (k * bits as usize) / 32;
    let groups_per_row = k / gs;

    let dy_bf16 = args.buffer_slice::<bf16>(0, m * n)?;
    let w_q = args.buffer_slice::<u32>(1, n * words_per_row)?;
    let scales = args.buffer_slice::<bf16>(2, n * groups_per_row)?;
    let biases = args.buffer_slice::<bf16>(3, n * groups_per_row)?;
    let dx_bf16 = args.buffer_mut_slice::<bf16>(4, m * k)?;

    let mut dy_f32 = vec![0.0_f32; m * n];
    bf16_to_f32_slice(dy_bf16, &mut dy_f32);

    let mut dx_f32 = vec![0.0_f32; m * k];
    if p.beta != 0.0 {
        bf16_to_f32_slice(dx_bf16, &mut dx_f32);
    }

    // Tile along N (256 rows per tile): `dx[m, k] += alpha * dy_tile[m, bn] @ W_tile[bn, k]`.
    const TILE_N: usize = 256;
    let mut w_tile = vec![0.0_f32; TILE_N.min(n) * k];
    let mut dy_tile = vec![0.0_f32; m * TILE_N.min(n)];

    let mut n0 = 0;
    while n0 < n {
        let bn = (n - n0).min(TILE_N);
        w_tile[..bn * k]
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(i, dst)| {
                dequant_row_mlx_affine(w_q, scales, biases, n0 + i, k, bits, gs, dst);
            });
        for row in 0..m {
            dy_tile[row * bn..(row + 1) * bn]
                .copy_from_slice(&dy_f32[row * n + n0..row * n + n0 + bn]);
        }
        let tile_beta = if n0 == 0 { p.beta } else { 1.0 };
        sgemm_f32(
            false,
            false,
            m,
            k,
            bn,
            p.alpha,
            &dy_tile[..m * bn],
            &w_tile[..bn * k],
            tile_beta,
            &mut dx_f32,
        );
        n0 += bn;
    }
    f32_to_bf16_slice(&dx_f32, dx_bf16);
    Ok(())
}

#[allow(clippy::too_many_lines)]
pub(super) fn register_gemm_norm_kernels(b: &mut CpuLibraryBuilder) {
    // 1. Dense BF16 forward & backward GEMMs
    b.register("bf16_gemv", |args| {
        let k = args.bytes_as::<u32>(4)? as usize;
        let n = args.bytes_as::<u32>(5)? as usize;
        let has_bias = args.bytes_as::<u32>(6)? != 0;
        let x = args.buffer_slice::<bf16>(0, k)?;
        let w = args.buffer_slice::<bf16>(1, n * k)?;
        let bias = if has_bias {
            Some(args.buffer_slice::<bf16>(2, n)?)
        } else {
            None
        };
        let out = args.buffer_mut_slice::<bf16>(3, n)?;
        bf16_gemm_nt(x, w, bias, out, 1, n, k);
        Ok(())
    });

    b.register("bf16_gemm", |args| {
        let m = args.bytes_as::<u32>(4)? as usize;
        let k = args.bytes_as::<u32>(5)? as usize;
        let n = args.bytes_as::<u32>(6)? as usize;
        let has_bias = args.bytes_as::<u32>(7)? != 0;
        let x = args.buffer_slice::<bf16>(0, m * k)?;
        let w = args.buffer_slice::<bf16>(1, n * k)?;
        let bias = if has_bias {
            Some(args.buffer_slice::<bf16>(2, n)?)
        } else {
            None
        };
        let out = args.buffer_mut_slice::<bf16>(3, m * n)?;
        bf16_gemm_nt(x, w, bias, out, m, n, k);
        Ok(())
    });

    b.register("bf16_gemm_nn", |args| {
        let p: GemmTrainParams = args.bytes_as(3)?;
        let (m, k, n) = (p.m as usize, p.k as usize, p.n as usize);
        let a = args.buffer_slice::<bf16>(0, m * k)?;
        let b_mat = args.buffer_slice::<bf16>(1, k * n)?;
        let y = args.buffer_mut_slice::<bf16>(2, m * n)?;
        bf16_gemm_nn(a, b_mat, y, m, k, n, p.alpha, p.beta);
        Ok(())
    });

    b.register("bf16_gemm_tn_f32", |args| {
        let p: GemmTrainParams = args.bytes_as(3)?;
        let (m, k, n) = (p.m as usize, p.k as usize, p.n as usize);
        let a = args.buffer_slice::<bf16>(0, k * m)?;
        let b_mat = args.buffer_slice::<bf16>(1, k * n)?;
        let c = args.buffer_mut_slice::<f32>(2, m * n)?;
        bf16_gemm_tn_f32(a, b_mat, c, m, k, n, p.alpha, p.beta);
        Ok(())
    });

    // 2. Fused zero-materialization QLoRA Q4/Q8 kernels
    b.register("qmv_nt_4b_bf16", |args| run_qmm_nt(args, 4));
    b.register("qmm_nt_4b_bf16", |args| run_qmm_nt(args, 4));
    b.register("qmv_nt_8b_bf16", |args| run_qmm_nt(args, 8));
    b.register("qmm_nt_8b_bf16", |args| run_qmm_nt(args, 8));
    b.register("qmv_nn_4b_bf16", |args| run_qmm_nn(args, 4));
    b.register("qmm_nn_4b_bf16", |args| run_qmm_nn(args, 4));
    b.register("qmv_nn_8b_bf16", |args| run_qmm_nn(args, 8));
    b.register("qmm_nn_8b_bf16", |args| run_qmm_nn(args, 8));

    // 3. Embedding, RMSNorm forward & backward
    b.register("embed_lookup_bf16", |args| {
        let seq_len = args.bytes_as::<u32>(3)? as usize;
        let d = args.bytes_as::<u32>(4)? as usize;
        let vocab = args.bytes_as::<u32>(5)? as usize;
        let scale = args.bytes_as::<f32>(6)?;
        let ids = args.buffer_slice::<i32>(0, seq_len)?;
        let table = args.buffer_slice::<bf16>(1, vocab * d)?;
        let out = args.buffer_mut_slice::<bf16>(2, seq_len * d)?;
        out.par_chunks_mut(d).enumerate().for_each(|(r, dst)| {
            let tid = ids[r];
            if tid >= 0 && (tid as usize) < vocab {
                let src = &table[(tid as usize) * d..(tid as usize + 1) * d];
                if (scale - 1.0).abs() <= f32::EPSILON {
                    dst.copy_from_slice(src);
                } else {
                    for (o, &s) in dst.iter_mut().zip(src.iter()) {
                        *o = bf16::from_f32(bf16_f32(s) * scale);
                    }
                }
            } else {
                dst.fill(bf16::ZERO);
            }
        });
        Ok(())
    });

    b.register("rmsnorm_bf16", |args| {
        let rows = args.threadgroups().0;
        let d = args.bytes_as::<u32>(3)? as usize;
        let eps = args.bytes_as::<f32>(4)?;
        let x = args.buffer_slice::<bf16>(0, rows * d)?;
        let w = args.buffer_slice::<bf16>(1, d)?;
        let y = args.buffer_mut_slice::<bf16>(2, rows * d)?;
        let mut w_f32 = vec![0.0_f32; d];
        bf16_to_f32_slice(w, &mut w_f32);
        let inv_d = 1.0_f32 / (d as f32);

        y.par_chunks_mut(d).enumerate().for_each(|(r, y_row)| {
            let x_row = &x[r * d..(r + 1) * d];
            let mut sq = 0.0_f32;
            for &xv in x_row {
                let f = bf16_f32(xv);
                sq = f.mul_add(f, sq);
            }
            let inv_rms = 1.0_f32 / (sq * inv_d + eps).sqrt();
            for j in 0..d {
                y_row[j] = bf16::from_f32(bf16_f32(x_row[j]) * inv_rms * w_f32[j]);
            }
        });
        Ok(())
    });

    b.register("rmsnorm_bwd_bf16", |args| {
        let p: RmsNormBwdParams = args.bytes_as(4)?;
        let (s, d) = (p.s as usize, p.d as usize);
        let has_w = p.has_weight != 0;
        let x = args.buffer_slice::<bf16>(0, s * d)?;
        let w = if has_w {
            Some(args.buffer_slice::<bf16>(1, d)?)
        } else {
            None
        };
        let dy = args.buffer_slice::<bf16>(2, s * d)?;
        let dx = args.buffer_mut_slice::<bf16>(3, s * d)?;
        let inv_d = 1.0_f32 / (d as f32);

        dx.par_chunks_mut(d).enumerate().for_each(|(r, dx_row)| {
            let x_row = &x[r * d..(r + 1) * d];
            let dy_row = &dy[r * d..(r + 1) * d];
            let mut sq = 0.0_f32;
            let mut dot = 0.0_f32;
            for j in 0..d {
                let xv = bf16_f32(x_row[j]);
                let dyv = bf16_f32(dy_row[j]);
                let wv = w.map_or(1.0, |ws| bf16_f32(ws[j]));
                sq = xv.mul_add(xv, sq);
                dot = (dyv * wv).mul_add(xv, dot);
            }
            let inv_rms = 1.0_f32 / (sq * inv_d + p.eps).sqrt();
            let coeff = (dot * inv_d) * inv_rms * inv_rms;
            for j in 0..d {
                let xv = bf16_f32(x_row[j]);
                let dyv = bf16_f32(dy_row[j]);
                let wv = w.map_or(1.0, |ws| bf16_f32(ws[j]));
                let mut val = inv_rms * (dyv * wv - coeff * xv);
                if p.beta != 0.0 {
                    val = p.beta.mul_add(bf16_f32(dx_row[j]), val);
                }
                dx_row[j] = bf16::from_f32(val);
            }
        });
        Ok(())
    });

    // 4. Activations (SwiGLU / GeGLU split & separate, forward & backward)
    b.register("swiglu_split_bf16", |args| {
        let rows = args.bytes_as::<u32>(2)? as usize;
        let inter = args.bytes_as::<u32>(3)? as usize;
        let gu = args.buffer_slice::<bf16>(0, rows * inter * 2)?;
        let out = args.buffer_mut_slice::<bf16>(1, rows * inter)?;
        out.par_chunks_mut(inter).enumerate().for_each(|(r, dst)| {
            let g_row = &gu[r * 2 * inter..r * 2 * inter + inter];
            let u_row = &gu[r * 2 * inter + inter..(r + 1) * 2 * inter];
            for i in 0..inter {
                let (sv, _) = silu_val_and_grad(bf16_f32(g_row[i]));
                dst[i] = bf16::from_f32(sv * bf16_f32(u_row[i]));
            }
        });
        Ok(())
    });

    b.register("swiglu_bf16", |args| {
        let count = args.bytes_as::<u32>(3)? as usize;
        let gate = args.buffer_slice::<bf16>(0, count)?;
        let up = args.buffer_slice::<bf16>(1, count)?;
        let out = args.buffer_mut_slice::<bf16>(2, count)?;
        out.par_chunks_mut(8192).enumerate().for_each(|(ci, dst)| {
            let off = ci * 8192;
            for i in 0..dst.len() {
                let (sv, _) = silu_val_and_grad(bf16_f32(gate[off + i]));
                dst[i] = bf16::from_f32(sv * bf16_f32(up[off + i]));
            }
        });
        Ok(())
    });

    b.register("swiglu_bwd_bf16", |args| {
        let count = args.bytes_as::<u32>(5)? as usize;
        let gate = args.buffer_slice::<bf16>(0, count)?;
        let up = args.buffer_slice::<bf16>(1, count)?;
        let dy = args.buffer_slice::<bf16>(2, count)?;
        let d_gate = args.buffer_mut_slice::<bf16>(3, count)?;
        let d_up = args.buffer_mut_slice::<bf16>(4, count)?;
        d_gate
            .par_chunks_mut(8192)
            .zip(d_up.par_chunks_mut(8192))
            .enumerate()
            .for_each(|(ci, (dg, du))| {
                let off = ci * 8192;
                for i in 0..dg.len() {
                    let (sv, sg) = silu_val_and_grad(bf16_f32(gate[off + i]));
                    let u = bf16_f32(up[off + i]);
                    let d = bf16_f32(dy[off + i]);
                    dg[i] = bf16::from_f32(d * u * sg);
                    du[i] = bf16::from_f32(d * sv);
                }
            });
        Ok(())
    });

    b.register("swiglu_split_bwd_bf16", |args| {
        let p: GatedSplitBwdParams = args.bytes_as(3)?;
        let (m, inter) = (p.m as usize, p.inter as usize);
        let gu = args.buffer_slice::<bf16>(0, m * 2 * inter)?;
        let dy = args.buffer_slice::<bf16>(1, m * inter)?;
        let dgu = args.buffer_mut_slice::<bf16>(2, m * 2 * inter)?;
        dgu.par_chunks_mut(2 * inter)
            .enumerate()
            .for_each(|(r, dst)| {
                let g_row = &gu[r * 2 * inter..r * 2 * inter + inter];
                let u_row = &gu[r * 2 * inter + inter..(r + 1) * 2 * inter];
                let dy_row = &dy[r * inter..(r + 1) * inter];
                let (dg, du) = dst.split_at_mut(inter);
                for i in 0..inter {
                    let (sv, sg) = silu_val_and_grad(bf16_f32(g_row[i]));
                    let d = bf16_f32(dy_row[i]);
                    dg[i] = bf16::from_f32(d * bf16_f32(u_row[i]) * sg);
                    du[i] = bf16::from_f32(d * sv);
                }
            });
        Ok(())
    });

    b.register("geglu_bf16", |args| {
        let count = args.bytes_as::<u32>(3)? as usize;
        let gate = args.buffer_slice::<bf16>(0, count)?;
        let up = args.buffer_slice::<bf16>(1, count)?;
        let out = args.buffer_mut_slice::<bf16>(2, count)?;
        out.par_chunks_mut(8192).enumerate().for_each(|(ci, dst)| {
            let off = ci * 8192;
            for i in 0..dst.len() {
                let (gv, _) = gelu_tanh_val_and_grad(bf16_f32(gate[off + i]));
                dst[i] = bf16::from_f32(gv * bf16_f32(up[off + i]));
            }
        });
        Ok(())
    });

    b.register("geglu_bwd_bf16", |args| {
        let count = args.bytes_as::<u32>(5)? as usize;
        let gate = args.buffer_slice::<bf16>(0, count)?;
        let up = args.buffer_slice::<bf16>(1, count)?;
        let dy = args.buffer_slice::<bf16>(2, count)?;
        let d_gate = args.buffer_mut_slice::<bf16>(3, count)?;
        let d_up = args.buffer_mut_slice::<bf16>(4, count)?;
        d_gate
            .par_chunks_mut(8192)
            .zip(d_up.par_chunks_mut(8192))
            .enumerate()
            .for_each(|(ci, (dg, du))| {
                let off = ci * 8192;
                for i in 0..dg.len() {
                    let (gv, gg) = gelu_tanh_val_and_grad(bf16_f32(gate[off + i]));
                    let u = bf16_f32(up[off + i]);
                    let d = bf16_f32(dy[off + i]);
                    dg[i] = bf16::from_f32(d * u * gg);
                    du[i] = bf16::from_f32(d * gv);
                }
            });
        Ok(())
    });

    b.register("geglu_split_bwd_bf16", |args| {
        let p: GatedSplitBwdParams = args.bytes_as(3)?;
        let (m, inter) = (p.m as usize, p.inter as usize);
        let gu = args.buffer_slice::<bf16>(0, m * 2 * inter)?;
        let dy = args.buffer_slice::<bf16>(1, m * inter)?;
        let dgu = args.buffer_mut_slice::<bf16>(2, m * 2 * inter)?;
        dgu.par_chunks_mut(2 * inter)
            .enumerate()
            .for_each(|(r, dst)| {
                let g_row = &gu[r * 2 * inter..r * 2 * inter + inter];
                let u_row = &gu[r * 2 * inter + inter..(r + 1) * 2 * inter];
                let dy_row = &dy[r * inter..(r + 1) * inter];
                let (dg, du) = dst.split_at_mut(inter);
                for i in 0..inter {
                    let (gv, gg) = gelu_tanh_val_and_grad(bf16_f32(g_row[i]));
                    let d = bf16_f32(dy_row[i]);
                    dg[i] = bf16::from_f32(d * bf16_f32(u_row[i]) * gg);
                    du[i] = bf16::from_f32(d * gv);
                }
            });
        Ok(())
    });

    // 5. Elementwise utilities
    b.register("f32_to_bf16", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let src = args.buffer_slice::<f32>(0, count)?;
        let dst = args.buffer_mut_slice::<bf16>(1, count)?;
        f32_to_bf16_slice(src, dst);
        Ok(())
    });

    b.register("add_scaled_bf16", |args| {
        let scale = args.bytes_as::<f32>(3)?;
        let count = args.bytes_as::<u32>(4)? as usize;
        let a = args.buffer_slice::<bf16>(0, count)?;
        let b_in = args.buffer_slice::<bf16>(1, count)?;
        let dst = args.buffer_mut_slice::<bf16>(2, count)?;
        for i in 0..count {
            dst[i] = bf16::from_f32(scale.mul_add(bf16_f32(b_in[i]), bf16_f32(a[i])));
        }
        Ok(())
    });

    b.register("bias_add_rows_bf16", |args| {
        let rows = args.bytes_as::<u32>(2)? as usize;
        let cols = args.bytes_as::<u32>(3)? as usize;
        let y = args.buffer_mut_slice::<bf16>(0, rows * cols)?;
        let bias = args.buffer_slice::<bf16>(1, cols)?;
        let mut bias_f32 = vec![0.0_f32; cols];
        bf16_to_f32_slice(bias, &mut bias_f32);
        y.par_chunks_mut(cols).for_each(|row| {
            for (dst, &bv) in row.iter_mut().zip(bias_f32.iter()) {
                *dst = bf16::from_f32(bf16_f32(*dst) + bv);
            }
        });
        Ok(())
    });

    b.register("zero_u32", |args| {
        let count = args.bytes_as::<u32>(1)? as usize;
        let dst = args.buffer_mut_slice::<u32>(0, count)?;
        dst.fill(0);
        Ok(())
    });

    b.register("copy_rows_bf16", |args| {
        let p: CopyRowsParams = args.bytes_as(2)?;
        let rows = p.rows as usize;
        let cols = p.cols as usize;
        let src_off = (p.src_row_off as usize) * cols;
        let dst_off = (p.dst_row_off as usize) * cols;
        let src = args.buffer_slice::<bf16>(0, src_off + rows * cols)?;
        let dst = args.buffer_mut_slice::<bf16>(1, dst_off + rows * cols)?;
        dst[dst_off..dst_off + rows * cols].copy_from_slice(&src[src_off..src_off + rows * cols]);
        Ok(())
    });

    // 6. Half-split RoPE forward & backward
    b.register("rope_fwd_bf16", |args| {
        let p: RopeBwdParams = args.bytes_as(5)?;
        let (s, heads, hd) = (p.s as usize, p.heads as usize, p.head_dim as usize);
        let half_d = hd / 2;
        let x = args.buffer_slice::<bf16>(0, s * heads * hd)?;
        let pos_ids = args.buffer_slice::<u32>(1, s)?;
        let max_pos = pos_ids.iter().copied().max().unwrap_or(0) as usize;
        let cos_tbl = args.buffer_slice::<f32>(2, (max_pos + 1) * half_d)?;
        let sin_tbl = args.buffer_slice::<f32>(3, (max_pos + 1) * half_d)?;
        let y = args.buffer_mut_slice::<bf16>(4, s * heads * hd)?;

        y.par_chunks_mut(heads * hd)
            .enumerate()
            .for_each(|(si, y_tok)| {
                let pos = pos_ids[si] as usize;
                let cos = &cos_tbl[pos * half_d..(pos + 1) * half_d];
                let sin = &sin_tbl[pos * half_d..(pos + 1) * half_d];
                let x_tok = &x[si * heads * hd..(si + 1) * heads * hd];
                for h in 0..heads {
                    let base = h * hd;
                    for i in 0..half_d {
                        let x0 = bf16_f32(x_tok[base + i]);
                        let x1 = bf16_f32(x_tok[base + half_d + i]);
                        let c = cos[i];
                        let sn = sin[i];
                        y_tok[base + i] = bf16::from_f32(x0.mul_add(c, -x1 * sn));
                        y_tok[base + half_d + i] = bf16::from_f32(x1.mul_add(c, x0 * sn));
                    }
                }
            });
        Ok(())
    });

    b.register("rope_bwd_bf16", |args| {
        let p: RopeBwdParams = args.bytes_as(5)?;
        let (s, heads, hd) = (p.s as usize, p.heads as usize, p.head_dim as usize);
        let half_d = hd / 2;
        let dy = args.buffer_slice::<bf16>(0, s * heads * hd)?;
        let pos_ids = args.buffer_slice::<u32>(1, s)?;
        let max_pos = pos_ids.iter().copied().max().unwrap_or(0) as usize;
        let cos_tbl = args.buffer_slice::<f32>(2, (max_pos + 1) * half_d)?;
        let sin_tbl = args.buffer_slice::<f32>(3, (max_pos + 1) * half_d)?;
        let dx = args.buffer_mut_slice::<bf16>(4, s * heads * hd)?;

        dx.par_chunks_mut(heads * hd)
            .enumerate()
            .for_each(|(si, dx_tok)| {
                let pos = pos_ids[si] as usize;
                let cos = &cos_tbl[pos * half_d..(pos + 1) * half_d];
                let sin = &sin_tbl[pos * half_d..(pos + 1) * half_d];
                let dy_tok = &dy[si * heads * hd..(si + 1) * heads * hd];
                for h in 0..heads {
                    let base = h * hd;
                    for i in 0..half_d {
                        let dy0 = bf16_f32(dy_tok[base + i]);
                        let dy1 = bf16_f32(dy_tok[base + half_d + i]);
                        let c = cos[i];
                        let sn = sin[i];
                        dx_tok[base + i] = bf16::from_f32(dy0.mul_add(c, dy1 * sn));
                        dx_tok[base + half_d + i] = bf16::from_f32(dy1.mul_add(c, -dy0 * sn));
                    }
                }
            });
        Ok(())
    });

    // 10. Full-parameter weight gradient kernels (M0-PR2)
    b.register("rmsnorm_inv_rms_bf16", |args| {
        let p: RmsNormBwdParams = args.bytes_as(2)?;
        let (s, d) = (p.s as usize, p.d as usize);
        let x = args.buffer_slice::<bf16>(0, s * d)?;
        let inv_rms_out = args.buffer_mut_slice::<f32>(1, s)?;
        let inv_d = 1.0_f32 / (d as f32);
        inv_rms_out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let row = &x[r * d..(r + 1) * d];
            let mut sq = 0.0_f32;
            for &xv in row {
                let f = bf16_f32(xv);
                sq = f.mul_add(f, sq);
            }
            *dst = 1.0_f32 / (sq * inv_d + p.eps).sqrt();
        });
        Ok(())
    });

    b.register("rmsnorm_bwd_dw_bf16", |args| {
        let p: RmsNormBwdParams = args.bytes_as(4)?;
        let (s, d) = (p.s as usize, p.d as usize);
        let x = args.buffer_slice::<bf16>(0, s * d)?;
        let dy = args.buffer_slice::<bf16>(1, s * d)?;
        let inv_rms = args.buffer_slice::<f32>(2, s)?;
        let dw = args.buffer_mut_slice::<f32>(3, d)?;
        dw.par_iter_mut().enumerate().for_each(|(j, dst)| {
            let mut acc = 0.0_f32;
            for (r, &ir) in inv_rms.iter().enumerate() {
                let idx = r * d + j;
                acc = (bf16_f32(dy[idx]) * bf16_f32(x[idx])).mul_add(ir, acc);
            }
            *dst = if p.beta == 0.0 {
                acc
            } else {
                p.beta.mul_add(*dst, acc)
            };
        });
        Ok(())
    });

    b.register("bias_bwd_f32", |args| {
        let p: BiasBwdParams = args.bytes_as(2)?;
        let (rows, cols) = (p.rows as usize, p.cols as usize);
        let dy = args.buffer_slice::<bf16>(0, rows * cols)?;
        let db = args.buffer_mut_slice::<f32>(1, cols)?;
        db.par_iter_mut().enumerate().for_each(|(c, dst)| {
            let mut acc = 0.0_f32;
            for r in 0..rows {
                acc += bf16_f32(dy[r * cols + c]);
            }
            *dst = if p.beta == 0.0 {
                acc
            } else {
                p.beta.mul_add(*dst, acc)
            };
        });
        Ok(())
    });

    b.register("embed_bwd_scatter_add_f32", |args| {
        let p: EmbedBwdParams = args.bytes_as(3)?;
        let (s, d, v) = (
            p.seq_len as usize,
            p.embed_dim as usize,
            p.vocab_size as usize,
        );
        let ids = args.buffer_slice::<i32>(0, s)?;
        let dy = args.buffer_slice::<bf16>(1, s * d)?;
        let d_table = args.buffer_mut_slice::<f32>(2, v * d)?;
        for r in 0..s {
            let tid = ids[r];
            if tid >= 0 && (tid as usize) < v {
                let src = &dy[r * d..(r + 1) * d];
                let dst = &mut d_table[(tid as usize) * d..(tid as usize + 1) * d];
                for j in 0..d {
                    dst[j] += bf16_f32(src[j]) * p.scale;
                }
            }
        }
        Ok(())
    });
}

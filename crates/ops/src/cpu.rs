//! High-performance CPU kernel library implementing [`crate::TrainBackend`] for
//! [`tensa_cpu::CpuContext`] (`clade:DES-497`).
//!
//! Every kernel executes with zero `unsafe` code using `tensa-cpu`'s adaptive AMX / `faer` GEMM
//! engine, `pulp` runtime SIMD primitives, and `rayon` multi-core parallelism.
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::bf16;
use rayon::prelude::*;
use tensa_core::{BackendError, Result};
use tensa_cpu::{
    CpuContext, CpuDispatchArgs, CpuLibrary, bf16_gemm_nn, bf16_gemm_nt, bf16_gemm_tn_f32,
    sgemm_f32,
    simd::{
        adamw_step_f32_slice, axpy_f32, bf16_to_f32_slice, dot_f32, f32_to_bf16_slice, sum_sq_f32,
    },
};

use crate::{
    SharedTrainOps, TrainBackend,
    train::{
        ADAMW_Q8_BLOCK_SIZE, AdamWStepParams, BiasBwdParams, CCE_IGNORE_INDEX, CceTileParams,
        CopyRowsParams, EmbedBwdParams, GatedSplitBwdParams, GemmTrainParams, QuantTrainParams,
        ReadoutCeBwdParams, ReadoutLossMode, RmsNormBwdParams, RopeBwdParams, SdpaBwdParams,
        SdpaFwdParams,
    },
};

/// Loaded `tensa-ops` CPU kernel library bound to a [`CpuContext`].
#[derive(Debug)]
pub struct CpuOpsLibrary {
    library: CpuLibrary,
}

impl CpuOpsLibrary {
    /// Builds the complete `tensa-ops` CPU training & forward kernel library.
    #[must_use]
    pub fn load() -> Self {
        Self {
            library: build_cpu_train_library(),
        }
    }

    /// Underlying [`CpuLibrary`] implementing [`tensa_core::KernelLibrary`].
    #[must_use]
    pub const fn library(&self) -> &CpuLibrary {
        &self.library
    }
}

pub(crate) fn shared_cpu_library() -> &'static CpuLibrary {
    shared_cpu_train_library()
}

fn shared_cpu_train_library() -> &'static CpuLibrary {
    static LIB: std::sync::OnceLock<CpuLibrary> = std::sync::OnceLock::new();
    LIB.get_or_init(build_cpu_train_library)
}

impl TrainBackend for CpuContext {
    fn load_train_ops(self: &Arc<Self>) -> Result<SharedTrainOps<Self>> {
        SharedTrainOps::from_library_autotuned(self.as_ref(), shared_cpu_train_library())
    }

    fn load_audio_ops(self: &Arc<Self>) -> Result<crate::SharedAudioOps<Self>> {
        Err(BackendError::Pipeline {
            name: "audio_ops".into(),
            reason: "CPU backend does not implement GPU audio training kernels".into(),
        })
    }

    fn load_qat_ops(self: &Arc<Self>) -> Result<crate::SharedQatOps<Self>> {
        crate::SharedQatOps::from_library(shared_cpu_train_library())
    }

    fn load_optim_fused_ops(self: &Arc<Self>) -> Result<crate::SharedOptimFusedOps<Self>> {
        crate::SharedOptimFusedOps::from_library(shared_cpu_train_library())
    }

    fn load_distill_ops(self: &Arc<Self>) -> Result<crate::SharedDistillOps<Self>> {
        crate::SharedDistillOps::from_library(shared_cpu_train_library())
    }

    fn load_audio_tower_bwd_ops(self: &Arc<Self>) -> Result<crate::AudioTowerBwdOps<Self>> {
        crate::AudioTowerBwdOps::from_library(shared_cpu_train_library())
    }

    fn load_moe_train_ops(self: &Arc<Self>) -> Result<crate::SharedMoeTrainOps<Self>> {
        crate::SharedMoeTrainOps::from_library(shared_cpu_train_library())
    }

    fn load_gemma4_bwd_ops(self: &Arc<Self>) -> Result<crate::SharedGemma4BwdOps<Self>> {
        crate::SharedGemma4BwdOps::from_library(shared_cpu_train_library())
    }

    fn load_mamba2_bwd_ops(self: &Arc<Self>) -> Result<crate::SharedMamba2BwdOps<Self>> {
        crate::SharedMamba2BwdOps::from_library(shared_cpu_train_library())
    }

    fn load_gdn_bwd_ops(self: &Arc<Self>) -> Result<crate::SharedGdnBwdOps<Self>> {
        crate::SharedGdnBwdOps::from_library(shared_cpu_train_library())
    }

    fn load_fp8_train_ops(self: &Arc<Self>) -> Result<crate::SharedFp8TrainOps<Self>> {
        crate::SharedFp8TrainOps::from_library(shared_cpu_train_library())
    }

    fn load_seq_loss_ops(self: &Arc<Self>) -> Result<crate::SharedSeqLossOps<Self>> {
        crate::SharedSeqLossOps::from_library(shared_cpu_train_library())
    }

    fn load_seq_block_ops(self: &Arc<Self>) -> Result<crate::SharedSeqBlockOps<Self>> {
        crate::SharedSeqBlockOps::from_library(shared_cpu_train_library())
    }
}

#[inline(always)]
fn bf16_f32(v: bf16) -> f32 {
    f32::from_bits(u32::from(v.to_bits()) << 16)
}

#[inline(always)]
fn apply_softcap(x: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        softcap * (x / softcap).tanh()
    } else {
        x
    }
}

#[inline(always)]
fn softcap_deriv(x: f32, softcap: f32) -> f32 {
    if softcap > 0.0 {
        let t = (x / softcap).tanh();
        1.0 - t * t
    } else {
        1.0
    }
}

#[inline(always)]
fn gelu_tanh_val_and_grad(g: f32) -> (f32, f32) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const K: f32 = 0.044_715;
    let g2 = g * g;
    let inner_raw = K.mul_add(g2 * g, g) * SQRT_2_OVER_PI;
    let inner = inner_raw.clamp(-15.0, 15.0);
    let t = inner.tanh();
    let val = 0.5 * g * (1.0 + t);
    let sech2 = if inner_raw > -15.0 && inner_raw < 15.0 {
        1.0 - t * t
    } else {
        0.0
    };
    let d_inner = SQRT_2_OVER_PI * (3.0 * K).mul_add(g2, 1.0);
    let grad = 0.5 * (1.0 + t) + 0.5 * g * sech2 * d_inner;
    (val, grad)
}

#[inline(always)]
fn silu_val_and_grad(g: f32) -> (f32, f32) {
    let sig = if g >= -80.0 {
        1.0 / (1.0 + (-g).exp())
    } else {
        0.0
    };
    (g * sig, sig * (1.0 + g * (1.0 - sig)))
}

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

#[inline]
fn sdpa_k_range(qi: usize, p: &SdpaBwdParams) -> (usize, usize) {
    let kv_len = p.kv_len as usize;
    match p.mask_mode {
        1 => (0, (qi + 1).min(kv_len)),
        2 => {
            let w = (p.split_or_window as usize).max(1);
            let start = (qi + 1).saturating_sub(w);
            (start, (qi + 1).min(kv_len))
        }
        3 => {
            let split = p.split_or_window as usize;
            let end = if split > 0 && qi < split {
                split.min(kv_len)
            } else {
                kv_len
            };
            (0, end)
        }
        _ => (0, kv_len),
    }
}

#[inline]
fn sdpa_q_range(kj: usize, p: &SdpaBwdParams) -> (usize, usize) {
    let q_len = p.q_len as usize;
    match p.mask_mode {
        1 => (kj.min(q_len), q_len),
        2 => {
            let w = (p.split_or_window as usize).max(1);
            (kj.min(q_len), (kj + w).min(q_len))
        }
        3 => {
            let split = p.split_or_window as usize;
            let start = if split > 0 && kj >= split {
                split.min(q_len)
            } else {
                0
            };
            (start, q_len)
        }
        _ => (0, q_len),
    }
}

/// Builds the complete `tensa-ops` CPU kernel registry backing [`SharedTrainOps<CpuContext>`].
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn build_cpu_train_library() -> CpuLibrary {
    let mut b = CpuLibrary::builder("tensa_ops_cpu");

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

    // 7. SDPA causal forward & two-pass GQA backward
    b.register("sdpa_fwd_causal_bf16", |args| {
        let p: SdpaFwdParams = args.bytes_as(5)?;
        let (q_len, kv_len) = (p.q_len as usize, p.kv_len as usize);
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let q = args.buffer_slice::<bf16>(0, q_len * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, kv_len * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, kv_len * kv_heads * hd)?;
        let out = args.buffer_mut_slice::<bf16>(3, q_len * n_heads * hd)?;
        let lse = args.buffer_mut_slice::<f32>(4, q_len * n_heads)?;

        let mut k_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        out.par_chunks_mut(hd)
            .zip(lse.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (o_head, lse_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let k_limit = kv_len.min((p.q_pos_offset as usize) + qi + 1);
                let mut q_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[idx * hd..(idx + 1) * hd], &mut q_vec);
                let mut acc = vec![0.0_f32; hd];
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0_f32;
                for kj in 0..k_limit {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let score = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    let m_new = m_val.max(score);
                    let alpha = if l_val > 0.0 {
                        (m_val - m_new).exp()
                    } else {
                        0.0
                    };
                    let w = (score - m_new).exp();
                    l_val = l_val * alpha + w;
                    m_val = m_new;
                    if alpha != 1.0 {
                        for a in &mut acc {
                            *a *= alpha;
                        }
                    }
                    axpy_f32(w, &v_f32[kv_off..kv_off + hd], &mut acc);
                }
                let inv_l = if l_val > 0.0 { 1.0 / l_val } else { 0.0 };
                for d in 0..hd {
                    o_head[d] = bf16::from_f32(acc[d] * inv_l);
                }
                *lse_slot = if l_val > 0.0 {
                    m_val + l_val.max(1e-30).ln()
                } else {
                    0.0
                };
            });
        Ok(())
    });

    b.register("sdpa_bwd_dq_lse_bf16", |args| {
        let p: SdpaBwdParams = args.bytes_as(8)?;
        let (q_len, kv_len) = (p.q_len as usize, p.kv_len as usize);
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let q = args.buffer_slice::<bf16>(0, q_len * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, kv_len * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, kv_len * kv_heads * hd)?;
        let o = args.buffer_slice::<bf16>(3, q_len * n_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(4, q_len * n_heads * hd)?;
        let dq = args.buffer_mut_slice::<bf16>(5, q_len * n_heads * hd)?;
        let lse_out = args.buffer_mut_slice::<f32>(6, q_len * n_heads)?;
        let delta_out = args.buffer_mut_slice::<f32>(7, q_len * n_heads)?;

        let mut k_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; kv_len * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        dq.par_chunks_mut(hd)
            .zip(lse_out.par_iter_mut())
            .zip(delta_out.par_iter_mut())
            .enumerate()
            .for_each(|(idx, ((dq_head, lse_slot), delta_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let base = idx * hd;
                let mut q_vec = vec![0.0_f32; hd];
                let mut o_vec = vec![0.0_f32; hd];
                let mut do_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[base..base + hd], &mut q_vec);
                bf16_to_f32_slice(&o[base..base + hd], &mut o_vec);
                bf16_to_f32_slice(&do_in[base..base + hd], &mut do_vec);

                let delta = dot_f32(&do_vec, &o_vec);
                let (k_start, k_end) = sdpa_k_range(qi, &p);
                let mut scores = Vec::with_capacity(k_end.saturating_sub(k_start));
                let mut m_max = f32::NEG_INFINITY;
                for kj in k_start..k_end {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let s = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    if s > m_max {
                        m_max = s;
                    }
                    scores.push(s);
                }
                let l_sum: f32 = scores.iter().map(|&s| (s - m_max).exp()).sum();
                let lse = if k_end > k_start {
                    m_max + l_sum.ln()
                } else {
                    0.0
                };
                *lse_slot = lse;
                *delta_slot = delta;

                let mut dq_acc = vec![0.0_f32; hd];
                for (offset, kj) in (k_start..k_end).enumerate() {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let prob = (scores[offset] - lse).exp();
                    let dp = dot_f32(&do_vec, &v_f32[kv_off..kv_off + hd]);
                    let ds = prob * (dp - delta) * p.scale;
                    axpy_f32(ds, &k_f32[kv_off..kv_off + hd], &mut dq_acc);
                }
                f32_to_bf16_slice(&dq_acc, dq_head);
            });
        Ok(())
    });

    b.register("sdpa_bwd_dkv_bf16", |args| {
        let p: SdpaBwdParams = args.bytes_as(8)?;
        let (q_len, kv_len) = (p.q_len as usize, p.kv_len as usize);
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let accumulate = p.accumulate_kv != 0;

        let q = args.buffer_slice::<bf16>(0, q_len * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, kv_len * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, kv_len * kv_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(3, q_len * n_heads * hd)?;
        let lse_in = args.buffer_slice::<f32>(4, q_len * n_heads)?;
        let delta_in = args.buffer_slice::<f32>(5, q_len * n_heads)?;
        let dk_f32 = args.buffer_mut_slice::<f32>(6, kv_len * kv_heads * hd)?;
        let dv_f32 = args.buffer_mut_slice::<f32>(7, kv_len * kv_heads * hd)?;

        let mut q_f32 = vec![0.0_f32; q_len * n_heads * hd];
        let mut do_f32 = vec![0.0_f32; q_len * n_heads * hd];
        bf16_to_f32_slice(q, &mut q_f32);
        bf16_to_f32_slice(do_in, &mut do_f32);

        dk_f32
            .par_chunks_mut(hd)
            .zip(dv_f32.par_chunks_mut(hd))
            .enumerate()
            .for_each(|(idx, (dk_slot, dv_slot))| {
                let kj = idx / kv_heads;
                let kvh = idx % kv_heads;
                let kv_off = idx * hd;
                let mut k_vec = vec![0.0_f32; hd];
                let mut v_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&k[kv_off..kv_off + hd], &mut k_vec);
                bf16_to_f32_slice(&v[kv_off..kv_off + hd], &mut v_vec);

                if !accumulate {
                    dk_slot.fill(0.0);
                    dv_slot.fill(0.0);
                }

                let (q_start, q_end) = sdpa_q_range(kj, &p);
                let h_start = kvh * gqa;
                let h_end = h_start + gqa;
                for qi in q_start..q_end {
                    for h in h_start..h_end {
                        let q_idx = qi * n_heads + h;
                        let q_off = q_idx * hd;
                        let q_slice = &q_f32[q_off..q_off + hd];
                        let do_slice = &do_f32[q_off..q_off + hd];
                        let score = dot_f32(q_slice, &k_vec) * p.scale;
                        let prob = (score - lse_in[q_idx]).exp();
                        let dp = dot_f32(do_slice, &v_vec);
                        let ds = prob * (dp - delta_in[q_idx]) * p.scale;
                        axpy_f32(prob, do_slice, dv_slot);
                        axpy_f32(ds, q_slice, dk_slot);
                    }
                }
            });
        Ok(())
    });

    // 8. Readout CE / Linear / ScoreEmd + Apple CCE tile kernels
    b.register("readout_ce_bwd_bf16", |args| {
        let p: ReadoutCeBwdParams = args.bytes_as(7)?;
        let (rows, vocab) = (p.rows as usize, p.vocab as usize);
        let logits_raw = args.buffer_slice::<bf16>(0, rows * vocab)?;
        let targets = args.buffer_slice::<u32>(1, rows)?;
        let row_weights = args.buffer_slice::<f32>(2, rows)?;
        let d_logits = args.buffer_mut_slice::<bf16>(3, rows * vocab)?;
        let loss_out = args.buffer_mut_slice::<f32>(4, rows)?;
        let logprob_out = args.buffer_mut_slice::<f32>(5, rows)?;
        let entropy_out = args.buffer_mut_slice::<f32>(6, rows)?;
        let inv_t = 1.0_f32 / p.temperature;

        d_logits
            .par_chunks_mut(vocab)
            .zip(loss_out.par_iter_mut())
            .zip(logprob_out.par_iter_mut())
            .zip(entropy_out.par_iter_mut())
            .enumerate()
            .for_each(|(r, (((d_row, l_out), lp_out), ent_out))| {
                let row = &logits_raw[r * vocab..(r + 1) * vocab];
                let target_u32 = targets[r];
                if target_u32 == crate::CCE_IGNORE_INDEX || (target_u32 as usize) >= vocab {
                    d_row.fill(bf16::from_f32(0.0));
                    *l_out = 0.0;
                    *lp_out = 0.0;
                    *ent_out = 0.0;
                    return;
                }
                let target = target_u32 as usize;
                let rw = row_weights[r];

                let mut rmax = f32::NEG_INFINITY;
                let mut scaled = vec![0.0_f32; vocab];
                for j in 0..vocab {
                    let s = apply_softcap(bf16_f32(row[j]), p.softcap) * inv_t;
                    scaled[j] = s;
                    if s > rmax {
                        rmax = s;
                    }
                }
                let mut sum_exp = 0.0_f32;
                let mut s_exp = 0.0_f32;
                let mut probs = vec![0.0_f32; vocab];
                for j in 0..vocab {
                    let e = (scaled[j] - rmax).exp();
                    probs[j] = e;
                    sum_exp += e;
                    s_exp = e.mul_add(scaled[j] - rmax, s_exp);
                }
                let inv_sum = 1.0_f32 / sum_exp;
                for pr in &mut probs {
                    *pr *= inv_sum;
                }
                let lse = rmax + sum_exp.ln();
                let ent = sum_exp.ln() - s_exp / sum_exp;
                let lp = scaled[target] - lse;
                *lp_out = lp;
                *ent_out = ent;

                if p.mode == ReadoutLossMode::ScoreEmd as u32 && vocab <= 256 {
                    let mut cdf = 0.0_f32;
                    let mut emd_sq = 0.0_f32;
                    let mut g_cdf = vec![0.0_f32; vocab];
                    let inv_v = 1.0_f32 / (vocab as f32);
                    for j in 0..vocab {
                        cdf += probs[j];
                        let truth = if j >= target { 1.0_f32 } else { 0.0_f32 };
                        let diff = cdf - truth;
                        emd_sq += diff * diff;
                        g_cdf[j] = 2.0 * p.emd_weight * inv_v * diff;
                    }
                    let mut suffix = vec![0.0_f32; vocab];
                    let mut acc = 0.0_f32;
                    let mut dot_ps = 0.0_f32;
                    for j in (0..vocab).rev() {
                        acc += g_cdf[j];
                        suffix[j] = acc;
                        dot_ps = probs[j].mul_add(acc, dot_ps);
                    }
                    let emd_loss = p.emd_weight * emd_sq * inv_v;
                    *l_out = rw * (-lp + emd_loss);
                    for j in 0..vocab {
                        let z_raw = bf16_f32(row[j]);
                        let ind = if j == target { 1.0_f32 } else { 0.0_f32 };
                        let d_s = (probs[j] - ind) + probs[j] * (suffix[j] - dot_ps);
                        d_row[j] =
                            bf16::from_f32(rw * d_s * inv_t * softcap_deriv(z_raw, p.softcap));
                    }
                } else {
                    let sign = if p.mode == ReadoutLossMode::Linear as u32 {
                        -1.0_f32
                    } else {
                        1.0_f32
                    };
                    *l_out = if p.mode == ReadoutLossMode::Linear as u32 {
                        rw * lp
                    } else {
                        rw * (-lp)
                    };
                    for j in 0..vocab {
                        let z_raw = bf16_f32(row[j]);
                        let ind = if j == target { 1.0_f32 } else { 0.0_f32 };
                        let d_s = sign * rw * (probs[j] - ind);
                        d_row[j] = bf16::from_f32(d_s * inv_t * softcap_deriv(z_raw, p.softcap));
                    }
                }
            });
        Ok(())
    });

    b.register("cce_lse_update_bf16", |args| {
        let p: CceTileParams = args.bytes_as(6)?;
        let (rows, cv) = (p.rows as usize, p.chunk_v as usize);
        let z_tile = args.buffer_slice::<bf16>(0, rows * cv)?;
        let targets = args.buffer_slice::<u32>(1, rows)?;
        let row_max = args.buffer_mut_slice::<f32>(2, rows)?;
        let row_sum = args.buffer_mut_slice::<f32>(3, rows)?;
        let target_logit = args.buffer_mut_slice::<f32>(4, rows)?;
        let row_logit_sum = args.buffer_mut_slice::<f32>(5, rows)?;
        let inv_t = 1.0_f32 / p.temperature;

        row_max
            .par_iter_mut()
            .zip(row_sum.par_iter_mut())
            .zip(target_logit.par_iter_mut())
            .zip(row_logit_sum.par_iter_mut())
            .enumerate()
            .for_each(|(r, (((rm, rs), tl), rls))| {
                let target = targets[r];
                if target == CCE_IGNORE_INDEX {
                    if p.is_first != 0 {
                        *rm = 0.0;
                        *rs = 1.0;
                        *tl = 0.0;
                        *rls = 0.0;
                    }
                    return;
                }
                let row = &z_tile[r * cv..(r + 1) * cv];
                let mut tm = f32::NEG_INFINITY;
                for &z in row {
                    let s = apply_softcap(bf16_f32(z), p.softcap) * inv_t;
                    if s > tm {
                        tm = s;
                    }
                }
                let mut tot_s = 0.0_f32;
                let mut tot_logit = 0.0_f32;
                for &z in row {
                    let s = apply_softcap(bf16_f32(z), p.softcap) * inv_t;
                    tot_s += (s - tm).exp();
                    tot_logit += s;
                }
                if p.is_first != 0 {
                    *rm = tm;
                    *rs = tot_s;
                    *tl = 0.0;
                    *rls = tot_logit;
                } else {
                    let pm = *rm;
                    let ps = *rs;
                    let nm = pm.max(tm);
                    *rm = nm;
                    *rs = ps * (pm - nm).exp() + tot_s * (tm - nm).exp();
                    *rls += tot_logit;
                }
                if target >= p.v_offset && target < p.v_offset + p.chunk_v {
                    let z_t = bf16_f32(row[(target - p.v_offset) as usize]);
                    *tl = apply_softcap(z_t, p.softcap) * inv_t;
                }
            });
        Ok(())
    });

    b.register("cce_loss_finalize_f32", |args| {
        let p: CceTileParams = args.bytes_as(9)?;
        let rows = p.rows as usize;
        let row_max = args.buffer_slice::<f32>(0, rows)?;
        let row_sum = args.buffer_slice::<f32>(1, rows)?;
        let target_logit = args.buffer_slice::<f32>(2, rows)?;
        let targets = args.buffer_slice::<u32>(3, rows)?;
        let row_weights = args.buffer_slice::<f32>(4, rows)?;
        let lse_out = args.buffer_mut_slice::<f32>(5, rows)?;
        let lp_out = args.buffer_mut_slice::<f32>(6, rows)?;
        let loss_out = args.buffer_mut_slice::<f32>(7, rows)?;
        let row_logit_sum = args.buffer_slice::<f32>(8, rows)?;

        for r in 0..rows {
            if targets[r] == CCE_IGNORE_INDEX {
                lse_out[r] = 0.0;
                lp_out[r] = 0.0;
                loss_out[r] = 0.0;
            } else {
                let lse = row_max[r] + row_sum[r].max(1e-30).ln();
                let lp = target_logit[r] - lse;
                let rw = row_weights[r];
                lse_out[r] = lse;
                lp_out[r] = lp;
                let ce_loss = if p.mode == ReadoutLossMode::Linear as u32 {
                    rw * lp
                } else if p.label_smoothing > 0.0 && p.total_vocab > 0 {
                    let mean_s = row_logit_sum[r] / (p.total_vocab as f32);
                    let lp_smooth =
                        (1.0 - p.label_smoothing) * lp + p.label_smoothing * (mean_s - lse);
                    rw * (-lp_smooth)
                } else {
                    rw * (-lp)
                };
                let logz_loss = if p.log_z_scale != 0.0 {
                    let diff = lse - p.log_z_target;
                    p.log_z_scale * diff * diff
                } else {
                    0.0
                };
                loss_out[r] = ce_loss + logz_loss;
            }
        }
        Ok(())
    });

    b.register("cce_dlogits_tile_bf16", |args| {
        let p: CceTileParams = args.bytes_as(4)?;
        let (rows, cv) = (p.rows as usize, p.chunk_v as usize);
        let z_tile = args.buffer_mut_slice::<bf16>(0, rows * cv)?;
        let lse = args.buffer_slice::<f32>(1, rows)?;
        let targets = args.buffer_slice::<u32>(2, rows)?;
        let row_weights = args.buffer_slice::<f32>(3, rows)?;
        let inv_t = 1.0_f32 / p.temperature;
        let sign = if p.mode == ReadoutLossMode::Linear as u32 {
            -1.0_f32
        } else {
            1.0_f32
        };
        let eps = if p.mode == ReadoutLossMode::CrossEntropy as u32 {
            p.label_smoothing
        } else {
            0.0_f32
        };

        z_tile.par_chunks_mut(cv).enumerate().for_each(|(r, row)| {
            let target = targets[r];
            if target == CCE_IGNORE_INDEX {
                row.fill(bf16::ZERO);
                return;
            }
            let lse_r = lse[r];
            let rw = row_weights[r];
            let base_coeff = sign * rw * inv_t;
            let tgt_coeff = base_coeff * (1.0 - eps);
            let smooth_term = if eps > 0.0 && p.total_vocab > 0 {
                base_coeff * (eps / (p.total_vocab as f32))
            } else {
                0.0_f32
            };
            let prob_coeff = if p.log_z_scale != 0.0 {
                base_coeff + 2.0 * p.log_z_scale * (lse_r - p.log_z_target) * inv_t
            } else {
                base_coeff
            };
            for (j, cell) in row.iter_mut().enumerate() {
                let z_raw = bf16_f32(*cell);
                let s = apply_softcap(z_raw, p.softcap) * inv_t;
                let prob = (s - lse_r).exp();
                let ind = if p.v_offset + (j as u32) == target {
                    1.0_f32
                } else {
                    0.0_f32
                };
                let d_z = (prob_coeff * prob - tgt_coeff * ind - smooth_term)
                    * softcap_deriv(z_raw, p.softcap);
                *cell = bf16::from_f32(d_z);
            }
        });
        Ok(())
    });

    // 9. Optimizers (FP32 AdamW, block-wise 8-bit AdamW) & global gradient norm
    b.register("adamw_step_f32", |args| {
        let p: AdamWStepParams = args.bytes_as(5)?;
        let count = p.count as usize;
        let param_f32 = args.buffer_mut_slice::<f32>(0, count)?;
        let grad_f32 = args.buffer_mut_slice::<f32>(1, count)?;
        let m_f32 = args.buffer_mut_slice::<f32>(2, count)?;
        let v_f32 = args.buffer_mut_slice::<f32>(3, count)?;
        let param_bf16 = if p.sync_bf16 != 0 {
            Some(args.buffer_mut_slice::<bf16>(4, count)?)
        } else {
            None
        };
        adamw_step_f32_slice(
            param_f32,
            grad_f32,
            m_f32,
            v_f32,
            param_bf16,
            p.lr,
            p.beta1,
            p.beta2,
            p.eps,
            p.weight_decay,
            p.grad_scale,
            p.bc1,
            p.bc2,
            p.zero_grad != 0,
        );
        Ok(())
    });

    b.register("adamw_step_q8_f32", |args| {
        let p: AdamWStepParams = args.bytes_as(7)?;
        let count = p.count as usize;
        let blocks = count.div_ceil(ADAMW_Q8_BLOCK_SIZE);
        let param_f32 = args.buffer_mut_slice::<f32>(0, count)?;
        let grad_f32 = args.buffer_mut_slice::<f32>(1, count)?;
        let m_q8 = args.buffer_mut_slice::<i8>(2, count)?;
        let m_absmax = args.buffer_mut_slice::<f32>(3, blocks)?;
        let v_q8 = args.buffer_mut_slice::<u8>(4, count)?;
        let v_absmax = args.buffer_mut_slice::<f32>(5, blocks)?;
        let param_bf16 = if p.sync_bf16 != 0 {
            Some(args.buffer_mut_slice::<bf16>(6, count)?)
        } else {
            None
        };

        let one_m_b1 = 1.0 - p.beta1;
        let one_m_b2 = 1.0 - p.beta2;
        let inv_bc1 = 1.0 / p.bc1;
        let inv_bc2 = 1.0 / p.bc2;

        // Parallelize across independent 256-element quantization blocks.
        let run_block = |blk: usize,
                         pf: &mut [f32],
                         gf: &mut [f32],
                         mq: &mut [i8],
                         m_am: &mut f32,
                         vq: &mut [u8],
                         v_am: &mut f32,
                         pb: Option<&mut [bf16]>| {
            let _ = blk;
            let m_sc_old = *m_am * (1.0 / 127.0);
            let v_sc_old = *v_am * (1.0 / 255.0);
            let mut m_tmp = [0.0_f32; ADAMW_Q8_BLOCK_SIZE];
            let mut sv_tmp = [0.0_f32; ADAMW_Q8_BLOCK_SIZE];
            let mut m_max = 0.0_f32;
            let mut v_max = 0.0_f32;

            for i in 0..pf.len() {
                let m_prev = f32::from(mq[i]) * m_sc_old;
                let sv_prev = f32::from(vq[i]) * v_sc_old;
                let v_prev = sv_prev * sv_prev;
                let g = gf[i] * p.grad_scale;
                let mi = p.beta1.mul_add(m_prev, one_m_b1 * g);
                let vi = p.beta2.mul_add(v_prev, one_m_b2 * g * g);
                let svi = vi.max(0.0).sqrt();
                m_tmp[i] = mi;
                sv_tmp[i] = svi;
                m_max = m_max.max(mi.abs());
                v_max = v_max.max(svi);

                let m_hat = mi * inv_bc1;
                let v_hat = vi * inv_bc2;
                let mut w = pf[i];
                if p.weight_decay > 0.0 {
                    w -= p.lr * p.weight_decay * w;
                }
                w -= p.lr * m_hat / (v_hat.sqrt() + p.eps);
                pf[i] = w;
                if p.zero_grad != 0 {
                    gf[i] = 0.0;
                }
            }
            if let Some(bf) = pb {
                for (dst, &w) in bf.iter_mut().zip(pf.iter()) {
                    *dst = bf16::from_f32(w);
                }
            }
            *m_am = m_max;
            *v_am = v_max;
            for i in 0..pf.len() {
                let mq_i = if m_max > 0.0 {
                    (m_tmp[i] * (127.0 / m_max))
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                let vq_i = if v_max > 0.0 {
                    (sv_tmp[i] * (255.0 / v_max))
                        .round_ties_even()
                        .clamp(0.0, 255.0) as u8
                } else {
                    0
                };
                mq[i] = mq_i;
                vq[i] = vq_i;
            }
        };

        if let Some(bf) = param_bf16 {
            param_f32
                .par_chunks_mut(ADAMW_Q8_BLOCK_SIZE)
                .zip(grad_f32.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_absmax.par_iter_mut())
                .zip(v_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(v_absmax.par_iter_mut())
                .zip(bf.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .enumerate()
                .for_each(|(blk, ((((((pf, gf), mq), mam), vq), vam), pb))| {
                    run_block(blk, pf, gf, mq, mam, vq, vam, Some(pb));
                });
        } else {
            param_f32
                .par_chunks_mut(ADAMW_Q8_BLOCK_SIZE)
                .zip(grad_f32.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(m_absmax.par_iter_mut())
                .zip(v_q8.par_chunks_mut(ADAMW_Q8_BLOCK_SIZE))
                .zip(v_absmax.par_iter_mut())
                .enumerate()
                .for_each(|(blk, (((((pf, gf), mq), mam), vq), vam))| {
                    run_block(blk, pf, gf, mq, mam, vq, vam, None);
                });
        }
        Ok(())
    });

    b.register("grad_norm_sq_f32", |args| {
        let count = args.bytes_as::<u32>(2)? as usize;
        let num_blocks = args.threadgroups().0;
        let grad = args.buffer_slice::<f32>(0, count)?;
        let partials = args.buffer_mut_slice::<f32>(1, num_blocks)?;
        if num_blocks == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "grad_norm_sq_f32",
                reason: "num_blocks must be positive".to_owned(),
            });
        }
        partials.fill(0.0);
        partials[0] = sum_sq_f32(grad);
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

    // 7b. Varlen `cu_seqlens` causal SDPA forward & backward
    let find_bounds_cpu = |cu: &[u32], tok: usize, hi_bound: usize| -> (usize, usize) {
        let mut lo = 0_usize;
        let mut hi = hi_bound;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if (cu[mid] as usize) <= tok {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (cu[lo] as usize, cu[lo + 1] as usize)
    };

    b.register("sdpa_fwd_causal_varlen_bf16", move |args| {
        let p: crate::SdpaVarlenParams = args.bytes_as(6)?;
        let total = p.total_tokens as usize;
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let hi_bound = if p.num_seqs > 0 {
            p.num_seqs as usize
        } else {
            total
        };
        let q = args.buffer_slice::<bf16>(0, total * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, total * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, total * kv_heads * hd)?;
        let cu = args.buffer_slice::<u32>(3, hi_bound + 1)?;
        let out = args.buffer_mut_slice::<bf16>(4, total * n_heads * hd)?;
        let lse = args.buffer_mut_slice::<f32>(5, total * n_heads)?;

        let mut k_f32 = vec![0.0_f32; total * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; total * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        out.par_chunks_mut(hd)
            .zip(lse.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (o_head, lse_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let (k_start, _seg_end) = find_bounds_cpu(cu, qi, hi_bound);
                let k_end = qi + 1;
                let mut q_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[idx * hd..(idx + 1) * hd], &mut q_vec);
                let mut acc = vec![0.0_f32; hd];
                let mut m_val = f32::NEG_INFINITY;
                let mut l_val = 0.0_f32;
                for kj in k_start..k_end {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let score = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    let m_new = m_val.max(score);
                    let alpha = if l_val > 0.0 {
                        (m_val - m_new).exp()
                    } else {
                        0.0
                    };
                    let w = (score - m_new).exp();
                    l_val = l_val * alpha + w;
                    m_val = m_new;
                    if alpha != 1.0 {
                        for a in &mut acc {
                            *a *= alpha;
                        }
                    }
                    axpy_f32(w, &v_f32[kv_off..kv_off + hd], &mut acc);
                }
                let inv_l = if l_val > 0.0 { 1.0 / l_val } else { 0.0 };
                for d in 0..hd {
                    o_head[d] = bf16::from_f32(acc[d] * inv_l);
                }
                *lse_slot = if l_val > 0.0 {
                    m_val + l_val.max(1e-30).ln()
                } else {
                    0.0
                };
            });
        Ok(())
    });

    b.register("sdpa_bwd_dq_varlen_bf16", move |args| {
        let p: crate::SdpaVarlenParams = args.bytes_as(9)?;
        let total = p.total_tokens as usize;
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let hi_bound = if p.num_seqs > 0 {
            p.num_seqs as usize
        } else {
            total
        };
        let q = args.buffer_slice::<bf16>(0, total * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, total * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, total * kv_heads * hd)?;
        let o = args.buffer_slice::<bf16>(3, total * n_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(4, total * n_heads * hd)?;
        let cu = args.buffer_slice::<u32>(5, hi_bound + 1)?;
        let dq = args.buffer_mut_slice::<bf16>(6, total * n_heads * hd)?;
        let lse_out = args.buffer_mut_slice::<f32>(7, total * n_heads)?;
        let delta_out = args.buffer_mut_slice::<f32>(8, total * n_heads)?;

        let mut k_f32 = vec![0.0_f32; total * kv_heads * hd];
        let mut v_f32 = vec![0.0_f32; total * kv_heads * hd];
        bf16_to_f32_slice(k, &mut k_f32);
        bf16_to_f32_slice(v, &mut v_f32);

        dq.par_chunks_mut(hd)
            .zip(lse_out.par_iter_mut())
            .zip(delta_out.par_iter_mut())
            .enumerate()
            .for_each(|(idx, ((dq_head, lse_slot), delta_slot))| {
                let qi = idx / n_heads;
                let h = idx % n_heads;
                let kvh = h / gqa;
                let (k_start, _seg_end) = find_bounds_cpu(cu, qi, hi_bound);
                let k_end = qi + 1;
                let base = idx * hd;
                let mut q_vec = vec![0.0_f32; hd];
                let mut o_vec = vec![0.0_f32; hd];
                let mut do_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&q[base..base + hd], &mut q_vec);
                bf16_to_f32_slice(&o[base..base + hd], &mut o_vec);
                bf16_to_f32_slice(&do_in[base..base + hd], &mut do_vec);

                let delta = dot_f32(&do_vec, &o_vec);
                let mut scores = Vec::with_capacity(k_end.saturating_sub(k_start));
                let mut m_max = f32::NEG_INFINITY;
                for kj in k_start..k_end {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let s = dot_f32(&q_vec, &k_f32[kv_off..kv_off + hd]) * p.scale;
                    if s > m_max {
                        m_max = s;
                    }
                    scores.push(s);
                }
                let l_sum: f32 = scores.iter().map(|&s| (s - m_max).exp()).sum();
                let lse = if k_end > k_start {
                    m_max + l_sum.max(1e-30).ln()
                } else {
                    0.0
                };
                *lse_slot = lse;
                *delta_slot = delta;

                let mut dq_acc = vec![0.0_f32; hd];
                for (off, kj) in (k_start..k_end).enumerate() {
                    let kv_off = (kj * kv_heads + kvh) * hd;
                    let prob = (scores[off] - lse).exp();
                    let dp = dot_f32(&do_vec, &v_f32[kv_off..kv_off + hd]);
                    let ds = prob * (dp - delta) * p.scale;
                    axpy_f32(ds, &k_f32[kv_off..kv_off + hd], &mut dq_acc);
                }
                for d in 0..hd {
                    dq_head[d] = bf16::from_f32(dq_acc[d]);
                }
            });
        Ok(())
    });

    b.register("sdpa_bwd_dkv_varlen_bf16", move |args| {
        let p: crate::SdpaVarlenParams = args.bytes_as(9)?;
        let total = p.total_tokens as usize;
        let (n_heads, kv_heads, hd) =
            (p.n_heads as usize, p.kv_heads as usize, p.head_dim as usize);
        let gqa = n_heads / kv_heads;
        let hi_bound = if p.num_seqs > 0 {
            p.num_seqs as usize
        } else {
            total
        };
        let q = args.buffer_slice::<bf16>(0, total * n_heads * hd)?;
        let k = args.buffer_slice::<bf16>(1, total * kv_heads * hd)?;
        let v = args.buffer_slice::<bf16>(2, total * kv_heads * hd)?;
        let do_in = args.buffer_slice::<bf16>(3, total * n_heads * hd)?;
        let lse_in = args.buffer_slice::<f32>(4, total * n_heads)?;
        let delta_in = args.buffer_slice::<f32>(5, total * n_heads)?;
        let cu = args.buffer_slice::<u32>(6, hi_bound + 1)?;
        let dk = args.buffer_mut_slice::<f32>(7, total * kv_heads * hd)?;
        let dv = args.buffer_mut_slice::<f32>(8, total * kv_heads * hd)?;

        let mut q_f32 = vec![0.0_f32; total * n_heads * hd];
        let mut do_f32 = vec![0.0_f32; total * n_heads * hd];
        bf16_to_f32_slice(q, &mut q_f32);
        bf16_to_f32_slice(do_in, &mut do_f32);

        dk.par_chunks_mut(hd)
            .zip(dv.par_chunks_mut(hd))
            .enumerate()
            .for_each(|(idx, (dk_head, dv_head))| {
                let kj = idx / kv_heads;
                let kvh = idx % kv_heads;
                let (_seg_start, q_end) = find_bounds_cpu(cu, kj, hi_bound);
                let q_start = kj;
                let mut k_vec = vec![0.0_f32; hd];
                let mut v_vec = vec![0.0_f32; hd];
                bf16_to_f32_slice(&k[idx * hd..(idx + 1) * hd], &mut k_vec);
                bf16_to_f32_slice(&v[idx * hd..(idx + 1) * hd], &mut v_vec);
                let mut dk_acc = vec![0.0_f32; hd];
                let mut dv_acc = vec![0.0_f32; hd];
                for g in 0..gqa {
                    let h = kvh * gqa + g;
                    for qi in q_start..q_end {
                        let q_off = (qi * n_heads + h) * hd;
                        let stat_idx = qi * n_heads + h;
                        let score = dot_f32(&q_f32[q_off..q_off + hd], &k_vec) * p.scale;
                        let prob = (score - lse_in[stat_idx]).exp();
                        let dp = dot_f32(&do_f32[q_off..q_off + hd], &v_vec);
                        let ds = prob * (dp - delta_in[stat_idx]) * p.scale;
                        axpy_f32(ds, &q_f32[q_off..q_off + hd], &mut dk_acc);
                        axpy_f32(prob, &do_f32[q_off..q_off + hd], &mut dv_acc);
                    }
                }
                if p.accumulate_kv != 0 {
                    for d in 0..hd {
                        dk_head[d] += dk_acc[d];
                        dv_head[d] += dv_acc[d];
                    }
                } else {
                    dk_head.copy_from_slice(&dk_acc);
                    dv_head.copy_from_slice(&dv_acc);
                }
            });
        Ok(())
    });

    // 7c. Batched Top-K / Top-P categorical sampler
    b.register("sample_top_k_top_p_bf16", |args| {
        let p: crate::SampleTopKTopPParams = args.bytes_as(5)?;
        let (batch, vocab) = (p.batch as usize, p.vocab as usize);
        let logits = args.buffer_slice::<bf16>(0, batch * vocab)?;
        let u_vals = args.buffer_slice::<f32>(1, batch)?;
        let out_toks = args.buffer_mut_slice::<u32>(2, batch)?;
        let out_lps = args.buffer_mut_slice::<f32>(3, batch)?;
        let out_ents = args.buffer_mut_slice::<f32>(4, batch)?;

        let is_greedy = p.temperature == 0.0;
        let inv_t = if is_greedy {
            1.0_f64
        } else {
            1.0_f64 / f64::from(p.temperature)
        };
        let top_k = p.top_k as usize;
        let use_topk = top_k > 0 && top_k < vocab;
        let use_topp = p.top_p > 0.0 && p.top_p < 1.0;

        for bi in 0..batch {
            let row = &logits[bi * vocab..(bi + 1) * vocab];
            let mut max_s = f64::NEG_INFINITY;
            let mut argmax = 0_usize;
            for (v, &z) in row.iter().enumerate() {
                let s = f64::from(bf16_f32(z)) * inv_t;
                if s > max_s {
                    max_s = s;
                    argmax = v;
                }
            }
            let mut sum_exp = 0.0_f64;
            let mut sum_ps = 0.0_f64;
            for &z in row {
                let d = f64::from(bf16_f32(z)) * inv_t - max_s;
                let e = d.exp();
                sum_exp += e;
                sum_ps += e * d;
            }
            let safe_sum = sum_exp.max(1e-300);
            let log_z = safe_sum.ln();
            let full_ent = (log_z - sum_ps / safe_sum).max(0.0);

            if is_greedy {
                out_toks[bi] = argmax as u32;
                out_lps[bi] = (-log_z) as f32;
                out_ents[bi] = full_ent as f32;
                continue;
            }

            let u = f64::from(u_vals[bi].clamp(0.0, 0.999_999_9));
            if !use_topk && !use_topp {
                let target = u * safe_sum;
                let mut acc = 0.0_f64;
                let mut chosen = vocab - 1;
                for (v, &z) in row.iter().enumerate() {
                    let e = (f64::from(bf16_f32(z)) * inv_t - max_s).exp();
                    acc += e;
                    if acc > target {
                        chosen = v;
                        break;
                    }
                }
                let sc = f64::from(bf16_f32(row[chosen])) * inv_t;
                out_toks[bi] = chosen as u32;
                out_lps[bi] = ((sc - max_s) - log_z) as f32;
                out_ents[bi] = full_ent as f32;
                continue;
            }

            let mut cands: Vec<(usize, f64, f64)> = row
                .iter()
                .enumerate()
                .map(|(v, &z)| {
                    let d = f64::from(bf16_f32(z)) * inv_t - max_s;
                    (v, d, d.exp())
                })
                .collect();
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if use_topk {
                cands.truncate(top_k);
            }
            if use_topp {
                let mass_target = f64::from(p.top_p) * safe_sum;
                let mut cum = 0.0_f64;
                let mut keep = 0_usize;
                for &(_, _, w) in &cands {
                    cum += w;
                    keep += 1;
                    if cum >= mass_target {
                        break;
                    }
                }
                cands.truncate(keep.max(1));
            }
            // Match deterministic index-order CDF sampling on kept set.
            cands.sort_unstable_by_key(|c| c.0);
            let renorm: f64 = cands.iter().map(|c| c.2).sum::<f64>().max(1e-300);
            let renorm_ps: f64 = cands.iter().map(|c| c.2 * c.1).sum();
            let log_renorm = renorm.ln();
            let warped_ent = (log_renorm - renorm_ps / renorm).max(0.0);
            let target = u * renorm;
            let mut acc = 0.0_f64;
            let mut chosen = cands[0];
            for &c in &cands {
                chosen = c;
                acc += c.2;
                if acc > target {
                    break;
                }
            }
            out_toks[bi] = chosen.0 as u32;
            out_lps[bi] = (chosen.1 - log_renorm) as f32;
            out_ents[bi] = warped_ent as f32;
        }
        Ok(())
    });

    crate::cpu_qat::register_qat_kernels(&mut b);
    crate::cpu_seq_loss::register_seq_loss_kernels(&mut b);
    crate::cpu_seq_block::register_seq_block_kernels(&mut b);
    crate::cpu_optim_fused::register_optim_fused_kernels(&mut b);
    crate::cpu_distill::register_distill_kernels(&mut b);
    crate::cpu_moe_train::register_moe_train_kernels(&mut b);
    crate::cpu_gemma4_bwd::register_gemma4_bwd_kernels(&mut b);
    crate::cpu_mamba2_bwd::register_mamba2_bwd_kernels(&mut b);
    crate::cpu_gdn_bwd::register_gdn_bwd_kernels(&mut b);
    crate::cpu_fp8_train::register_cpu_fp8_train_kernels(&mut b);
    crate::cpu_paged_infer::register_cpu_paged_infer_kernels(&mut b);
    crate::cpu_gguf::register_cpu_gguf_kernels(&mut b);

    b.build()
}
